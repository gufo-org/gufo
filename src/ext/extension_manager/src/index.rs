//! The reviewed extension registry (https://github.com/gufo-org/gufo-extension):
//! one index.json listing extensions and their reviewed releases
//! (registry.cpp `IndexLocation`, `FetchIndex`, `Resolve`, `List`).

use crate::config::Config;
use crate::error::{Result, fail, parse};
use crate::fields::{array, get_str, member_size, member_str, object_member};
use crate::fs;
use crate::host::Host;
use crate::version;
use gufo_json::Value;

const OFFICIAL_INDEX: &str =
    "https://raw.githubusercontent.com/gufo-org/gufo-extension/main/index.json";

/// A release this gufo can build.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Release {
    pub name: String,
    pub version: String,
    /// HTTPS Git URL.
    pub source: String,
    /// The reviewed commit.
    pub revision: String,
    /// Tree SHA-256, as the store records it.
    pub digest: String,
}

/// One registry extension as `gufo extension list` shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listing {
    pub name: String,
    pub description: String,
    /// The newest release this gufo supports, else why none qualifies.
    pub release: std::result::Result<Release, String>,
}

/// $GUFO_EXTENSION_REGISTRY (a URL or a local file), else the official index.
pub fn location() -> Vec<u8> {
    match fs::env("GUFO_EXTENSION_REGISTRY") {
        Some(location) => location.as_encoded_bytes().to_vec(),
        None => OFFICIAL_INDEX.as_bytes().to_vec(),
    }
}

/// The index: a regular file is read, anything else is downloaded.
pub fn fetch(host: &mut impl Host) -> Result<Value> {
    let location = location();
    let file = fs::path(&location);
    let text = if fs::is_regular_file(&file)? {
        fs::read_unchecked(&file)?
    } else {
        host.http_get(&location)?
    };
    let index = parse(&text)?;
    if member_size(&index, "schema") != 1 || object_member(&index, "extensions").is_none() {
        return Err(fail(&[b"unsupported extension registry index at ", &location]));
    }
    Ok(index)
}

fn extensions(index: &Value) -> &[(String, Value)] {
    object_member(index, "extensions").map_or(&[], |extensions| extensions.members())
}

/// The newest release of `name` (or exactly `version`) this gufo can build:
/// listed for this platform, with its api_version within the host's series
/// and revision. Otherwise why the releases were ruled out.
pub fn resolve(
    index: &Value,
    name: &str,
    version: &str,
    config: &Config,
) -> std::result::Result<Release, String> {
    let Some(entry) = index.get("extensions").and_then(|e| e.get(name)) else {
        let names: Vec<&str> = extensions(index).iter().map(|(n, _)| n.as_str()).collect();
        let listed = if names.is_empty() {
            String::new()
        } else {
            format!("; it lists {}", names.join(", "))
        };
        return Err(format!("the extension registry has no extension {name}{listed}"));
    };
    let platform = config.platform();
    let mut best: Option<Release> = None;
    let mut listed = false;
    if let Some(releases) = array(entry, "releases") {
        for release in releases {
            let candidate = member_str(release, "version");
            if !version.is_empty() && candidate != version {
                continue;
            }
            listed = true;
            let on_platform = array(release, "platforms")
                .is_some_and(|items| items.iter().any(|item| get_str(item) == platform));
            let api = member_str(release, "api_version").as_bytes();
            if !on_platform || !version::compatible(api, config.api_version.as_bytes()) {
                continue;
            }
            if best
                .as_ref()
                .is_some_and(|best| !version::newer(candidate.as_bytes(), best.version.as_bytes()))
            {
                continue;
            }
            let digest = member_str(release, "digest");
            best = Some(Release {
                name: name.to_owned(),
                version: candidate.to_owned(),
                source: member_str(entry, "source").to_owned(),
                revision: member_str(release, "revision").to_owned(),
                digest: digest.strip_prefix("sha256:").unwrap_or(digest).to_owned(),
            });
        }
    }
    best.ok_or_else(|| {
        if !listed {
            return format!("the extension registry has no {name} release {version}");
        }
        let api = &config.api_version;
        format!("no reviewed {name} release supports {platform} and extension API {api}")
    })
}

/// Whether the index still lists the release of `name` reviewed at
/// `revision`. The registry withdraws a release by removing it, so an
/// installed release that is no longer listed is reported, never removed.
pub fn lists_release(index: &Value, name: &str, revision: &str) -> bool {
    !revision.is_empty()
        && index
            .get("extensions")
            .and_then(|extensions| extensions.get(name))
            .and_then(|entry| array(entry, "releases"))
            .is_some_and(|releases| {
                releases.iter().any(|release| member_str(release, "revision") == revision)
            })
}

/// Every extension of the index, in index order.
pub fn list(host: &mut impl Host, config: &Config) -> Result<Vec<Listing>> {
    Ok(listings(&fetch(host)?, config))
}

/// Every extension of a fetched index, in index order.
pub fn listings(index: &Value, config: &Config) -> Vec<Listing> {
    let mut listings = Vec::new();
    for (name, entry) in extensions(index) {
        listings.push(Listing {
            name: name.clone(),
            description: member_str(entry, "description").to_owned(),
            release: resolve(index, name, "", config),
        });
    }
    listings
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        Config { api_version: "0.3.2".into(), os_name: "Linux".into(), ..Config::default() }
    }

    fn index(text: &str) -> Value {
        parse(text.as_bytes()).unwrap()
    }

    fn why(result: std::result::Result<Release, String>) -> String {
        result.unwrap_err()
    }

    const FIXTURE: &str = r#"{"schema":1,"extensions":{
        "alpha":{"source":"https://example.invalid/alpha","description":"A","releases":[
          {"version":"0.1.0","revision":"r1","digest":"sha256:d1","api_version":">= 0.3.0","platforms":["linux"]},
          {"version":"0.3.0","revision":"r3","digest":"d3","api_version":">= 0.3.0","platforms":["linux"]},
          {"version":"0.3.0","revision":"r3b","digest":"d3b","api_version":">= 0.3.0","platforms":["linux"]},
          {"version":"0.4.0","revision":"r4","digest":"d4","api_version":">= 0.4.0","platforms":["linux"]},
          {"version":"0.5.0","revision":"r5","digest":"d5","api_version":">= 0.3.0","platforms":["windows"]},
          {"version":"0.6.0","revision":"r6","digest":"d6","api_version":">= 0.3.0","platforms":"linux"},
          {"version":"0.7.0","revision":"r7","digest":"d7","api_version":">= 0.3.0","platforms":[1]},
          "not an object"]},
        "beta":{"releases":{}},
        "gamma":[]}}"#;

    #[test]
    fn picks_the_newest_supported_release_keeping_the_first_tie() {
        let index = index(FIXTURE);
        let release = resolve(&index, "alpha", "", &config()).unwrap();
        assert_eq!(
            release,
            Release {
                name: "alpha".into(),
                version: "0.3.0".into(),
                source: "https://example.invalid/alpha".into(),
                revision: "r3".into(),
                digest: "d3".into(),
            }
        );
        let exact = resolve(&index, "alpha", "0.1.0", &config()).unwrap();
        assert_eq!((exact.revision.as_str(), exact.digest.as_str()), ("r1", "d1"));
    }

    #[test]
    fn explains_what_ruled_releases_out() {
        let index = index(FIXTURE);
        assert_eq!(
            why(resolve(&index, "missing", "", &config())),
            "the extension registry has no extension missing; it lists alpha, beta, gamma"
        );
        assert_eq!(
            why(resolve(&index, "alpha", "9.9.9", &config())),
            "the extension registry has no alpha release 9.9.9"
        );
        assert_eq!(
            why(resolve(&index, "beta", "", &config())),
            "the extension registry has no beta release "
        );
        assert_eq!(
            why(resolve(&index, "gamma", "", &config())),
            "the extension registry has no gamma release "
        );
        assert_eq!(
            why(resolve(&index, "alpha", "0.4.0", &config())),
            "no reviewed alpha release supports linux and extension API 0.3.2"
        );
        let empty = parse(br#"{"schema":1,"extensions":{}}"#).unwrap();
        assert_eq!(
            why(resolve(&empty, "x", "", &config())),
            "the extension registry has no extension x"
        );
    }

    #[test]
    fn lists_a_release_by_its_reviewed_revision() {
        let index = index(FIXTURE);
        // Any listed release counts, supported here or not.
        for revision in ["r1", "r3b", "r5"] {
            assert!(lists_release(&index, "alpha", revision), "{revision}");
        }
        assert!(!lists_release(&index, "alpha", "r2"));
        assert!(!lists_release(&index, "alpha", ""));
        assert!(!lists_release(&index, "beta", "r1"));
        assert!(!lists_release(&index, "gamma", "r1"));
        assert!(!lists_release(&index, "missing", "r1"));
    }

    #[test]
    fn duplicate_keys_are_rejected_by_the_parser() {
        assert!(parse(br#"{"extensions":{"a":{},"a":{}}}"#).is_err());
    }
}
