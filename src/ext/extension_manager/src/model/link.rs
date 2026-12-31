//! LoRA adapters installed by their Hugging Face link. No extension offers
//! them: the link names the repository, the revision and the file, or the
//! folder holding the only adapter. Installing records the link, so an update
//! asks the Hub what it names now; a link to a commit never changes.

use super::catalog::{Component, Model, safe_relative_path};
use super::{is_reserved, pattern, source};
use crate::error::{Result, parse};
use crate::fields::{array, member_str};
use crate::host::Host;
use std::path::Path;

const SITES: [&str; 2] = ["https://huggingface.co/", "https://hf.co/"];
const SUFFIXES: [&str; 2] = [".gguf", ".safetensors"];
/// The option an adapter's path fills.
pub const OPTION: &str = "--lora";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Link {
    pub repo: String,
    /// A branch, a tag or a commit, percent-encoded: `refs%2Fpr%2F1`.
    pub revision: String,
    /// The path in the repository, without percent encoding; empty for the
    /// whole repository.
    pub path: String,
    /// The link names a folder.
    pub folder: bool,
}

/// `text` with its `%XX` sequences decoded.
fn decode(text: &str) -> Option<String> {
    let mut out = Vec::new();
    let mut rest = text.as_bytes();
    while let [c, tail @ ..] = rest {
        rest = tail;
        if *c == b'%' {
            let digits = std::str::from_utf8(rest.get(..2)?).ok()?;
            if !digits.bytes().all(|c| c.is_ascii_hexdigit()) {
                return None;
            }
            out.push(u8::from_str_radix(digits, 16).ok()?);
            rest = &rest[2..];
        } else {
            out.push(*c);
        }
    }
    String::from_utf8(out).ok()
}

/// True for text that is meant as a Hugging Face link.
pub fn is_link(text: &[u8]) -> bool {
    SITES.iter().any(|site| text.starts_with(site.as_bytes()))
}

impl Link {
    /// The file or folder `text` links to; `None` for any other text.
    pub fn parse(text: &[u8]) -> Option<Self> {
        let text = std::str::from_utf8(text).ok()?;
        let rest = SITES.iter().find_map(|site| text.strip_prefix(site))?;
        let rest = rest.split(['?', '#']).next()?.trim_end_matches('/');
        let mut parts = rest.splitn(5, '/');
        let repo = format!("{}/{}", parts.next()?, parts.next()?);
        let folder = match parts.next()? {
            "blob" | "resolve" => false,
            "tree" => true,
            _ => return None,
        };
        // Escapes have one spelling, so that the same revision compares equal.
        let revision = parts.next()?.replace("%2f", "%2F");
        let path = decode(parts.next().unwrap_or_default())?;
        let valid = match path.is_empty() {
            true => folder,
            false => safe_relative_path(path.as_bytes()),
        };
        // The revision goes into the Hub's API path as it is.
        let revision_valid = decode(&revision).is_some_and(|name| {
            let plain = |c: u8| c.is_ascii_alphanumeric() || b"._-/".contains(&c);
            name.bytes().all(plain) && safe_relative_path(name.as_bytes())
        });
        (pattern::repo(repo.as_bytes()) && revision_valid && valid).then_some(Self {
            repo,
            revision,
            path,
            folder,
        })
    }

    /// True when the link names a commit, whose files never change.
    pub fn is_pinned(&self) -> bool {
        pattern::hex(self.revision.as_bytes(), 40)
    }

    /// True for links to the same file or folder: the Hub ignores the case of
    /// a repository's name only.
    pub fn same(&self, other: &Self) -> bool {
        self.repo.eq_ignore_ascii_case(&other.repo)
            && (&self.revision, &self.path, self.folder)
                == (&other.revision, &other.path, other.folder)
    }

    /// The one spelling installed.json records.
    pub fn canonical(&self) -> String {
        let kind = if self.folder { "tree" } else { "blob" };
        let mut text = format!("{}{}/{kind}/{}", SITES[0], self.repo, self.revision);
        for part in self.path.split('/').filter(|part| !part.is_empty()) {
            text.push('/');
            for c in part.bytes() {
                match c.is_ascii_alphanumeric() || b"._-~".contains(&c) {
                    true => text.push(char::from(c)),
                    false => text += &format!("%{c:02X}"),
                }
            }
        }
        text
    }
}

fn is_adapter(path: &str) -> bool {
    let path = path.to_ascii_lowercase();
    SUFFIXES.iter().any(|suffix| path.ends_with(suffix))
}

/// `<name>-00001-of-00004.gguf`: a part of a model's weights.
fn is_shard(path: &str) -> bool {
    let stem = path.rsplit_once('.').map_or(path, |(stem, _)| stem);
    let mut parts = stem.rsplitn(4, '-');
    let number = |part: Option<&str>| {
        part.is_some_and(|p| p.len() == 5 && p.bytes().all(|c| c.is_ascii_digit()))
    };
    number(parts.next()) && parts.next() == Some("of") && number(parts.next())
}

/// `text` as a model ID: lowercase, with `-` for what an ID cannot hold.
fn id(text: &str) -> String {
    let id: String = text
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || "._-".contains(c) { c } else { '-' })
        .collect();
    id.trim_start_matches(['.', '_', '-']).to_owned()
}

/// The ID of the adapter `path` of `repo`: its file name; when that is
/// `taken`, with the repository in front, then also with the folder, then
/// also with a number.
fn free_id(repo: &str, path: &str, taken: &dyn Fn(&str) -> bool) -> Result<String> {
    let stem = path.rsplit_once('.').map_or(path, |(stem, _)| stem);
    let file = stem.rsplit('/').next().unwrap_or(stem);
    let full = id(&format!("{repo}-{stem}"));
    let numbered = (2..100).map(|n| format!("{full}-{n}"));
    let named = [id(file), id(&format!("{repo}-{file}")), full.clone()];
    let free =
        |id: &String| pattern::id(id.as_bytes()) && !is_reserved(id.as_bytes()) && !taken(id);
    named.into_iter().chain(numbered).find(free).ok_or_else(|| {
        message!("the ID of {path} from {repo} is already in use; remove that model first")
    })
}

/// The adapter `link` names now, pinned to a commit. `taken` tells the IDs of
/// other models.
pub fn resolve(
    host: &mut impl Host,
    link: &Link,
    store: &Path,
    taken: &dyn Fn(&str) -> bool,
) -> Result<Model> {
    let (shown, repo) = (link.canonical(), &link.repo);
    // Lists every file; the Hub's folder listing stops at 1,000 entries.
    let about = format!("models/{repo}/revision/{}?blobs=true", link.revision);
    let about = parse(&host.hub_api(about.as_bytes(), source::API_LIMIT)?)?;
    let revision = member_str(&about, "sha").to_owned();
    if !pattern::hex(revision.as_bytes(), 40) {
        return Err(message!("{shown}: Hugging Face names no commit"));
    }
    let license = about.get("cardData").map_or("", |card| member_str(card, "license")).to_owned();
    let folder = format!("{}/", link.path);
    let within = |path: &str| match (link.folder, link.path.is_empty()) {
        (false, _) => path == link.path,
        (true, true) => is_adapter(path),
        (true, false) => path.starts_with(&folder) && is_adapter(path),
    };
    let files = array(&about, "siblings").unwrap_or_default();
    let found: Vec<_> = files.iter().filter(|e| within(member_str(*e, "rfilename"))).collect();
    let entry = match found[..] {
        [entry] => entry,
        [] if link.folder => {
            return Err(message!("{shown} holds no .gguf or .safetensors file"));
        }
        [] => return Err(message!("{shown} does not exist")),
        _ => {
            return Err(message!("{shown} holds {} adapters; link to one file", found.len()));
        }
    };
    let path = member_str(entry, "rfilename").to_owned();
    if !is_adapter(&path) {
        return Err(message!(
            "{path} is no LoRA adapter: a link must name a .gguf or .safetensors file"
        ));
    }
    if is_shard(&path) {
        return Err(message!("{path} is a part of a model, not a LoRA adapter"));
    }
    let lfs = entry.get("lfs").filter(|lfs| lfs.as_object().is_some());
    let listed = source::Listed {
        path: &path,
        size: entry.get("size"),
        lfs: lfs.map(|lfs| member_str(lfs, "sha256")),
        oid: member_str(entry, "blobId"),
    };
    let file = source::pin(host, repo, &revision, &listed, store)?;
    Ok(Model {
        id: free_id(repo, &path, taken)?,
        license,
        extension_status: "built-in",
        components: vec![Component {
            role: "lora".to_owned(),
            option: OPTION.to_owned(),
            install: "required",
            repo: repo.clone(),
            revision,
            entry: path,
            files: vec![file],
            directory: String::new(),
        }],
        ..Model::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn links_have_one_spelling() {
        let file = "https://huggingface.co/O/N/blob/main/lora/A%20b.gguf";
        for text in [
            file,
            "https://hf.co/O/N/blob/main/lora/A%20b.gguf",
            "https://huggingface.co/O/N/resolve/main/lora/A b.gguf?download=true",
            "https://huggingface.co/O/N/blob/main/lora/A%20b.gguf#x",
        ] {
            assert_eq!(Link::parse(text.as_bytes()).unwrap().canonical(), file, "{text}");
        }
        let folder = Link::parse(b"https://huggingface.co/O/N/tree/v1/lora/").unwrap();
        assert!(folder.folder && folder.path == "lora" && folder.revision == "v1");
        assert_eq!(folder.canonical(), "https://huggingface.co/O/N/tree/v1/lora");
        let link = |text: &str| Link::parse(format!("https://hf.co/{text}").as_bytes()).unwrap();
        let request = link("O/N/blob/refs%2Fpr%2F1/a.gguf");
        assert_eq!(request.canonical(), "https://huggingface.co/O/N/blob/refs%2Fpr%2F1/a.gguf");
        assert_eq!(link("O/N/blob/refs%2fpr%2f1/a.gguf"), request);
        let (file, repo) = (link("O/N/blob/main/a.gguf"), link("o/n/blob/main/a.gguf"));
        assert!(file.same(&repo) && !file.same(&link("O/N/blob/main/A.gguf")));
        assert!(!file.is_pinned() && link(&format!("O/N/tree/{}", "a1".repeat(20))).is_pinned());
        let root = Link::parse(b"https://huggingface.co/O/N/tree/main").unwrap();
        assert_eq!(root.canonical(), "https://huggingface.co/O/N/tree/main");
        for text in [
            "O/N",
            "https://example.com/O/N/blob/main/a.gguf",
            "https://huggingface.co/O/N",
            "https://huggingface.co/O/N/blob/main",
            "https://huggingface.co/O/N/blob/main/../a.gguf",
            "https://huggingface.co/O/N/blob/main/%2e%2e/a.gguf",
            "https://huggingface.co/O/N/blob/main/a%2.gguf",
            "https://huggingface.co/O/N/blob/a%2F..%2Fb/a.gguf",
            "https://huggingface.co/datasets/O/N/blob/main/a.gguf",
        ] {
            assert_eq!(Link::parse(text.as_bytes()), None, "{text}");
        }
    }

    #[test]
    fn ids_come_from_the_file_name() {
        let get = |path: &str, taken: &[&str]| free_id("Own/Repo", path, &|id| taken.contains(&id));
        assert_eq!(get("lora/DeepSeek-V4.1 LoRA.gguf", &[]).unwrap(), "deepseek-v4.1-lora");
        assert_eq!(get("a.gguf", &["a"]).unwrap(), "own-repo-a");
        assert_eq!(get("blobs.gguf", &[]).unwrap(), "own-repo-blobs");
        assert_eq!(get("s/a.gguf", &["a", "own-repo-a"]).unwrap(), "own-repo-s-a");
        assert_eq!(get("a.gguf", &["a", "own-repo-a"]).unwrap(), "own-repo-a-2");
        assert!(free_id("Own/Repo", "a.gguf", &|_| true).is_err());
        assert!(is_shard("x/m-00001-of-00007.gguf") && !is_shard("one-of-two.gguf"));
    }
}
