//! The extensions `gufo --version` and `gufo diagnose` report, as text and as
//! JSON.

use std::ffi::c_void;

use crate::abi::GufoCliBytes;
use crate::machine::quote;

#[repr(C)]
pub struct GufoCliExtension {
    pub name: GufoCliBytes,
    pub version: GufoCliBytes,
    pub source: GufoCliBytes,
    pub revision: GufoCliBytes,
    pub dirty: bool,
    pub reason: GufoCliBytes,
    pub keys: *const GufoCliBytes,
    pub key_count: usize,
}

#[repr(C)]
pub struct GufoCliProvider {
    pub id: GufoCliBytes,
    pub extension: GufoCliBytes,
    pub capability: GufoCliBytes,
    pub available: bool,
    pub unavailable_reason: GufoCliBytes,
    pub accepts_unsized_tensors: bool,
    pub keys: *const GufoCliBytes,
    pub key_count: usize,
}

#[repr(C)]
pub struct GufoCliExtensionListing {
    pub api_version: GufoCliBytes,
    pub selection_mode: GufoCliBytes,
    pub built: *const GufoCliExtension,
    pub built_count: usize,
    pub excluded: *const GufoCliExtension,
    pub excluded_count: usize,
    pub providers: *const GufoCliProvider,
    pub provider_count: usize,
}

pub type GufoCliExtensionListingFn =
    Option<unsafe extern "C" fn(*mut c_void, *const GufoCliExtensionListing)>;
pub type GufoCliListExtensionsFn =
    Option<unsafe extern "C" fn(*mut c_void, GufoCliExtensionListingFn)>;

#[derive(Debug, Clone, Default)]
struct Extension<'a> {
    name: &'a [u8],
    version: &'a [u8],
    source: &'a [u8],
    /// Empty for an extension that records none.
    revision: &'a [u8],
    dirty: bool,
    reason: &'a [u8],
    keys: Vec<&'a [u8]>,
}

#[derive(Debug, Clone, Default)]
struct Provider<'a> {
    id: &'a [u8],
    extension: &'a [u8],
    capability: &'a [u8],
    available: bool,
    reason: &'a [u8],
    accepts_unsized_tensors: bool,
    keys: Vec<&'a [u8]>,
}

#[derive(Debug, Clone, Default)]
struct Listing<'a> {
    api_version: &'a [u8],
    selection_mode: &'a [u8],
    built: Vec<Extension<'a>>,
    excluded: Vec<Extension<'a>>,
    /// In registration order, the order their probes are asked in.
    providers: Vec<Provider<'a>>,
}

/// An artifact key that several providers of one capability declare. A key
/// never selects a provider: every probe of the capability is asked in
/// registration order and the first to accept a file serves it.
struct SharedKey<'a> {
    key: &'a [u8],
    capability: &'a [u8],
    providers: Vec<&'a Provider<'a>>,
}

const TEXT_GENERATION: &[u8] = b"text_generation";

impl<'a> Listing<'a> {
    /// # Safety
    /// The pointers and ranges in `listing` are valid for `'a`.
    #[allow(unsafe_code)]
    unsafe fn read(listing: &'a GufoCliExtensionListing) -> Self {
        // SAFETY: as the caller guarantees.
        let bytes = |text: GufoCliBytes| unsafe { text.get() }.unwrap_or_default();
        let keys = |keys: *const GufoCliBytes, count: usize| {
            // SAFETY: as the caller guarantees.
            let keys = unsafe { gufo_ffi::input(keys, count) }.unwrap_or_default();
            keys.iter().map(|&key| bytes(key)).collect()
        };
        let extensions = |items: *const GufoCliExtension, count: usize| {
            // SAFETY: as the caller guarantees.
            let items = unsafe { gufo_ffi::input(items, count) }.unwrap_or_default();
            items
                .iter()
                .map(|item| Extension {
                    name: bytes(item.name),
                    version: bytes(item.version),
                    source: bytes(item.source),
                    revision: bytes(item.revision),
                    dirty: item.dirty,
                    reason: bytes(item.reason),
                    keys: keys(item.keys, item.key_count),
                })
                .collect()
        };
        // SAFETY: as the caller guarantees.
        let providers = unsafe { gufo_ffi::input(listing.providers, listing.provider_count) };
        Self {
            api_version: bytes(listing.api_version),
            selection_mode: bytes(listing.selection_mode),
            built: extensions(listing.built, listing.built_count),
            excluded: extensions(listing.excluded, listing.excluded_count),
            providers: providers
                .unwrap_or_default()
                .iter()
                .map(|item| Provider {
                    id: bytes(item.id),
                    extension: bytes(item.extension),
                    capability: bytes(item.capability),
                    available: item.available,
                    reason: bytes(item.unavailable_reason),
                    accepts_unsized_tensors: item.accepts_unsized_tensors,
                    keys: keys(item.keys, item.key_count),
                })
                .collect(),
        }
    }

    fn shared_keys(&self) -> Vec<SharedKey<'_>> {
        let mut shared: Vec<SharedKey<'_>> = Vec::new();
        for provider in &self.providers {
            for &key in &provider.keys {
                let found = shared
                    .iter_mut()
                    .find(|entry| entry.key == key && entry.capability == provider.capability);
                match found {
                    // A provider may name a key twice.
                    Some(entry) if entry.providers.iter().any(|&p| std::ptr::eq(p, provider)) => {}
                    Some(entry) => entry.providers.push(provider),
                    None => shared.push(SharedKey {
                        key,
                        capability: provider.capability,
                        providers: vec![provider],
                    }),
                }
            }
        }
        shared.retain(|entry| entry.providers.len() > 1);
        shared
    }

    fn human(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut put = |parts: &[&[u8]]| parts.iter().for_each(|part| out.extend_from_slice(part));
        put(&[b"Extension API: ", self.api_version, b"\nExtension selection: "]);
        put(&[self.selection_mode, b"\nBuilt extensions:"]);
        put(&[if self.built.is_empty() { b" none\n" } else { b"\n" }]);
        for extension in &self.built {
            put(&[b"  ", &extension.title(), b"\n"]);
        }
        for provider in &self.providers {
            let state = if provider.available { b"available" } else { provider.reason };
            put(&[b"  provider ", provider.id, b": ", state, b"\n"]);
        }
        for extension in &self.excluded {
            put(&[b"  excluded ", &extension.title(), b": ", extension.reason, b"\n"]);
        }
        for shared in self.shared_keys() {
            put(&[b"  shared key ", shared.key, b" (", shared.capability]);
            put(&[b"): the first probe to accept a file serves it, asked in this order\n"]);
            let mut order = 0;
            for provider in shared.providers {
                let name = [provider.id, b" (", provider.extension, b")"].concat();
                if !provider.available {
                    put(&[b"    - ", &name, b": unavailable, ", provider.reason, b"\n"]);
                    continue;
                }
                order += 1;
                put(&[format!("    {order}. ").as_bytes(), &name]);
                if shared.capability == TEXT_GENERATION {
                    put(&[if provider.accepts_unsized_tensors {
                        b", also asked for files with unsized tensors"
                    } else {
                        b", skipped for files with unsized tensors"
                    }]);
                }
                put(&[b"\n"]);
            }
        }
        out
    }

    fn json(&self) -> Vec<u8> {
        let providers = self.providers.iter().map(|provider| {
            Json::object([
                ("id", Json::Text(provider.id)),
                ("extension", Json::Text(provider.extension)),
                ("available", Json::Bool(provider.available)),
                ("reason", Json::Text(provider.reason)),
            ])
        });
        let shared_keys = self.shared_keys().into_iter().map(|shared| {
            let order = shared.providers.iter().map(|provider| {
                let mut candidate = vec![
                    ("id", Json::Text(provider.id)),
                    ("extension", Json::Text(provider.extension)),
                    ("available", Json::Bool(provider.available)),
                ];
                if shared.capability == TEXT_GENERATION {
                    candidate.push((
                        "acceptsUnsizedTensors",
                        Json::Bool(provider.accepts_unsized_tensors),
                    ));
                }
                Json::Object(candidate)
            });
            Json::object([
                ("key", Json::Text(shared.key)),
                ("capability", Json::Text(shared.capability)),
                ("probeOrder", Json::Array(order.collect())),
            ])
        });
        let excluded = self.excluded.iter().map(|extension| {
            let mut entry = extension.members();
            entry.push(("reason", Json::Text(extension.reason)));
            entry.push((
                "keys",
                Json::Array(extension.keys.iter().map(|key| Json::Text(key)).collect()),
            ));
            Json::Object(entry)
        });
        let built = self.built.iter().map(|extension| Json::Object(extension.members()));
        let report = Json::object([
            ("extensionApiVersion", Json::Text(self.api_version)),
            ("selectionMode", Json::Text(self.selection_mode)),
            ("builtExtensions", Json::Array(built.collect())),
            ("excludedExtensions", Json::Array(excluded.collect())),
            ("providers", Json::Array(providers.collect())),
            ("sharedKeys", Json::Array(shared_keys.collect())),
        ]);
        let mut out = Vec::new();
        report.write(&mut out);
        out.push(b'\n');
        out
    }
}

impl<'a> Extension<'a> {
    /// The name, version, source and revision.
    fn title(&self) -> Vec<u8> {
        let mut title = [self.name, b" ", self.version, b" (", self.source, b")"].concat();
        if !self.revision.is_empty() {
            title.extend_from_slice(b" revision ");
            title.extend_from_slice(self.revision);
            if self.dirty {
                title.extend_from_slice(b" with uncommitted changes");
            }
        }
        title
    }

    fn members(&self) -> Vec<(&'static str, Json<'a>)> {
        let mut members = vec![
            ("name", Json::Text(self.name)),
            ("version", Json::Text(self.version)),
            ("source", Json::Text(self.source)),
        ];
        if !self.revision.is_empty() {
            members.push(("revision", Json::Text(self.revision)));
            members.push(("dirty", Json::Bool(self.dirty)));
        }
        members
    }
}

/// JSON over bytes: a source path need not be UTF-8, which gufo_json's
/// strings are.
enum Json<'a> {
    Bool(bool),
    Text(&'a [u8]),
    Array(Vec<Json<'a>>),
    Object(Vec<(&'static str, Json<'a>)>),
}

impl<'a> Json<'a> {
    fn object<const N: usize>(members: [(&'static str, Json<'a>); N]) -> Self {
        Self::Object(members.into())
    }

    /// The report nests four levels, so recursion is bounded.
    fn write(&self, out: &mut Vec<u8>) {
        match self {
            Self::Bool(value) => out.extend_from_slice(value.to_string().as_bytes()),
            Self::Text(text) => quote(text, out),
            Self::Array(items) => {
                out.push(b'[');
                for (i, item) in items.iter().enumerate() {
                    if i != 0 {
                        out.push(b',');
                    }
                    item.write(out);
                }
                out.push(b']');
            }
            Self::Object(members) => {
                out.push(b'{');
                for (i, (key, value)) in members.iter().enumerate() {
                    if i != 0 {
                        out.push(b',');
                    }
                    quote(key.as_bytes(), out);
                    out.push(b':');
                    value.write(out);
                }
                out.push(b'}');
            }
        }
    }
}

struct Rendering {
    json: bool,
    text: Vec<u8>,
}

/// # Safety
/// `context` is the `Rendering` the call lends; `listing` and what it points
/// to are valid for the call.
#[allow(unsafe_code)]
unsafe extern "C" fn receive_listing(
    context: *mut c_void,
    listing: *const GufoCliExtensionListing,
) {
    // SAFETY: as the caller guarantees.
    let (rendering, listing) =
        unsafe { (&mut *context.cast::<Rendering>(), Listing::read(&*listing)) };
    rendering.text = if rendering.json { listing.json() } else { listing.human() };
}

/// The report over the extensions `list` gives.
///
/// # Safety
/// `list` may be called.
#[allow(unsafe_code)]
pub(crate) unsafe fn report(
    list: unsafe extern "C" fn(*mut c_void, GufoCliExtensionListingFn),
    json: bool,
) -> Vec<u8> {
    let mut rendering = Rendering { json, text: Vec::new() };
    // SAFETY: as the caller guarantees; `rendering` outlives the call.
    unsafe { list((&raw mut rendering).cast(), Some(receive_listing)) };
    rendering.text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn listing() -> Listing<'static> {
        let text = |id, extension, keys: &[&'static [u8]]| Provider {
            id,
            extension,
            capability: TEXT_GENERATION,
            available: true,
            keys: keys.to_vec(),
            ..Provider::default()
        };
        let embedding = |id, extension, keys| Provider {
            capability: b"embeddings",
            ..text(id, extension, keys)
        };
        Listing {
            api_version: b"0.3.1",
            selection_mode: b"lock",
            built: vec![
                Extension {
                    name: b"first",
                    version: b"1",
                    source: b"src/\"\xff",
                    ..Extension::default()
                },
                Extension {
                    name: b"second",
                    version: b"2",
                    source: b"out",
                    revision: b"abc",
                    dirty: true,
                    ..Extension::default()
                },
            ],
            excluded: vec![Extension {
                name: b"third",
                version: b"3",
                source: b"s",
                revision: b"def",
                reason: b"requires hip",
                keys: vec![b"gguf:a", b"gguf:b"],
                ..Extension::default()
            }],
            providers: vec![
                text(b"first-text", b"first", &[b"gguf:shared", b"gguf:shared", b"gguf:only"]),
                embedding(b"first-embedding", b"first", &[b"gguf:shared", b"safetensors:pair"]),
                Provider {
                    accepts_unsized_tensors: true,
                    ..text(b"second-text", b"second", &[b"gguf:shared"])
                },
                Provider {
                    available: false,
                    reason: b"requires hip",
                    ..text(b"second-gpu-text", b"second", &[b"gguf:shared"])
                },
                embedding(b"second-embedding", b"second", &[b"safetensors:pair"]),
            ],
        }
    }

    #[test]
    fn text_names_extensions_and_shared_keys_in_probe_order() {
        let expected = b"Extension API: 0.3.1\n\
            Extension selection: lock\n\
            Built extensions:\n\
            \x20 first 1 (src/\"\xff)\n\
            \x20 second 2 (out) revision abc with uncommitted changes\n\
            \x20 provider first-text: available\n\
            \x20 provider first-embedding: available\n\
            \x20 provider second-text: available\n\
            \x20 provider second-gpu-text: requires hip\n\
            \x20 provider second-embedding: available\n\
            \x20 excluded third 3 (s) revision def: requires hip\n\
            \x20 shared key gguf:shared (text_generation): the first probe to accept a file serves \
            it, asked in this order\n\
            \x20   1. first-text (first), skipped for files with unsized tensors\n\
            \x20   2. second-text (second), also asked for files with unsized tensors\n\
            \x20   - second-gpu-text (second): unavailable, requires hip\n\
            \x20 shared key safetensors:pair (embeddings): the first probe to accept a file serves \
            it, asked in this order\n\
            \x20   1. first-embedding (first)\n\
            \x20   2. second-embedding (second)\n";
        assert_eq!(
            listing().human().escape_ascii().to_string(),
            expected.escape_ascii().to_string()
        );
        assert_eq!(
            Listing::default().human(),
            b"Extension API: \nExtension selection: \nBuilt extensions: none\n"
        );
    }

    #[test]
    fn json_has_the_same_facts() {
        let expected = [
            &br#"{"extensionApiVersion":"0.3.1","selectionMode":"lock","builtExtensions":["#[..],
            b"{\"name\":\"first\",\"version\":\"1\",\"source\":\"src/\\\"\xff\"},",
            br#"{"name":"second","version":"2","source":"out","revision":"abc","dirty":true}],"#,
            br#""excludedExtensions":[{"name":"third","version":"3","source":"s","#,
            br#""revision":"def","dirty":false,"reason":"requires hip","#,
            br#""keys":["gguf:a","gguf:b"]}],"providers":["#,
            br#"{"id":"first-text","extension":"first","available":true,"reason":""},"#,
            br#"{"id":"first-embedding","extension":"first","available":true,"reason":""},"#,
            br#"{"id":"second-text","extension":"second","available":true,"reason":""},"#,
            br#"{"id":"second-gpu-text","extension":"second","available":false,"#,
            br#""reason":"requires hip"},"#,
            br#"{"id":"second-embedding","extension":"second","available":true,"reason":""}],"#,
            br#""sharedKeys":[{"key":"gguf:shared","capability":"text_generation","probeOrder":["#,
            br#"{"id":"first-text","extension":"first","available":true,"#,
            br#""acceptsUnsizedTensors":false},"#,
            br#"{"id":"second-text","extension":"second","available":true,"#,
            br#""acceptsUnsizedTensors":true},"#,
            br#"{"id":"second-gpu-text","extension":"second","available":false,"#,
            br#""acceptsUnsizedTensors":false}]},"#,
            br#"{"key":"safetensors:pair","capability":"embeddings","probeOrder":["#,
            br#"{"id":"first-embedding","extension":"first","available":true},"#,
            br#"{"id":"second-embedding","extension":"second","available":true}]}]}"#,
            b"\n",
        ]
        .concat();
        assert_eq!(
            listing().json().escape_ascii().to_string(),
            expected.escape_ascii().to_string()
        );
    }
}
