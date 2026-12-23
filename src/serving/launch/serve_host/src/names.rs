//! The model names a server answers to.

/// The primary name, which listings and responses show, and the aliases
/// requests may use as well. Names are bytes: the command line's are.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServedNames {
    pub primary: Vec<u8>,
    pub aliases: Vec<Vec<u8>>,
}

impl ServedNames {
    /// `--served-model-name` values, the first one primary.
    pub fn new(names: impl IntoIterator<Item = Vec<u8>>) -> Self {
        let mut names = names.into_iter();
        Self { primary: names.next().unwrap_or_default(), aliases: names.collect() }
    }

    /// Whether a request may ask for `name`.
    pub fn serves(&self, name: &[u8]) -> bool {
        self.primary == name || self.aliases.iter().any(|alias| alias == name)
    }
}

#[cfg(test)]
mod tests {
    use super::ServedNames;

    #[test]
    fn serves_the_primary_name_and_the_aliases() {
        let names = ServedNames::new([b"a".to_vec(), b"b\xff".to_vec(), b"c".to_vec()]);
        assert_eq!(names.primary, b"a");
        for name in [&b"a"[..], b"b\xff", b"c"] {
            assert!(names.serves(name));
        }
        for name in [&b""[..], b"A", b"b", b"d"] {
            assert!(!names.serves(name));
        }
        assert_eq!(ServedNames::new([]), ServedNames::default());
    }
}
