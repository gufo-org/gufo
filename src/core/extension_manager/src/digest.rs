//! The tree digest the store and the registry record (extension.cpp
//! `TreeDigest`): every regular file under the root, a symlink resolved but
//! named by its own path, in path component order; each hashed as its
//! `/`-joined relative name, a NUL, then its contents. Directory symlinks are
//! not followed. A file that cannot be opened hashes its name only.

use crate::error::{Result, fail};
use crate::fs;
use crate::host::Host;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Collects the regular files under `directory` as paths relative to the
/// root, which `relative` names.
fn walk(directory: &Path, relative: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    let failed = |error: std::io::Error| {
        let error = error.to_string();
        fail(&[
            b"cannot read directory ",
            fs::bytes(directory),
            b": ",
            error.as_bytes(),
        ])
    };
    for entry in std::fs::read_dir(directory).map_err(failed)? {
        let entry = entry.map_err(failed)?;
        let kind = entry.file_type().map_err(failed)?;
        let (path, name) = (entry.path(), relative.join(entry.file_name()));
        if kind.is_dir() {
            walk(&path, &name, files)?;
        } else if kind.is_file() || (kind.is_symlink() && fs::is_regular_file(&path)?) {
            files.try_reserve(1)?;
            files.push(name);
        }
    }
    Ok(())
}

/// Feeds the rest of `input` to `hasher`, through `buffer`; false when a
/// read fails.
pub fn feed(
    host: &mut impl Host,
    hasher: u64,
    input: &mut impl Read,
    buffer: &mut [u8],
) -> Result<bool> {
    loop {
        match input.read(buffer) {
            Ok(0) => return Ok(true),
            Ok(count) => host.sha256_update(hasher, &buffer[..count])?,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return Ok(false),
        }
    }
}

/// The lower-case hex SHA-256 of the tree at `root`.
pub fn tree(host: &mut impl Host, root: &Path) -> Result<String> {
    let mut files = Vec::new();
    walk(root, Path::new(""), &mut files)?;
    // `Path` orders by components, as `std::filesystem::path` does.
    files.sort();
    let hasher = host.sha256_begin()?;
    let mut buffer = vec![0u8; 1 << 16];
    for file in &files {
        let mut name = file
            .iter()
            .map(|part| part.as_encoded_bytes())
            .collect::<Vec<_>>()
            .join(&b'/');
        name.push(0);
        host.sha256_update(hasher, &name)?;
        if let Ok(mut input) = std::fs::File::open(root.join(file)) {
            feed(host, hasher, &mut input, &mut buffer)?;
        }
    }
    let hex = host.sha256_finish(hasher)?;
    Ok(String::from_utf8_lossy(&hex).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::test::Script;

    fn fed(root: &Path) -> Vec<u8> {
        let mut host = Script::default();
        tree(&mut host, root).unwrap();
        host.hashers.pop().unwrap()
    }

    #[test]
    fn names_then_contents_in_component_order() {
        let root = fs::scratch("digest-order");
        std::fs::create_dir_all(root.join("a")).unwrap();
        std::fs::write(root.join("a/b"), b"1").unwrap();
        std::fs::write(root.join("a-b"), b"2").unwrap();
        std::fs::write(root.join("Z"), b"").unwrap();
        assert_eq!(fed(&root), b"Z\0a/b\x001a-b\x002");
        fs::remove_all(&root).unwrap();
    }

    #[test]
    fn an_empty_tree_hashes_nothing() {
        let root = fs::scratch("digest-empty");
        std::fs::create_dir_all(root.join("empty/dir")).unwrap();
        assert_eq!(fed(&root), b"");
        fs::remove_all(&root).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn symlinks_and_unreadable_files() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let root = fs::scratch("digest-links");
        std::fs::create_dir_all(root.join("dir")).unwrap();
        std::fs::write(root.join("dir/file"), b"x").unwrap();
        symlink("dir/file", root.join("link")).unwrap();
        symlink("dir", root.join("dirlink")).unwrap();
        symlink("missing", root.join("dangling")).unwrap();
        std::fs::write(root.join("locked"), b"secret").unwrap();
        std::fs::set_permissions(root.join("locked"), std::fs::Permissions::from_mode(0o000))
            .unwrap();
        let readable = std::fs::File::open(root.join("locked")).is_ok();
        let locked: &[u8] = if readable {
            b"locked\0secret"
        } else {
            b"locked\0"
        };
        assert_eq!(
            fed(&root),
            [&b"dir/file\0x"[..], b"link\0x", locked].concat()
        );
        fs::remove_all(&root).unwrap();
    }

    #[test]
    fn a_missing_root_fails() {
        let root = fs::scratch("digest-missing").join("missing");
        let mut host = Script::default();
        assert!(matches!(
            tree(&mut host, &root),
            Err(crate::error::Error::Message(_))
        ));
    }
}
