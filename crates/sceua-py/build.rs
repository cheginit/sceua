//! Computes a compile-time source hash exported as `sceua._core.BUILD_HASH` so tests catch
//! stale compiled extensions.

use std::fs;
use std::path::{Path, PathBuf};

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_files(&path, out);
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            if ext == "rs" || ext == "toml" {
                out.push(path);
            }
        }
    }
}

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

fn main() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("crates/sceua-py sits two levels below workspace root");

    let mut files = Vec::new();
    let root_toml = workspace_root.join("Cargo.toml");
    if root_toml.is_file() {
        files.push(root_toml);
    }
    collect_files(
        &workspace_root.join("crates").join("sceua-core"),
        &mut files,
    );
    collect_files(&workspace_root.join("crates").join("sceua-py"), &mut files);

    // Hash forward-slash paths, so Windows and Unix give the same value.
    let mut keyed: Vec<(String, PathBuf)> = files
        .into_iter()
        .map(|path| {
            let rel_posix = path
                .strip_prefix(workspace_root)
                .map(|r| r.to_string_lossy().replace('\\', "/"))
                .unwrap_or_default();
            (rel_posix, path)
        })
        .collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0));

    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for (rel_posix, path) in &keyed {
        println!("cargo:rerun-if-changed={}", path.display());
        hash = fnv1a_update(hash, rel_posix.as_bytes());
        hash = fnv1a_update(hash, &[0]);
        if let Ok(data) = fs::read(path) {
            hash = fnv1a_update(hash, &data);
        }
        hash = fnv1a_update(hash, &[0xff]);
    }

    println!("cargo:rustc-env=SCEUA_BUILD_HASH={hash:016x}");
}
