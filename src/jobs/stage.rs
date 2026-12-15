//! The small folders the engine server is pointed at. The server scans its LoRA
//! and upscaler folders on every request, so it gets folders that hold only the
//! files jobs asked for, as hard links to the owner's files (copies when a link
//! cannot be made, for example across drives).

use std::path::{Path, PathBuf};

pub struct Staging {
    pub root: PathBuf,
}

impl Staging {
    /// An empty staging folder at `root` (whatever was there is removed).
    pub fn prepare(root: PathBuf) -> Result<Self, String> {
        if root.exists() {
            std::fs::remove_dir_all(&root).map_err(|e| format!("could not clear {}: {e}", root.display()))?;
        }
        let staging = Staging { root };
        for dir in [staging.loras(), staging.upscalers()] {
            std::fs::create_dir_all(&dir).map_err(|e| format!("could not create {}: {e}", dir.display()))?;
        }
        Ok(staging)
    }

    pub fn loras(&self) -> PathBuf {
        self.root.join("loras")
    }

    pub fn upscalers(&self) -> PathBuf {
        self.root.join("upscalers")
    }

    /// Put `source` at `relative` under the LoRA folder.
    pub fn place_lora(&self, source: &Path, relative: &str) -> Result<(), String> {
        place(source, &self.loras().join(relative))
    }

    /// Make `source` the only upscaler; the engine knows it by its file stem, which is returned.
    pub fn place_upscaler(&self, source: &Path) -> Result<String, String> {
        let dir = self.upscalers();
        let name = source.file_name().ok_or_else(|| format!("{} has no file name", source.display()))?;
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten().filter(|entry| entry.file_name() != name) {
                let _ = std::fs::remove_file(entry.path());
            }
        }
        place(source, &dir.join(name))?;
        Ok(source.file_stem().map(|stem| stem.to_string_lossy().to_string()).unwrap_or_default())
    }
}

fn same_size(a: &Path, b: &Path) -> bool {
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(a), Ok(b)) => a.len() == b.len(),
        _ => false,
    }
}

/// A hard link (or a copy) of `source` at `target`, kept when it is already there.
fn place(source: &Path, target: &Path) -> Result<(), String> {
    if same_size(source, target) {
        return Ok(());
    }
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("could not create {}: {e}", parent.display()))?;
    }
    let _ = std::fs::remove_file(target);
    if std::fs::hard_link(source, target).is_ok() {
        return Ok(());
    }
    std::fs::copy(source, target)
        .map(|_| ())
        .map_err(|e| format!("could not place {} in {}: {e}", source.display(), target.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_are_placed_once_and_the_upscaler_folder_holds_one() {
        let base = std::env::temp_dir().join(format!("rupokar_stage_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let (lora, up1, up2) = (base.join("l.safetensors"), base.join("4x-a.pth"), base.join("2x-b.pth"));
        for file in [&lora, &up1, &up2] {
            std::fs::write(file, "weights").unwrap();
        }
        let staging = Staging::prepare(base.join("staging")).unwrap();
        staging.place_lora(&lora, "style/l.safetensors").unwrap();
        staging.place_lora(&lora, "style/l.safetensors").unwrap();
        assert_eq!(std::fs::read(staging.loras().join("style/l.safetensors")).unwrap(), b"weights");
        assert_eq!(staging.place_upscaler(&up1).unwrap(), "4x-a");
        assert_eq!(staging.place_upscaler(&up2).unwrap(), "2x-b");
        let left: Vec<_> = std::fs::read_dir(staging.upscalers()).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(left, vec![std::ffi::OsString::from("2x-b.pth")]);
        assert!(staging.place_lora(&base.join("missing"), "m.safetensors").is_err());
        // Preparing again starts empty; the owner's files are untouched.
        let staging = Staging::prepare(base.join("staging")).unwrap();
        assert!(!staging.loras().join("style").exists() && lora.exists());
        let _ = std::fs::remove_dir_all(base);
    }
}
