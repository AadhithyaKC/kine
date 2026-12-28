use std::path::{Path, PathBuf};

/// Resolves a relative or absolute media asset path against `base_dir` (the `.kinet` script's
/// parent directory) first, falling back to the current working directory.
pub fn resolve_media_path(base_dir: &Path, asset_path: &str) -> Result<PathBuf, String> {
    let trimmed = asset_path.trim();
    if trimmed.is_empty() {
        return Err("Media asset path cannot be empty".to_string());
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        if p.exists() {
            return Ok(p.to_path_buf());
        }
        return Err(format!("Media file not found: '{}'", p.display()));
    }

    let from_base = base_dir.join(p);
    if from_base.exists() {
        return Ok(from_base);
    }

    if let Ok(cwd) = std::env::current_dir() {
        let from_cwd = cwd.join(p);
        if from_cwd.exists() {
            return Ok(from_cwd);
        }
        return Err(format!(
            "Media file '{}' not found (checked '{}' and '{}')",
            trimmed,
            from_base.display(),
            from_cwd.display()
        ));
    }

    Err(format!(
        "Media file '{}' not found (checked '{}')",
        trimmed,
        from_base.display()
    ))
}
