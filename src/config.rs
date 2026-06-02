use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Default)]
pub struct WikisConfig {
    /// Named wiki roots: name → absolute path
    #[serde(default)]
    pub wikis: HashMap<String, String>,
    /// Name of the default wiki (used when no --wiki flag is given)
    #[serde(default)]
    pub default: Option<String>,
}

impl WikisConfig {
    pub fn config_path() -> PathBuf {
        let home = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home).join(".llmwiki").join("wikis.json")
    }

    pub fn load() -> Self {
        let path = Self::config_path();
        if !path.exists() {
            return Self::default();
        }
        fs::read_to_string(&path)
            .ok()
            .and_then(|data| serde_json::from_str(&data).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) -> Result<()> {
        let path = Self::config_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create {}", parent.display()))?;
        }
        let data = serde_json::to_string_pretty(self)?;
        fs::write(&path, data)
            .with_context(|| format!("Failed to write {}", path.display()))?;
        Ok(())
    }

    pub fn add(&mut self, name: &str, path: &Path) -> Result<()> {
        let abs = fs::canonicalize(path)
            .with_context(|| format!("Path not found: {}", path.display()))?;
        self.wikis.insert(name.to_string(), abs.to_string_lossy().to_string());
        if self.default.is_none() {
            self.default = Some(name.to_string());
        }
        self.save()
    }

    pub fn remove(&mut self, name: &str) -> Result<bool> {
        let existed = self.wikis.remove(name).is_some();
        if self.default.as_deref() == Some(name) {
            self.default = self.wikis.keys().next().cloned();
        }
        if existed {
            self.save()?;
        }
        Ok(existed)
    }

    pub fn set_default(&mut self, name: &str) -> Result<()> {
        if !self.wikis.contains_key(name) {
            anyhow::bail!("Wiki '{}' not registered. Run `llmwiki wikis add {} <path>` first.", name, name);
        }
        self.default = Some(name.to_string());
        self.save()
    }

    /// Resolve a named wiki to its absolute path.
    #[allow(dead_code)]
    pub fn resolve(&self, name: &str) -> Result<PathBuf> {
        let s = self.wikis.get(name).ok_or_else(|| {
            anyhow::anyhow!(
                "Wiki '{}' not found. Registered wikis: {}",
                name,
                self.wikis.keys().cloned().collect::<Vec<_>>().join(", ")
            )
        })?;
        Ok(PathBuf::from(s))
    }

    /// All wikis as (name, path) pairs, default first.
    pub fn ordered(&self) -> Vec<(String, PathBuf)> {
        let mut pairs: Vec<(String, PathBuf)> = self
            .wikis
            .iter()
            .map(|(k, v)| (k.clone(), PathBuf::from(v)))
            .collect();
        // Put default first
        if let Some(ref def) = self.default {
            pairs.sort_by_key(|(name, _)| if name == def { 0 } else { 1 });
        } else {
            pairs.sort_by_key(|(name, _)| name.clone());
        }
        pairs
    }
}

// ── Active wiki (current.txt) ─────────────────────────────────────────────────

fn current_path() -> PathBuf {
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".llmwiki").join("current.txt")
}

/// Return the active wiki name (from ~/.llmwiki/current.txt), if set.
pub fn get_current() -> Option<String> {
    fs::read_to_string(current_path())
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Persist the active wiki name to ~/.llmwiki/current.txt.
pub fn set_current(name: &str) -> Result<()> {
    let path = current_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&path, name).context("Failed to write current.txt")?;
    Ok(())
}

/// Derive a wiki name from a path (last two path components: parent/leaf).
pub fn name_from_path(p: &Path) -> String {
    let leaf = p
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "wiki".to_string());
    let parent = p
        .parent()
        .and_then(|pp| pp.file_name())
        .map(|n| n.to_string_lossy().to_string());

    match parent {
        Some(par) if par != "." && par != "/" => format!("{}-{}", par, leaf),
        _ => leaf,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_name_from_path() {
        assert_eq!(name_from_path(Path::new("/home/user/alpha/wiki")), "alpha-wiki");
        assert_eq!(name_from_path(Path::new("/notes")), "notes");
    }
}
