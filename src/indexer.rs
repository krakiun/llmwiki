use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use anyhow::{Context, Result};
use hex::encode as hex_encode;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

use crate::graph;
use crate::inverted;
use crate::lifecycle;
use crate::parser;
#[cfg(not(test))]
use crate::semantic;

// ── Memory tier ──────────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Default, PartialEq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum MemoryTier {
    #[default]
    Working,    // recent observations, not yet processed
    Episodic,   // session summaries, compressed from raw observations
    Semantic,   // cross-session facts, consolidated from episodes
    Procedural, // workflows and patterns, extracted from repeated semantics
}

impl MemoryTier {
    /// Default Ebbinghaus stability in days (time until retention drops to 1/e ≈ 36.8%)
    pub fn stability_days(&self) -> f64 {
        match self {
            Self::Working    =>   7.0,
            Self::Episodic   =>  30.0,
            Self::Semantic   => 180.0,
            Self::Procedural => 365.0,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Working    => "working",
            Self::Episodic   => "episodic",
            Self::Semantic   => "semantic",
            Self::Procedural => "procedural",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "working"    => Some(Self::Working),
            "episodic"   => Some(Self::Episodic),
            "semantic"   => Some(Self::Semantic),
            "procedural" => Some(Self::Procedural),
            _ => None,
        }
    }
}

// ── FileMeta ─────────────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone)]
pub struct FileMeta {
    pub id: u32,
    pub path: String,
    pub title: String,
    pub description: String,
    pub tags: Vec<String>,
    pub confidence: Option<f64>,
    pub updated: Option<String>,
    /// Resolved outgoing wiki links (embedded in meta.jsonl, no separate graph file)
    #[serde(default)]
    pub links: Vec<String>,
    /// Top-K semantically similar pages (populated when semantic feature is enabled)
    #[serde(default)]
    pub similar: Vec<String>,
    // ── lifecycle fields ──
    #[serde(default)]
    pub tier: MemoryTier,
    /// ISO date when the page was first indexed
    #[serde(default)]
    pub created: Option<String>,
    /// Path of the page that supersedes this one (marks this page as stale)
    #[serde(default)]
    pub superseded_by: Option<String>,
    /// Path of the older page this one supersedes
    #[serde(default)]
    pub supersedes: Option<String>,
    /// Custom Ebbinghaus stability override in days (None = use tier default)
    #[serde(default)]
    pub decay_rate: Option<f64>,
}

pub struct IndexStats {
    pub added: usize,
    pub updated: usize,
    pub removed: usize,
    pub skipped: usize,
}

pub fn ensure_index_dirs(wiki_root: &Path) -> Result<()> {
    let index_dir = wiki_root.join(".index");
    let tantivy_dir = index_dir.join("tantivy");
    fs::create_dir_all(&tantivy_dir)
        .with_context(|| format!("Failed to create {}", tantivy_dir.display()))?;
    Ok(())
}

pub fn index_root(wiki_root: &Path, incremental: bool) -> Result<IndexStats> {
    ensure_index_dirs(wiki_root)?;

    let index_dir = wiki_root.join(".index");
    let checksum_path = index_dir.join("checksum.json");
    let files_json_path = index_dir.join("files.json");
    let meta_jsonl_path = index_dir.join("meta.jsonl");

    let old_checksums: HashMap<String, String> = if checksum_path.exists() {
        let data = fs::read_to_string(&checksum_path)?;
        serde_json::from_str(&data).unwrap_or_default()
    } else {
        HashMap::new()
    };

    let file_ids: HashMap<String, u32> = if files_json_path.exists() {
        let data = fs::read_to_string(&files_json_path)?;
        serde_json::from_str(&data).unwrap_or_default()
    } else {
        HashMap::new()
    };

    let existing_meta: HashMap<String, FileMeta> = if meta_jsonl_path.exists() && incremental {
        load_meta(wiki_root)?
            .into_iter()
            .map(|m| (m.path.clone(), m))
            .collect()
    } else {
        HashMap::new()
    };

    let mut stats = IndexStats {
        added: 0,
        updated: 0,
        removed: 0,
        skipped: 0,
    };

    let mut new_checksums: HashMap<String, String> = HashMap::new();
    let mut new_file_ids: HashMap<String, u32> = HashMap::new();
    let mut result_metas: Vec<FileMeta> = Vec::new();
    let mut next_id: u32 = file_ids.values().copied().max().unwrap_or(0) + 1;

    let walker = WalkDir::new(wiki_root)
        .into_iter()
        .filter_entry(|e| {
            let name = e.file_name().to_string_lossy();
            !(e.file_type().is_dir() && name == ".index")
        })
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.file_type().is_file()
                && e.path().extension().map(|x| x == "md").unwrap_or(false)
        });

    let mut seen_paths: HashSet<String> = HashSet::new();

    for entry in walker {
        let abs_path = entry.path();
        let rel_path = abs_path
            .strip_prefix(wiki_root)
            .unwrap_or(abs_path)
            .to_string_lossy()
            .replace('\\', "/");

        seen_paths.insert(rel_path.clone());

        let content = fs::read_to_string(abs_path)
            .with_context(|| format!("Failed to read {}", abs_path.display()))?;
        let hash = hex_encode(Sha256::digest(content.as_bytes()));

        let old_hash = old_checksums.get(&rel_path);
        new_checksums.insert(rel_path.clone(), hash.clone());

        if incremental && old_hash.map(|h| h == &hash).unwrap_or(false) {
            if let Some(meta) = existing_meta.get(&rel_path) {
                new_file_ids.insert(rel_path.clone(), meta.id);
                result_metas.push(meta.clone());
                stats.skipped += 1;
                continue;
            }
        }

        match parser::parse_frontmatter(&content) {
            Ok(page_meta) => {
                let id = *file_ids.get(&rel_path).unwrap_or(&next_id);
                if !file_ids.contains_key(&rel_path) {
                    next_id += 1;
                }
                new_file_ids.insert(rel_path.clone(), id);

                let is_new = old_hash.is_none();
                if is_new {
                    stats.added += 1;
                } else {
                    stats.updated += 1;
                }

                // Preserve lifecycle fields from existing meta; set `created` for new pages
                let prev = existing_meta.get(&rel_path);
                let created = if is_new {
                    Some(lifecycle::today())
                } else {
                    prev.and_then(|m| m.created.clone())
                };

                // Store raw (unresolved) links — resolved after all paths are known
                let raw_links = parser::extract_links(&content);

                result_metas.push(FileMeta {
                    id,
                    path: rel_path,
                    title: page_meta.title,
                    description: page_meta.description,
                    tags: page_meta.tags,
                    confidence: page_meta.confidence,
                    updated: page_meta.updated,
                    links: raw_links,
                    similar: vec![],
                    tier: prev.map(|m| m.tier.clone()).unwrap_or_default(),
                    created,
                    superseded_by: prev.and_then(|m| m.superseded_by.clone()),
                    supersedes: prev.and_then(|m| m.supersedes.clone()),
                    decay_rate: prev.and_then(|m| m.decay_rate),
                });
            }
            Err(e) => {
                eprintln!("Warning: skipping {} — {}", rel_path, e);
                stats.skipped += 1;
            }
        }
    }

    for path in old_checksums.keys() {
        if !seen_paths.contains(path) {
            stats.removed += 1;
        }
    }

    // Resolve links for new/changed metas (idempotent for already-resolved ones)
    let known_paths: HashSet<String> = result_metas.iter().map(|m| m.path.clone()).collect();
    for meta in result_metas.iter_mut() {
        let source = meta.path.clone();
        let mut seen = HashSet::new();
        meta.links = std::mem::take(&mut meta.links)
            .into_iter()
            .filter_map(|l| graph::resolve_link(&source, &l, &known_paths))
            .filter(|t| *t != source && seen.insert(t.clone()))
            .collect();
    }

    // Write files.json and checksum.json (don't depend on similarity)
    write_json_atomic(&files_json_path, &new_file_ids)?;
    write_json_atomic(&checksum_path, &new_checksums)?;

    // Rebuild Tantivy/vector indices if needed
    let should_rebuild = !incremental
        || stats.added > 0
        || stats.updated > 0
        || stats.removed > 0;

    if should_rebuild {
        inverted::build_tantivy_index(wiki_root, &result_metas)?;

        #[cfg(not(test))]
        {
            eprintln!("Building vector index...");
            let embeddings = semantic::build_vector_index(wiki_root, &result_metas)?;
            if !embeddings.is_empty() {
                match semantic::build_similarity_graph(
                    wiki_root,
                    &result_metas,
                    &embeddings,
                    0.75,
                    5,
                ) {
                    Ok(sim_map) => {
                        let total: usize = sim_map.values().map(|v| v.len()).sum();
                        for meta in result_metas.iter_mut() {
                            meta.similar = sim_map.get(&meta.path).cloned().unwrap_or_default();
                        }
                        eprintln!("Added {} semantic similarity edges.", total);
                    }
                    Err(e) => eprintln!("Warning: similarity graph skipped: {}", e),
                }
            }
        }
    }

    // Write meta.jsonl last — after links and similarity are populated
    write_jsonl(&meta_jsonl_path, &result_metas)?;

    Ok(stats)
}

pub fn load_meta(wiki_root: &Path) -> Result<Vec<FileMeta>> {
    let meta_path = wiki_root.join(".index").join("meta.jsonl");
    if !meta_path.exists() {
        return Ok(Vec::new());
    }
    let file = fs::File::open(&meta_path)
        .with_context(|| format!("Failed to open {}", meta_path.display()))?;
    let reader = BufReader::new(file);
    let mut entries = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let meta: FileMeta = serde_json::from_str(&line)
            .with_context(|| format!("Failed to parse meta line: {}", line))?;
        entries.push(meta);
    }
    Ok(entries)
}

fn write_jsonl(path: &Path, entries: &[FileMeta]) -> Result<()> {
    let tmp_path = path.with_extension("jsonl.tmp");
    {
        let mut file = fs::File::create(&tmp_path)?;
        for entry in entries {
            let line = serde_json::to_string(entry)?;
            writeln!(file, "{}", line)?;
        }
        file.flush()?;
    }
    fs::rename(&tmp_path, path)?;
    Ok(())
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let tmp_path = path.with_extension("json.tmp");
    {
        let mut file = fs::File::create(&tmp_path)?;
        let data = serde_json::to_string_pretty(value)?;
        file.write_all(data.as_bytes())?;
        file.flush()?;
    }
    fs::rename(&tmp_path, path)?;
    Ok(())
}

// ── Lifecycle mutations ───────────────────────────────────────────────────────

/// Mark `old_path` as superseded by `new_path` (and vice-versa). Updates meta.jsonl.
pub fn apply_supersession(wiki_root: &Path, old_path: &str, new_path: &str) -> Result<()> {
    let mut metas = load_meta(wiki_root)?;
    let mut found_old = false;
    let mut found_new = false;
    for meta in metas.iter_mut() {
        if meta.path == old_path {
            meta.superseded_by = Some(new_path.to_string());
            found_old = true;
        }
        if meta.path == new_path {
            meta.supersedes = Some(old_path.to_string());
            found_new = true;
        }
    }
    if !found_old {
        anyhow::bail!("Page not found in index: {}", old_path);
    }
    if !found_new {
        anyhow::bail!("Page not found in index: {}", new_path);
    }
    let path = wiki_root.join(".index").join("meta.jsonl");
    write_jsonl(&path, &metas)
}

/// Promote (or demote) a page to a different memory tier.
pub fn set_tier(wiki_root: &Path, page_path: &str, tier: MemoryTier) -> Result<()> {
    let mut metas = load_meta(wiki_root)?;
    let meta = metas
        .iter_mut()
        .find(|m| m.path == page_path)
        .ok_or_else(|| anyhow::anyhow!("Page not found in index: {}", page_path))?;
    meta.tier = tier;
    let path = wiki_root.join(".index").join("meta.jsonl");
    write_jsonl(&path, &metas)
}

pub struct DecayReport {
    pub path: String,
    pub tier: String,
    pub base_confidence: f64,
    pub effective_confidence: f64,
    pub days_since_update: f64,
    pub is_stale: bool,
}

/// Compute effective confidence for every page (read-only, no writes).
pub fn compute_decay_report(wiki_root: &Path, stale_threshold: f64) -> Result<Vec<DecayReport>> {
    let metas = load_meta(wiki_root)?;
    Ok(metas
        .iter()
        .map(|m| {
            let base = m.confidence.unwrap_or(0.5);
            let effective = lifecycle::effective_confidence(m);
            let last = m.updated.as_deref().or(m.created.as_deref()).unwrap_or("");
            DecayReport {
                path: m.path.clone(),
                tier: m.tier.label().to_string(),
                base_confidence: base,
                effective_confidence: effective,
                days_since_update: lifecycle::days_since(last),
                is_stale: lifecycle::is_stale(m, stale_threshold),
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn make_wiki(dir: &Path) {
        let bio = dir.join("bio");
        fs::create_dir_all(&bio).unwrap();
        fs::write(
            bio.join("test.md"),
            "---\ntitle: Test\ndescription: A test page.\ntags: [test]\nconfidence: 0.8\n---\n\n# Test\n",
        )
        .unwrap();
    }

    #[test]
    fn test_index_and_load() {
        let tmp = TempDir::new().unwrap();
        make_wiki(tmp.path());
        let stats = index_root(tmp.path(), false).unwrap();
        assert_eq!(stats.added, 1);
        assert_eq!(stats.skipped, 0);

        let metas = load_meta(tmp.path()).unwrap();
        assert_eq!(metas.len(), 1);
        assert_eq!(metas[0].title, "Test");
        assert!(metas[0].links.is_empty());
    }

    #[test]
    fn test_incremental_skip() {
        let tmp = TempDir::new().unwrap();
        make_wiki(tmp.path());
        index_root(tmp.path(), false).unwrap();
        let stats = index_root(tmp.path(), true).unwrap();
        assert_eq!(stats.skipped, 1);
        assert_eq!(stats.added, 0);
    }

    #[test]
    fn test_links_parsed_and_resolved() {
        let tmp = TempDir::new().unwrap();
        let bio = tmp.path().join("bio");
        fs::create_dir_all(&bio).unwrap();
        fs::write(
            bio.join("photosynthesis.md"),
            "---\ntitle: Photosynthesis\ndescription: Light to glucose.\ntags: [bio]\n---\n\nSee [[chloroplast]] and [details](chloroplast.md).\n",
        ).unwrap();
        fs::write(
            bio.join("chloroplast.md"),
            "---\ntitle: Chloroplast\ndescription: Plant organelle.\ntags: [bio]\n---\n\nOrganelle.\n",
        ).unwrap();

        index_root(tmp.path(), false).unwrap();
        let metas = load_meta(tmp.path()).unwrap();
        let photo = metas.iter().find(|m| m.path.contains("photosynthesis")).unwrap();

        // Both [[chloroplast]] wikilink and [details](chloroplast.md) should resolve
        // to the same target — deduplication means only one entry
        assert_eq!(photo.links.len(), 1);
        assert!(photo.links[0].contains("chloroplast"));
    }
}
