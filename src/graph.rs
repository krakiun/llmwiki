use std::collections::{HashMap, HashSet, VecDeque};

use crate::indexer::FileMeta;

#[derive(Clone, Default)]
pub struct PageGraph {
    /// Outgoing links: source path → list of target paths
    pub forward: HashMap<String, Vec<String>>,
    /// Incoming links: target path → list of source paths
    pub backlinks: HashMap<String, Vec<String>>,
    /// PageRank scores per page (computed at index time, available for future use)
    #[allow(dead_code)]
    pub pagerank: HashMap<String, f32>,
    /// Semantic similarity edges
    pub similarity: HashMap<String, Vec<String>>,
}

/// Build an in-memory PageGraph from `FileMeta` entries.
/// Links and similarity are already stored in each `FileMeta` — no file I/O needed.
pub fn build_graph_from_meta(metas: &[FileMeta]) -> PageGraph {
    let mut forward: HashMap<String, Vec<String>> = HashMap::new();
    let mut backlinks: HashMap<String, Vec<String>> = HashMap::new();
    let mut similarity: HashMap<String, Vec<String>> = HashMap::new();

    for meta in metas {
        forward.insert(meta.path.clone(), meta.links.clone());
        backlinks.entry(meta.path.clone()).or_default();
        if !meta.similar.is_empty() {
            similarity.insert(meta.path.clone(), meta.similar.clone());
        }
    }

    // Build backlinks from forward edges
    for meta in metas {
        for target in &meta.links {
            backlinks.entry(target.clone()).or_default().push(meta.path.clone());
        }
    }

    let pagerank = compute_pagerank(&forward, 20, 0.85);

    PageGraph { forward, backlinks, pagerank, similarity }
}

/// BFS expansion from seed search results through the link graph.
///
/// Returns `(path, score, hop_count)` for pages reachable from seeds.
/// Seed pages themselves are NOT included in the output.
/// Score decays by 0.5 per hop relative to the seed's score.
pub fn graph_expand(
    graph: &PageGraph,
    seeds: &[(String, f32)],
    max_hops: usize,
    use_backlinks: bool,
    use_similarity: bool,
) -> Vec<(String, f32, usize)> {
    if max_hops == 0 || seeds.is_empty() {
        return vec![];
    }

    let seed_set: HashSet<&str> = seeds.iter().map(|(p, _)| p.as_str()).collect();
    // best: path → (best_score, hop_at_best_score)
    let mut best: HashMap<String, (f32, usize)> = HashMap::new();
    // queue: (path, current_hop, score_arriving_here)
    let mut queue: VecDeque<(String, usize, f32)> =
        seeds.iter().map(|(p, s)| (p.clone(), 0, *s)).collect();

    const DECAY: f32 = 0.5;
    let empty: Vec<String> = vec![];

    while let Some((path, hop, score)) = queue.pop_front() {
        if hop >= max_hops {
            continue;
        }

        let next_score = score * DECAY;
        let next_hop = hop + 1;

        let fwd = graph.forward.get(&path).unwrap_or(&empty);
        let bk = if use_backlinks {
            graph.backlinks.get(&path).unwrap_or(&empty)
        } else {
            &empty
        };
        let sim = if use_similarity {
            graph.similarity.get(&path).unwrap_or(&empty)
        } else {
            &empty
        };

        for neighbor in fwd.iter().chain(bk.iter()).chain(sim.iter()) {
            if seed_set.contains(neighbor.as_str()) {
                continue;
            }
            let cur = best.get(neighbor.as_str()).map(|(s, _)| *s).unwrap_or(0.0);
            if next_score > cur {
                best.insert(neighbor.clone(), (next_score, next_hop));
                queue.push_back((neighbor.clone(), next_hop, next_score));
            }
        }
    }

    let mut result: Vec<(String, f32, usize)> = best
        .into_iter()
        .map(|(k, (s, h))| (k, s, h))
        .collect();
    result.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    result
}

/// Resolve a raw link target to a canonical wiki path.
///
/// Tries (in order):
/// 1. Exact path match relative to source file's directory
/// 2. Case-insensitive match in the same directory
/// 3. Global filename match (for bare `[[Page]]` links in any directory)
pub fn resolve_link(
    source_path: &str,
    link: &str,
    known_paths: &HashSet<String>,
) -> Option<String> {
    use std::path::Path;

    let source_dir = Path::new(source_path)
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();

    let with_ext = if link.ends_with(".md") {
        link.to_string()
    } else {
        format!("{}.md", link)
    };

    let candidate = if source_dir.is_empty() {
        normalize_path(&with_ext)
    } else {
        normalize_path(&format!("{}/{}", source_dir, with_ext))
    };

    // 1. Exact path match
    if known_paths.contains(&candidate) {
        return Some(candidate);
    }

    // 2. Case-insensitive in same resolved directory
    let lower = candidate.to_lowercase();
    if let Some(m) = known_paths.iter().find(|p| p.to_lowercase() == lower) {
        return Some(m.clone());
    }

    // 3. Global filename match for bare [[Page]] links
    let filename = Path::new(&with_ext)
        .file_name()?
        .to_string_lossy()
        .to_lowercase();
    known_paths
        .iter()
        .find(|p| {
            Path::new(p.as_str())
                .file_name()
                .map(|n| n.to_string_lossy().to_lowercase() == filename)
                .unwrap_or(false)
        })
        .cloned()
}

fn normalize_path(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for segment in path.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            p => parts.push(p),
        }
    }
    parts.join("/")
}

fn compute_pagerank(
    forward: &HashMap<String, Vec<String>>,
    iterations: usize,
    damping: f32,
) -> HashMap<String, f32> {
    let n = forward.len();
    if n == 0 {
        return HashMap::new();
    }

    let init = 1.0_f32 / n as f32;
    let mut pr: HashMap<&str, f32> = forward.keys().map(|k| (k.as_str(), init)).collect();

    for _ in 0..iterations {
        let dangling: f32 = forward
            .iter()
            .filter(|(_, outs)| outs.is_empty())
            .map(|(p, _)| pr.get(p.as_str()).copied().unwrap_or(0.0))
            .sum();

        let base = (1.0 - damping + damping * dangling) / n as f32;
        let mut next: HashMap<&str, f32> = forward.keys().map(|k| (k.as_str(), base)).collect();

        for (page, out_links) in forward {
            if out_links.is_empty() {
                continue;
            }
            let share = damping * pr.get(page.as_str()).copied().unwrap_or(0.0)
                / out_links.len() as f32;
            for target in out_links {
                if let Some(s) = next.get_mut(target.as_str()) {
                    *s += share;
                }
            }
        }

        pr = next;
    }

    pr.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_path() {
        assert_eq!(normalize_path("wiki/bio/../other.md"), "wiki/other.md");
        assert_eq!(normalize_path("a/./b.md"), "a/b.md");
        assert_eq!(normalize_path("a/b/c.md"), "a/b/c.md");
        assert_eq!(normalize_path("./page.md"), "page.md");
    }

    fn make_meta(path: &str, links: Vec<&str>, similar: Vec<&str>) -> FileMeta {
        FileMeta {
            id: 0,
            path: path.to_string(),
            title: path.to_string(),
            description: String::new(),
            tags: vec![],
            confidence: None,
            updated: None,
            links: links.into_iter().map(String::from).collect(),
            similar: similar.into_iter().map(String::from).collect(),
            tier: Default::default(),
            created: None,
            superseded_by: None,
            supersedes: None,
            decay_rate: None,
        }
    }

    #[test]
    fn test_build_graph_from_meta() {
        let metas = vec![
            make_meta("a.md", vec!["b.md"], vec![]),
            make_meta("b.md", vec![], vec![]),
        ];
        let g = build_graph_from_meta(&metas);
        assert_eq!(g.forward["a.md"], vec!["b.md"]);
        assert!(g.backlinks["b.md"].contains(&"a.md".to_string()));
        assert!(g.backlinks["a.md"].is_empty());
    }

    #[test]
    fn test_build_graph_similarity() {
        let metas = vec![
            make_meta("a.md", vec![], vec!["b.md"]),
            make_meta("b.md", vec![], vec!["a.md"]),
        ];
        let g = build_graph_from_meta(&metas);
        assert_eq!(g.similarity["a.md"], vec!["b.md"]);
    }

    #[test]
    fn test_graph_expand_one_hop() {
        let metas = vec![
            make_meta("a.md", vec!["b.md"], vec![]),
            make_meta("b.md", vec![], vec![]),
        ];
        let g = build_graph_from_meta(&metas);
        let seeds = vec![("a.md".to_string(), 1.0_f32)];
        let expanded = graph_expand(&g, &seeds, 1, false, false);

        assert_eq!(expanded.len(), 1);
        assert_eq!(expanded[0].0, "b.md");
        assert!((expanded[0].1 - 0.5).abs() < 1e-6);
        assert_eq!(expanded[0].2, 1);
    }

    #[test]
    fn test_graph_expand_two_hops() {
        let metas = vec![
            make_meta("a.md", vec!["b.md"], vec![]),
            make_meta("b.md", vec!["c.md"], vec![]),
            make_meta("c.md", vec![], vec![]),
        ];
        let g = build_graph_from_meta(&metas);
        let seeds = vec![("a.md".to_string(), 1.0_f32)];
        let expanded = graph_expand(&g, &seeds, 2, false, false);

        let paths: Vec<&str> = expanded.iter().map(|(p, _, _)| p.as_str()).collect();
        assert!(paths.contains(&"b.md"));
        assert!(paths.contains(&"c.md"));

        let b = expanded.iter().find(|(p, _, _)| p == "b.md").unwrap();
        let c = expanded.iter().find(|(p, _, _)| p == "c.md").unwrap();
        assert!(b.1 > c.1);
        assert_eq!(b.2, 1);
        assert_eq!(c.2, 2);
    }

    #[test]
    fn test_graph_expand_backlinks() {
        let metas = vec![
            make_meta("a.md", vec![], vec![]),
            make_meta("b.md", vec!["a.md"], vec![]),
        ];
        let g = build_graph_from_meta(&metas);
        let seeds = vec![("a.md".to_string(), 1.0_f32)];

        let no_bk = graph_expand(&g, &seeds, 1, false, false);
        assert!(no_bk.is_empty());

        let with_bk = graph_expand(&g, &seeds, 1, true, false);
        assert_eq!(with_bk.len(), 1);
        assert_eq!(with_bk[0].0, "b.md");
    }

    #[test]
    fn test_graph_expand_deduplicates() {
        let metas = vec![
            make_meta("a.md", vec!["b.md"], vec![]),
            make_meta("c.md", vec!["b.md"], vec![]),
            make_meta("b.md", vec![], vec![]),
        ];
        let g = build_graph_from_meta(&metas);
        let seeds = vec![
            ("a.md".to_string(), 0.9_f32),
            ("c.md".to_string(), 0.6_f32),
        ];
        let expanded = graph_expand(&g, &seeds, 1, false, false);
        let b_entries: Vec<_> = expanded.iter().filter(|(p, _, _)| p == "b.md").collect();
        assert_eq!(b_entries.len(), 1);
        assert!((b_entries[0].1 - 0.45).abs() < 1e-6);
    }

    #[test]
    fn test_resolve_link_exact() {
        let mut known = HashSet::new();
        known.insert("wiki/bio/chloroplast.md".to_string());

        let r = resolve_link("wiki/bio/photosynthesis.md", "chloroplast.md", &known);
        assert_eq!(r, Some("wiki/bio/chloroplast.md".to_string()));
    }

    #[test]
    fn test_resolve_link_wikilink_global() {
        let mut known = HashSet::new();
        known.insert("wiki/bio/chloroplast.md".to_string());

        let r = resolve_link("wiki/notes/photosynthesis.md", "chloroplast", &known);
        assert_eq!(r, Some("wiki/bio/chloroplast.md".to_string()));
    }
}
