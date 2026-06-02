use std::collections::HashMap;
use std::path::PathBuf;

use rmcp::{
    ServerHandler,
    model::{ServerCapabilities, ServerInfo},
    schemars, tool,
};
use serde::Deserialize;

use crate::{entities, graph, indexer, inverted, lifecycle, parser, search, writer};

#[derive(Debug, Clone)]
pub struct WikiServer {
    /// Registered wikis as (name, path). The first entry is the primary wiki.
    wikis: Vec<(String, PathBuf)>,
}

// ── Regular (non-tool) methods ────────────────────────────────────────────────

impl WikiServer {
    /// Build from a list of named wiki roots. The first entry is the primary wiki.
    pub fn new(wikis: Vec<(String, PathBuf)>) -> Self {
        Self { wikis }
    }

    /// Resolve a wiki by name, or the active wiki when name is None.
    ///
    /// Priority (when name is None):
    ///   1. `~/.llmwiki/current.txt`  ← set by `llmwiki use <name>` or switch_wiki()
    ///   2. First wiki in the list    ← set by --wiki-root at server startup
    fn resolve_wiki(&self, name: Option<&str>) -> Result<&PathBuf, String> {
        let avail = || {
            self.wikis
                .iter()
                .map(|(n, _)| n.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };

        match name {
            Some(n) => self
                .wikis
                .iter()
                .find(|(wn, _)| wn == n)
                .map(|(_, p)| p)
                .ok_or_else(|| format!("Wiki '{}' not found. Available: {}", n, avail())),
            None => {
                // Check active wiki from current.txt
                if let Some(current) = crate::config::get_current() {
                    if let Some((_, p)) = self.wikis.iter().find(|(n, _)| n == &current) {
                        return Ok(p);
                    }
                    // current.txt points to an unknown wiki — ignore silently
                }
                // Fall back to first wiki (set by --wiki-root)
                self.wikis
                    .first()
                    .map(|(_, p)| p)
                    .ok_or_else(|| "No wikis configured".to_string())
            }
        }
    }

    /// Name of the currently active wiki (from current.txt or first wiki).
    fn active_wiki_name(&self) -> &str {
        if let Some(current) = crate::config::get_current() {
            if self.wikis.iter().any(|(n, _)| n == &current) {
                // Return the owned version — we need to find it in self.wikis
                if let Some((n, _)) = self.wikis.iter().find(|(n, _)| n == &current) {
                    return n.as_str();
                }
            }
        }
        self.wikis.first().map(|(n, _)| n.as_str()).unwrap_or("unknown")
    }

    /// Returns the wiki name for a given path, only when running multi-wiki
    /// (single-wiki mode suppresses the tag to keep output clean).
    #[allow(dead_code)]
    fn wiki_name_tag(&self, path: &PathBuf) -> Option<String> {
        if self.wikis.len() <= 1 {
            None
        } else {
            self.wikis
                .iter()
                .find(|(_, p)| p == path)
                .map(|(n, _)| n.clone())
        }
    }

    /// Run search against a single wiki root and return ranked SearchResults.
    fn search_single_wiki(
        &self,
        wiki_root: &PathBuf,
        params: &SearchParams,
        wiki_name: Option<String>,
    ) -> Vec<search::SearchResult> {
        let top_k = params.top_k.unwrap_or(5);
        let mode = params.mode.as_deref().unwrap_or("hybrid");
        let use_graph = params.graph.unwrap_or(false);
        let hops = params.hops.unwrap_or(1);
        let use_backlinks = params.backlinks.unwrap_or(false);
        let use_similarity = params.similarity.unwrap_or(false);

        let raw: Vec<(String, f32)> = match mode {
            "semantic" => {
                #[cfg(feature = "semantic")]
                {
                    crate::semantic::semantic_search(wiki_root, &params.query, top_k)
                        .unwrap_or_default()
                }
                #[cfg(not(feature = "semantic"))]
                vec![]
            }
            "keyword" => inverted::keyword_search(wiki_root, &params.query, top_k)
                .unwrap_or_default(),
            _ => {
                let kw = inverted::keyword_search(wiki_root, &params.query, top_k)
                    .unwrap_or_default();
                #[cfg(feature = "semantic")]
                let sem = crate::semantic::semantic_search(wiki_root, &params.query, top_k)
                    .unwrap_or_default();
                #[cfg(not(feature = "semantic"))]
                let sem: Vec<(String, f32)> = vec![];
                search::rrf_merge(&kw, &sem, 60.0)
            }
        };

        let all_meta = indexer::load_meta(wiki_root).unwrap_or_default();
        let page_graph = if use_graph {
            Some(graph::build_graph_from_meta(&all_meta))
        } else {
            None
        };
        let meta_map: HashMap<String, indexer::FileMeta> =
            all_meta.into_iter().map(|m| (m.path.clone(), m)).collect();

        let is_semantic_only = mode == "semantic";
        let mut results: Vec<search::SearchResult> = raw
            .iter()
            .enumerate()
            .map(|(i, (path, score))| {
                let meta = meta_map.get(path);
                let description = meta.map(|m| m.description.clone()).unwrap_or_default();
                let match_locations = if !is_semantic_only {
                    inverted::get_match_locations(wiki_root, path, &params.query)
                } else {
                    vec![]
                };
                search::SearchResult {
                    rank: i + 1,
                    path: path.clone(),
                    score: *score,
                    description,
                    match_locations,
                    graph_hop: None,
                    tier: meta.map(|m| m.tier.label().to_string()),
                    superseded: meta.and_then(|m| m.superseded_by.as_ref()).is_some(),
                    wiki_name: wiki_name.clone(),
                }
            })
            .collect();

        if let Some(pg) = page_graph {
            let seed_set: std::collections::HashSet<&str> =
                raw.iter().map(|(p, _)| p.as_str()).collect();
            for (path, score, hop) in graph::graph_expand(&pg, &raw, hops, use_backlinks, use_similarity) {
                if !seed_set.contains(path.as_str()) {
                    let meta = meta_map.get(&path);
                    results.push(search::SearchResult {
                        rank: 0,
                        path,
                        score,
                        description: meta.map(|m| m.description.clone()).unwrap_or_default(),
                        match_locations: vec![],
                        graph_hop: Some(hop),
                        tier: meta.map(|m| m.tier.label().to_string()),
                        superseded: meta.and_then(|m| m.superseded_by.as_ref()).is_some(),
                        wiki_name: wiki_name.clone(),
                    });
                }
            }
            results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
            for (i, r) in results.iter_mut().enumerate() { r.rank = i + 1; }
        }

        results
    }
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct SearchParams {
    /// The search query string
    pub query: String,
    /// Search mode: "keyword", "semantic", or "hybrid" (default)
    pub mode: Option<String>,
    /// Maximum number of results to return (default: 5)
    pub top_k: Option<usize>,
    /// Expand results by following wiki links in the graph (default: false)
    pub graph: Option<bool>,
    /// BFS depth for graph expansion (default: 1, requires graph: true)
    pub hops: Option<usize>,
    /// Also follow backlinks during graph expansion (default: false)
    pub backlinks: Option<bool>,
    /// Use semantic similarity edges in addition to wiki links (default: false)
    pub similarity: Option<bool>,
    /// Target wiki name — if omitted, searches ALL registered wikis
    pub wiki: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct ReadParams {
    /// Relative path to the wiki page (e.g. "notes/topic.md")
    pub path: String,
    /// Extract only the named section by heading text
    pub section: Option<String>,
    /// Target wiki name (default: primary wiki)
    pub wiki: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct WriteParams {
    /// Relative path for the wiki page (must end with .md)
    pub path: String,
    /// Full markdown content including YAML front matter
    pub content: String,
    /// Target wiki name (default: primary wiki)
    pub wiki: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct ReindexParams {
    /// Only re-index files whose content has changed (default: true)
    pub incremental: Option<bool>,
    /// Target wiki name (default: primary wiki)
    pub wiki: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct ListParams {
    /// Filter results to pages whose path starts with this prefix
    pub path: Option<String>,
    /// Filter results to pages that include this tag
    pub tag: Option<String>,
    /// Target wiki name (default: primary wiki)
    pub wiki: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct WikiSelectParams {
    /// Target wiki name (default: active wiki)
    pub wiki: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct SwitchWikiParams {
    /// Name of the wiki to activate (from list_wikis())
    pub name: String,
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Convert arbitrary text to a URL-safe slug (max 50 chars).
fn slugify(s: &str) -> String {
    let slug: String = s
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let parts: Vec<&str> = slug.split('-').filter(|p| !p.is_empty()).collect();
    parts.join("-").chars().take(50).collect()
}

/// Build a minimal valid wiki frontmatter block.
fn make_frontmatter(title: &str, description: &str, tags: &[String], confidence: f64) -> String {
    let title = title.replace('"', "'");
    let desc: String = description.replace('"', "'").chars().take(200).collect();
    let tags_str = tags
        .iter()
        .map(|t| format!("  - {}", t))
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        "---\ntitle: \"{title}\"\ndescription: \"{desc}\"\ntags:\n{tags_str}\nconfidence: {confidence:.2}\n---\n"
    )
}

// ── New lifecycle + entity params ────────────────────────────────────────────

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct SupersedeParams {
    /// Path of the older page being replaced
    pub old_path: String,
    /// Path of the newer page that replaces it
    pub new_path: String,
    /// Target wiki name (default: primary wiki)
    pub wiki: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct GetStaleParams {
    /// Confidence threshold — pages below this are considered stale (default: 0.3)
    pub threshold: Option<f64>,
    /// Target wiki name (default: primary wiki)
    pub wiki: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct PromoteTierParams {
    /// Relative path to the wiki page
    pub path: String,
    /// Target memory tier: "working" | "episodic" | "semantic" | "procedural"
    pub tier: String,
    /// Target wiki name (default: primary wiki)
    pub wiki: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct AddEntityParams {
    /// Slug identifier, e.g. "react", "sarah-chen"
    pub id: String,
    /// Display name
    pub name: String,
    /// Type: person | project | library | concept | file | decision | bug
    pub entity_type: String,
    /// Key-value attributes, e.g. {"version": "18", "language": "JavaScript"}
    pub attributes: Option<serde_json::Value>,
    /// Wiki page where this entity was found
    pub page: Option<String>,
    /// Confidence score 0.0–1.0 (default: 0.7)
    pub confidence: Option<f64>,
    /// Target wiki name (default: primary wiki)
    pub wiki: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct AddRelationshipParams {
    /// Source entity id
    pub source: String,
    /// Target entity id
    pub target: String,
    /// Relationship type: uses | depends_on | contradicts | caused | fixed | supersedes | owns | mentioned_in | related_to | custom_string
    pub relationship: String,
    /// Confidence score 0.0–1.0 (default: 0.7)
    pub confidence: Option<f64>,
    /// Wiki page providing evidence for this relationship
    pub page: Option<String>,
    /// Target wiki name (default: primary wiki)
    pub wiki: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct GetEntitiesParams {
    /// Filter by type: person | project | library | concept | file | decision | bug
    pub entity_type: Option<String>,
    /// Case-insensitive substring search across id, name, and attributes
    pub query: Option<String>,
    /// Target wiki name (default: primary wiki)
    pub wiki: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct GraphTraverseParams {
    /// Starting entity id
    pub start: String,
    /// Optional: only follow edges of this relationship type
    pub relationship: Option<String>,
    /// Maximum hops (default: 2)
    pub max_hops: Option<usize>,
    /// Target wiki name (default: primary wiki)
    pub wiki: Option<String>,
}

// ── Phase 2 params ────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct SessionEndParams {
    /// What happened in this session — decisions, discoveries, bugs, patterns
    pub summary: String,
    /// Tags for the session page (default: ["session"])
    pub tags: Option<Vec<String>>,
    /// Target wiki name (default: primary wiki)
    pub wiki: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct ConsolidateParams {
    /// Source tier to consolidate from: "working" | "episodic" | "semantic" (default: "working")
    pub from_tier: Option<String>,
    /// Max candidate pages to return (default: 20)
    pub max_items: Option<usize>,
    /// Target wiki name (default: primary wiki)
    pub wiki: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct FileInsightParams {
    /// The question or topic that was resolved
    pub query: String,
    /// The synthesized answer worth preserving
    pub answer: String,
    /// Quality score 0.0–1.0 (only filed if ≥ min_score)
    pub score: f64,
    /// Minimum score to file — default 0.7
    pub min_score: Option<f64>,
    /// Tags (default: ["insight"])
    pub tags: Option<Vec<String>>,
    /// Target wiki name (default: primary wiki)
    pub wiki: Option<String>,
}

#[tool(tool_box)]
impl WikiServer {
    #[tool(description = "Search across all registered wikis (or a specific one with 'wiki' param). mode: 'keyword'|'semantic'|'hybrid' (default). graph: expand via wiki links. Returns JSON array with {rank, path, score, description, wiki_name?}.")]
    fn search(&self, #[tool(aggr)] params: SearchParams) -> String {
        // Determine target wikis
        let targets: Vec<(String, PathBuf)> = if let Some(ref name) = params.wiki {
            match self.resolve_wiki(Some(name.as_str())) {
                Ok(p) => vec![(name.clone(), p.clone())],
                Err(e) => return serde_json::json!({"error": e}).to_string(),
            }
        } else {
            self.wikis.clone()
        };

        let multi = targets.len() > 1;
        let mut all_results: Vec<search::SearchResult> = Vec::new();

        for (wiki_name, wiki_root) in &targets {
            let name_tag = if multi { Some(wiki_name.clone()) } else { None };
            let results = self.search_single_wiki(wiki_root, &params, name_tag);
            all_results.extend(results);
        }

        // Merge and re-rank across wikis
        if multi {
            all_results.sort_by(|a, b| {
                b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal)
            });
            for (i, r) in all_results.iter_mut().enumerate() {
                r.rank = i + 1;
            }
        }

        search::results_to_json(&all_results).to_string()
    }

    #[tool(description = "List all registered wikis with their paths, page counts, and which one is currently active. The active wiki is used by default when no 'wiki' param is specified.")]
    fn list_wikis(&self) -> String {
        let active = self.active_wiki_name().to_string();
        let wikis: Vec<_> = self
            .wikis
            .iter()
            .map(|(name, path)| {
                let metas = indexer::load_meta(path).unwrap_or_default();
                serde_json::json!({
                    "name": name,
                    "path": path.display().to_string(),
                    "pages": metas.len(),
                    "active": name == &active,
                })
            })
            .collect();
        serde_json::to_string(&wikis).unwrap_or_else(|_| "[]".to_string())
    }

    #[tool(description = "Switch the active wiki. All subsequent tool calls without an explicit 'wiki' param will use this wiki. Persisted in ~/.llmwiki/current.txt so it survives server restarts.")]
    fn switch_wiki(&self, #[tool(aggr)] params: SwitchWikiParams) -> String {
        if !self.wikis.iter().any(|(n, _)| n == &params.name) {
            let avail = self.wikis.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", ");
            return format!("Error: wiki '{}' not found. Available: {}", params.name, avail);
        }
        match crate::config::set_current(&params.name) {
            Ok(()) => serde_json::json!({
                "ok": true,
                "active_wiki": params.name,
                "message": format!("Switched to '{}'. All tools now default to this wiki.", params.name),
            }).to_string(),
            Err(e) => format!("Error: {}", e),
        }
    }

    // ── Lifecycle tools ───────────────────────────────────────────────────────

    #[tool(description = "Mark old_path as superseded by new_path. Updates both pages in the index. The superseded page will appear as [SUPERSEDED] in search results.")]
    fn supersede(&self, #[tool(aggr)] params: SupersedeParams) -> String {
        let wiki_root = match self.resolve_wiki(params.wiki.as_deref()) { Ok(p) => p.clone(), Err(e) => return format!("Error: {}", e) };
        match indexer::apply_supersession(&wiki_root, &params.old_path, &params.new_path) {
            Ok(()) => serde_json::json!({
                "ok": true,
                "old_path": params.old_path,
                "new_path": params.new_path,
            }).to_string(),
            Err(e) => format!("Error: {:#}", e),
        }
    }

    #[tool(description = "List pages whose effective confidence (after Ebbinghaus decay) is below threshold, or pages explicitly superseded. Returns JSON array of {path, tier, base_confidence, effective_confidence, days_since_update, is_stale}.")]
    fn get_stale_pages(&self, #[tool(aggr)] params: GetStaleParams) -> String {
        let wiki_root = match self.resolve_wiki(params.wiki.as_deref()) { Ok(p) => p.clone(), Err(e) => return format!("Error: {}", e) };
        let threshold = params.threshold.unwrap_or(0.3);
        match indexer::compute_decay_report(&wiki_root, threshold) {
            Ok(report) => {
                let stale: Vec<_> = report.iter()
                    .filter(|r| r.is_stale)
                    .map(|r| serde_json::json!({
                        "path": r.path,
                        "tier": r.tier,
                        "base_confidence": r.base_confidence,
                        "effective_confidence": r.effective_confidence,
                        "days_since_update": r.days_since_update,
                    }))
                    .collect();
                serde_json::to_string(&stale).unwrap_or_else(|_| "[]".to_string())
            }
            Err(e) => format!("Error: {:#}", e),
        }
    }

    #[tool(description = "Promote or demote a wiki page to a memory tier. Tier controls decay rate: working (7d), episodic (30d), semantic (180d), procedural (365d).")]
    fn promote_tier(&self, #[tool(aggr)] params: PromoteTierParams) -> String {
        let wiki_root = match self.resolve_wiki(params.wiki.as_deref()) { Ok(p) => p.clone(), Err(e) => return format!("Error: {}", e) };
        match indexer::MemoryTier::from_str(&params.tier) {
            None => format!("Error: unknown tier '{}'. Use: working | episodic | semantic | procedural", params.tier),
            Some(tier) => match indexer::set_tier(&wiki_root, &params.path, tier.clone()) {
                Ok(()) => serde_json::json!({"ok": true, "path": params.path, "tier": tier.label()}).to_string(),
                Err(e) => format!("Error: {:#}", e),
            }
        }
    }

    #[tool(description = "Show confidence decay report for all pages. Returns JSON array of {path, tier, base_confidence, effective_confidence, days_since_update, is_stale}.")]
    fn apply_decay(&self, #[tool(aggr)] params: WikiSelectParams) -> String {
        let wiki_root = match self.resolve_wiki(params.wiki.as_deref()) { Ok(p) => p.clone(), Err(e) => return format!("Error: {}", e) };
        match indexer::compute_decay_report(&wiki_root, 0.3) {
            Ok(report) => {
                let out: Vec<_> = report.iter().map(|r| serde_json::json!({
                    "path": r.path,
                    "tier": r.tier,
                    "base_confidence": r.base_confidence,
                    "effective_confidence": r.effective_confidence,
                    "days_since_update": r.days_since_update,
                    "is_stale": r.is_stale,
                })).collect();
                serde_json::to_string(&out).unwrap_or_else(|_| "[]".to_string())
            }
            Err(e) => format!("Error: {:#}", e),
        }
    }

    // ── Entity tools ──────────────────────────────────────────────────────────

    #[tool(description = "Add or update an extracted entity. If id already exists, merges pages and attributes. Returns the upserted entity as JSON.")]
    fn add_entity(&self, #[tool(aggr)] params: AddEntityParams) -> String {
        let wiki_root = match self.resolve_wiki(params.wiki.as_deref()) { Ok(p) => p.clone(), Err(e) => return format!("Error: {}", e) };
        let attrs: HashMap<String, String> = match &params.attributes {
            Some(serde_json::Value::Object(map)) => map.iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                .collect(),
            _ => HashMap::new(),
        };
        let today = lifecycle::today();
        let entity = entities::Entity {
            id: params.id,
            name: params.name,
            entity_type: entities::EntityType::from_str(&params.entity_type),
            attributes: attrs,
            pages: params.page.map(|p| vec![p]).unwrap_or_default(),
            confidence: params.confidence.unwrap_or(0.7),
            first_seen: today.clone(),
            last_updated: today,
        };
        match entities::upsert_entity(&wiki_root, entity) {
            Ok(e) => serde_json::to_string(&e).unwrap_or_else(|_| "{}".to_string()),
            Err(e) => format!("Error: {:#}", e),
        }
    }

    #[tool(description = "Add or strengthen a typed relationship between two entities. Relationship types: uses | depends_on | contradicts | caused | fixed | supersedes | owns | mentioned_in | related_to | or any custom string. Returns the relationship as JSON.")]
    fn add_relationship(&self, #[tool(aggr)] params: AddRelationshipParams) -> String {
        let wiki_root = match self.resolve_wiki(params.wiki.as_deref()) { Ok(p) => p.clone(), Err(e) => return format!("Error: {}", e) };
        let rel = entities::TypedRelationship {
            source: params.source,
            target: params.target,
            relationship: entities::RelationshipType::from_str(&params.relationship),
            confidence: params.confidence.unwrap_or(0.7),
            sources: params.page.map(|p| vec![p]).unwrap_or_default(),
            created: lifecycle::today(),
        };
        match entities::upsert_relationship(&wiki_root, rel) {
            Ok(r) => serde_json::to_string(&r).unwrap_or_else(|_| "{}".to_string()),
            Err(e) => format!("Error: {:#}", e),
        }
    }

    #[tool(description = "Search extracted entities by type and/or query string. Returns JSON array of {id, name, entity_type, attributes, pages, confidence}.")]
    fn get_entities(&self, #[tool(aggr)] params: GetEntitiesParams) -> String {
        let wiki_root = match self.resolve_wiki(params.wiki.as_deref()) { Ok(p) => p.clone(), Err(e) => return format!("Error: {}", e) };
        let all = match entities::load_entities(&wiki_root) {
            Ok(e) => e,
            Err(e) => return format!("Error: {:#}", e),
        };
        let type_filter = params.entity_type.as_deref().map(entities::EntityType::from_str);
        let found = entities::search_entities(&all, type_filter.as_ref(), params.query.as_deref());
        serde_json::to_string(&found).unwrap_or_else(|_| "[]".to_string())
    }

    #[tool(description = "BFS traversal of the entity relationship graph. Returns reachable entities with hop count. Optionally filter by relationship type.")]
    fn graph_traverse(&self, #[tool(aggr)] params: GraphTraverseParams) -> String {
        let wiki_root = match self.resolve_wiki(params.wiki.as_deref()) { Ok(p) => p.clone(), Err(e) => return format!("Error: {}", e) };
        let ents = match entities::load_entities(&wiki_root) {
            Ok(e) => e,
            Err(e) => return format!("Error: {:#}", e),
        };
        let rels = match entities::load_relationships(&wiki_root) {
            Ok(r) => r,
            Err(e) => return format!("Error: {:#}", e),
        };
        let rel_filter = params.relationship.as_deref()
            .map(entities::RelationshipType::from_str);
        let max_hops = params.max_hops.unwrap_or(2);
        let result = entities::traverse(&ents, &rels, &params.start, rel_filter.as_ref(), max_hops);
        let out: Vec<_> = result.iter().map(|(e, hop)| serde_json::json!({
            "id": e.id,
            "name": e.name,
            "entity_type": e.entity_type.label(),
            "hop": hop,
            "confidence": e.confidence,
        })).collect();
        serde_json::to_string(&out).unwrap_or_else(|_| "[]".to_string())
    }

    // ── Phase 2: session, consolidation, insight ──────────────────────────────

    #[tool(description = "Call at the start of every session. Returns the current project wiki (primary), recent working-memory, pages needing attention, and a list of other available wikis. The primary wiki is the one configured via --wiki-root for this project. Use 'wiki' param to focus on a specific wiki, or omit to get full cross-project context.")]
    fn session_start(&self, #[tool(aggr)] params: WikiSelectParams) -> String {
        let today = lifecycle::today();

        // Active wiki = set by `llmwiki use` / switch_wiki(), or first in list
        let active_name = self.active_wiki_name().to_string();
        let (primary_name, primary_root) = match self.wikis.iter().find(|(n, _)| n == &active_name) {
            Some(w) => (&w.0, &w.1),
            None => match self.wikis.first() {
                Some(w) => (&w.0, &w.1),
                None => return serde_json::json!({"error": "No wikis configured"}).to_string(),
            },
        };

        // Which wiki(s) to load detailed context for
        let focus_wikis: Vec<(&str, &PathBuf)> = match params.wiki.as_deref() {
            Some(name) => match self.resolve_wiki(Some(name)) {
                Ok(p) => vec![(name, p)],
                Err(e) => return format!("Error: {}", e),
            },
            // Default: primary wiki for detailed context
            None => vec![(primary_name.as_str(), primary_root)],
        };

        let multi = self.wikis.len() > 1;

        let mut wiki_contexts: Vec<serde_json::Value> = Vec::new();

        for (wiki_name, wiki_root) in &focus_wikis {
            let metas = indexer::load_meta(wiki_root).unwrap_or_default();

            let mut working: Vec<&indexer::FileMeta> = metas.iter()
                .filter(|m| m.tier == indexer::MemoryTier::Working && m.superseded_by.is_none())
                .collect();
            working.sort_by(|a, b| {
                let a_d = a.updated.as_deref().or(a.created.as_deref()).unwrap_or("0");
                let b_d = b.updated.as_deref().or(b.created.as_deref()).unwrap_or("0");
                b_d.cmp(a_d)
            });

            let attention: Vec<_> = metas.iter()
                .filter(|m| m.tier != indexer::MemoryTier::Working && lifecycle::is_stale(m, 0.3))
                .take(5)
                .collect();

            wiki_contexts.push(serde_json::json!({
                "wiki": wiki_name,
                "total_pages": metas.len(),
                "working_memory": working.iter().take(10).map(|m| serde_json::json!({
                    "path": m.path,
                    "title": m.title,
                    "description": m.description,
                    "updated": m.updated.as_deref().or(m.created.as_deref()),
                    "effective_confidence": lifecycle::effective_confidence(m),
                })).collect::<Vec<_>>(),
                "attention_needed": attention.iter().map(|m| serde_json::json!({
                    "path": m.path,
                    "title": m.title,
                    "tier": m.tier.label(),
                    "effective_confidence": lifecycle::effective_confidence(m),
                })).collect::<Vec<_>>(),
            }));
        }

        // Other available wikis (summary only, not full context)
        let other_wikis: Vec<serde_json::Value> = if multi {
            self.wikis.iter()
                .filter(|(n, _)| !focus_wikis.iter().any(|(fn_, _)| fn_ == n))
                .map(|(name, path)| {
                    let pages = indexer::load_meta(path)
                        .map(|m| m.len())
                        .unwrap_or(0);
                    serde_json::json!({ "wiki": name, "pages": pages })
                })
                .collect()
        } else {
            vec![]
        };

        let mut result = serde_json::json!({
            "today": today,
            "current_project": primary_name,
            "context": wiki_contexts,
        });

        if !other_wikis.is_empty() {
            result["other_wikis"] = serde_json::Value::Array(other_wikis);
            result["tip"] = serde_json::Value::String(
                format!("To search across all wikis: search(query). To focus: search(query, wiki='{}').", primary_name)
            );
        }

        result.to_string()
    }

    #[tool(description = "Call at the end of every session. Saves a summary page to working memory (wiki/sessions/YYYY-MM-DD.md). Include decisions made, bugs found, patterns observed, anything worth remembering next session.")]
    fn session_end(&self, #[tool(aggr)] params: SessionEndParams) -> String {
        let wiki_root = match self.resolve_wiki(params.wiki.as_deref()) { Ok(p) => p.clone(), Err(e) => return format!("Error: {}", e) };
        let today = lifecycle::today();
        let slug = slugify(&params.summary);
        let path = format!("wiki/sessions/{}-{}.md", today, slug);

        let tags = params.tags.unwrap_or_else(|| vec!["session".to_string()]);
        let short_desc: String = params.summary.chars().take(200).collect();
        let title = format!("Session {}", today);

        let mut content = make_frontmatter(&title, &short_desc, &tags, 0.7);
        content.push_str(&format!("\n{}\n", params.summary));

        match writer::write_page(&wiki_root, &path, &content) {
            Ok(r) => serde_json::json!({
                "filed": true,
                "created": r.created,
                "path": r.path,
            })
            .to_string(),
            Err(e) => format!("Error: {:#}", e),
        }
    }

    #[tool(description = "Return candidate pages for consolidation from a given memory tier. After calling this, read each page, write ONE consolidated page at a higher tier, then call supersede() on each original. Workflow: get_consolidation_candidates → read each → write consolidated → supersede originals → promote_tier consolidated page.")]
    fn get_consolidation_candidates(&self, #[tool(aggr)] params: ConsolidateParams) -> String {
        let wiki_root = match self.resolve_wiki(params.wiki.as_deref()) { Ok(p) => p.clone(), Err(e) => return format!("Error: {}", e) };
        let from = params
            .from_tier
            .as_deref()
            .and_then(indexer::MemoryTier::from_str)
            .unwrap_or(indexer::MemoryTier::Working);
        let max = params.max_items.unwrap_or(20);

        let metas = indexer::load_meta(&wiki_root).unwrap_or_default();
        let mut candidates: Vec<&indexer::FileMeta> = metas
            .iter()
            .filter(|m| m.tier == from && m.superseded_by.is_none())
            .collect();

        // Prioritise pages with lowest effective confidence (most decayed first)
        candidates.sort_by(|a, b| {
            lifecycle::effective_confidence(a)
                .partial_cmp(&lifecycle::effective_confidence(b))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let out: Vec<_> = candidates.iter().take(max).map(|m| serde_json::json!({
            "path": m.path,
            "title": m.title,
            "description": m.description,
            "effective_confidence": lifecycle::effective_confidence(m),
            "days_since_update": lifecycle::days_since(
                m.updated.as_deref().or(m.created.as_deref()).unwrap_or("")
            ),
        })).collect();

        serde_json::json!({
            "from_tier": from.label(),
            "count": out.len(),
            "candidates": out,
            "next_steps": format!(
                "1. Read each page with read(). 2. Write ONE consolidated page with write(). 3. Call supersede(old, new) for each original. 4. Call promote_tier(new_page, '{}') to set its tier.",
                match from {
                    indexer::MemoryTier::Working => "episodic",
                    indexer::MemoryTier::Episodic => "semantic",
                    _ => "procedural",
                }
            ),
        })
        .to_string()
    }

    #[tool(description = "File a synthesized answer back to the wiki as an insight page (wiki/insights/YYYY-MM-DD-slug.md). Only filed if score ≥ min_score (default 0.7). Use when you synthesised an answer from multiple sources that deserves to exist as a standalone fact.")]
    fn file_insight(&self, #[tool(aggr)] params: FileInsightParams) -> String {
        let wiki_root = match self.resolve_wiki(params.wiki.as_deref()) { Ok(p) => p.clone(), Err(e) => return format!("Error: {}", e) };
        let threshold = params.min_score.unwrap_or(0.7);
        if params.score < threshold {
            return serde_json::json!({
                "filed": false,
                "reason": format!("score {:.2} is below threshold {:.2}", params.score, threshold),
            })
            .to_string();
        }

        let today = lifecycle::today();
        let slug = slugify(&params.query);
        let path = format!("wiki/insights/{}-{}.md", today, slug);

        let tags = params.tags.unwrap_or_else(|| vec!["insight".to_string()]);
        let short_desc: String = params.query.chars().take(200).collect();

        let mut content = make_frontmatter(&params.query, &short_desc, &tags, params.score);
        content.push_str(&format!(
            "\n## Question\n\n{}\n\n## Answer\n\n{}\n",
            params.query, params.answer
        ));

        match writer::write_page(&wiki_root, &path, &content) {
            Ok(r) => serde_json::json!({
                "filed": true,
                "created": r.created,
                "path": r.path,
                "score": params.score,
            })
            .to_string(),
            Err(e) => format!("Error: {:#}", e),
        }
    }

    #[tool(description = "Read a wiki page. Returns full markdown content, or only the named section if 'section' is provided. Returns an error message if the file is not found.")]
    fn read(&self, #[tool(aggr)] params: ReadParams) -> String {
        let wiki_root = match self.resolve_wiki(params.wiki.as_deref()) { Ok(p) => p.clone(), Err(e) => return format!("Error: {}", e) };
        let abs_path = wiki_root.join(&params.path);

        if !abs_path.exists() {
            return format!("Error: file not found: {}", params.path);
        }

        if abs_path.extension().and_then(|e| e.to_str()) != Some("md") {
            return format!("Error: not a markdown file: {}", params.path);
        }

        match std::fs::read_to_string(&abs_path) {
            Ok(content) => {
                if let Some(heading) = params.section {
                    match parser::extract_section(&content, &heading) {
                        Some(text) => text,
                        None => format!("Section not found: \"{}\"", heading),
                    }
                } else {
                    content
                }
            }
            Err(e) => format!("Error reading file: {}", e),
        }
    }

    #[tool(description = "Write or update a wiki page. The content must include valid YAML front matter with at least 'title' and 'description'. Returns JSON {created, reindexed} on success, error string on validation failure.")]
    fn write(&self, #[tool(aggr)] params: WriteParams) -> String {
        let wiki_root = match self.resolve_wiki(params.wiki.as_deref()) { Ok(p) => p.clone(), Err(e) => return format!("Error: {}", e) };
        match writer::write_page(&wiki_root, &params.path, &params.content) {
            Ok(result) => serde_json::json!({
                "created": result.created,
                "reindexed": result.reindexed,
            })
            .to_string(),
            Err(e) => format!("Error: {:#}", e),
        }
    }

    #[tool(description = "Reindex the wiki, scanning all markdown files and rebuilding search indexes. Returns JSON {added, updated, removed, skipped}.")]
    fn reindex(&self, #[tool(aggr)] params: ReindexParams) -> String {
        let wiki_root = match self.resolve_wiki(params.wiki.as_deref()) { Ok(p) => p.clone(), Err(e) => return format!("Error: {}", e) };
        let incremental = params.incremental.unwrap_or(true);
        match indexer::index_root(&wiki_root, incremental) {
            Ok(stats) => serde_json::json!({
                "added": stats.added,
                "updated": stats.updated,
                "removed": stats.removed,
                "skipped": stats.skipped,
            })
            .to_string(),
            Err(e) => format!("Error: {:#}", e),
        }
    }

    #[tool(description = "List indexed wiki pages, optionally filtered by path prefix or tag. Returns JSON array of {path, title, description, tags} objects.")]
    fn list(&self, #[tool(aggr)] params: ListParams) -> String {
        let wiki_root = match self.resolve_wiki(params.wiki.as_deref()) { Ok(p) => p.clone(), Err(e) => return format!("Error: {}", e) };
        let metas = match indexer::load_meta(&wiki_root) {
            Ok(m) => m,
            Err(e) => return format!("Error: {:#}", e),
        };

        let filtered: Vec<_> = metas
            .iter()
            .filter(|m| {
                if let Some(ref p) = params.path {
                    if !m.path.starts_with(p.as_str()) {
                        return false;
                    }
                }
                if let Some(ref t) = params.tag {
                    if !m.tags.iter().any(|tag| tag == t) {
                        return false;
                    }
                }
                true
            })
            .map(|m| {
                serde_json::json!({
                    "path": m.path,
                    "title": m.title,
                    "description": m.description,
                    "tags": m.tags,
                })
            })
            .collect();

        serde_json::to_string(&filtered).unwrap_or_else(|_| "[]".to_string())
    }
}

#[tool(tool_box)]
impl ServerHandler for WikiServer {
    fn get_info(&self) -> ServerInfo {
        ServerInfo {
            instructions: Some(
                "llmwiki MCP server. Use search/read/write/reindex/list tools to interact with your local wiki knowledge base.".into(),
            ),
            capabilities: ServerCapabilities::builder().enable_tools().build(),
            ..Default::default()
        }
    }
}

pub async fn run_mcp_server(wikis: Vec<(String, PathBuf)>) -> anyhow::Result<()> {
    let server = WikiServer::new(wikis);
    let service = rmcp::serve_server(server, rmcp::transport::stdio()).await?;
    service.waiting().await?;
    Ok(())
}
