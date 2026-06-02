mod config;
mod entities;
mod graph;
mod indexer;
mod inverted;
mod lifecycle;
mod mcp;
mod parser;
mod search;
mod semantic;
mod watcher;
mod writer;

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(author, version, about = "llmwiki — local-first wiki search and indexing")]
struct Cli {
    /// Path to the wiki root directory (defaults to current directory)
    #[arg(long, global = true)]
    wiki_root: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Initialize the .index/ directory structure in the wiki root
    Init,

    /// Index wiki files and build the search index
    Index {
        /// Only re-index files whose content has changed
        #[arg(long)]
        incremental: bool,
    },

    /// List indexed wiki pages, optionally filtered by path prefix or tag
    List {
        /// Filter by path prefix
        #[arg(long)]
        path: Option<String>,

        /// Filter by tag
        #[arg(long)]
        tag: Option<String>,
    },

    /// Search the wiki (default: hybrid keyword + semantic)
    Search {
        /// Search query
        query: String,

        /// Use keyword-only search (BM25, no semantic)
        #[arg(long)]
        keyword: bool,

        /// Use semantic-only vector search
        #[arg(long)]
        semantic: bool,

        /// Expand results via the wiki link graph (option 1)
        #[arg(long)]
        graph: bool,

        /// Number of BFS hops from seed results (requires --graph, default: 1)
        #[arg(long, default_value = "1")]
        hops: usize,

        /// Also follow backlinks during graph expansion (requires --graph)
        #[arg(long)]
        backlinks: bool,

        /// Use semantic similarity edges in addition to wiki links (requires --graph)
        #[arg(long)]
        similarity: bool,
    },

    /// Read a wiki page
    Read {
        /// Path to the page (relative to wiki root)
        path: String,

        /// Extract only the named section by heading
        #[arg(long)]
        section: Option<String>,
    },

    /// Start the MCP server (single wiki)
    Mcp,

    /// Watch for file changes and auto-index
    Watch,

    /// Start the MCP server (supports multiple wikis via --wiki flags or registry)
    Serve {
        /// Additional named wikis: name:path (can be repeated)
        /// e.g. --wiki personal:/home/user/notes --wiki alpha:/home/user/code/alpha
        #[arg(long = "wiki", value_name = "NAME:PATH")]
        extra_wikis: Vec<String>,
    },

    /// Set the active wiki — all commands default to this until changed
    ///
    /// Example: llmwiki use alpha
    Use {
        /// Name of the wiki to activate (from `llmwiki wikis list`)
        name: String,
    },

    /// Manage registered wikis (add, list, remove, set default)
    Wikis {
        #[command(subcommand)]
        action: WikisAction,
    },

    /// Write a wiki page from a file (CLI testing only)
    #[command(hide = true)]
    Write {
        /// Relative path within the wiki (must end with .md)
        path: String,
        /// Path to a local file containing the page content
        content_file: String,
    },

    /// Mark an older page as superseded by a newer one
    Supersede {
        /// Path of the page being replaced (relative to wiki root)
        old_path: String,
        /// Path of the newer page that replaces it
        new_path: String,
    },

    /// Show how confidence has decayed across all pages
    Decay {
        /// Stale threshold: pages below this effective confidence are marked stale (default: 0.3)
        #[arg(long, default_value = "0.3")]
        threshold: f64,
    },

    /// List pages whose effective confidence is below the stale threshold
    Stale {
        /// Confidence threshold (default: 0.3)
        #[arg(long, default_value = "0.3")]
        threshold: f64,
    },

    /// Set the memory tier of a page (working | episodic | semantic | procedural)
    Promote {
        /// Path to the wiki page
        path: String,
        /// Target tier
        tier: String,
    },

    /// Load session context — recent working memory, stale pages, wiki stats
    SessionStart,

    /// Save a session summary to working memory (wiki/sessions/YYYY-MM-DD.md)
    SessionEnd {
        /// What happened: decisions, discoveries, bugs, patterns
        summary: String,
    },

    /// List pages ready to be consolidated into a higher memory tier
    Consolidate {
        /// Source tier: working | episodic | semantic (default: working)
        #[arg(long, default_value = "working")]
        from: String,
        /// Max pages to show (default: 20)
        #[arg(long, default_value = "20")]
        max: usize,
    },

    /// File a synthesized answer to the wiki (wiki/insights/YYYY-MM-DD-slug.md)
    FileInsight {
        /// The question or topic
        query: String,
        /// The answer to preserve
        answer: String,
        /// Quality score 0.0–1.0 (must be ≥ min-score to file)
        #[arg(long, default_value = "0.8")]
        score: f64,
        /// Minimum score threshold (default: 0.7)
        #[arg(long, default_value = "0.7")]
        min_score: f64,
    },

    /// List extracted entities, optionally filtered by type or query
    Entities {
        /// Filter by type: person | project | library | concept | file | decision | bug
        #[arg(long)]
        r#type: Option<String>,
        /// Filter by name or attribute value (case-insensitive substring)
        #[arg(long)]
        query: Option<String>,
    },

    /// Register llmwiki as an MCP server for Claude Desktop and/or Claude Code
    SetupClaude {
        /// Configure for Claude Desktop only
        #[arg(long)]
        desktop: bool,

        /// Configure for Claude Code only
        #[arg(long)]
        code: bool,

        /// (Claude Code) Add to global ~/.claude/settings.json instead of local .mcp.json
        #[arg(long)]
        global: bool,
    },
}

#[derive(Subcommand)]
enum WikisAction {
    /// Register a wiki: llmwiki wikis add <name> <path>
    Add { name: String, path: PathBuf },
    /// List all registered wikis
    List,
    /// Remove a wiki from the registry
    Remove { name: String },
    /// Set the default wiki
    Default { name: String },
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();

    let wiki_root = cli
        .wiki_root
        .unwrap_or_else(|| std::env::current_dir().expect("Failed to get current directory"));

    if let Err(e) = run(cli.command, wiki_root).await {
        eprintln!("Error: {:#}", e);
        std::process::exit(1);
    }
}

async fn run(command: Commands, wiki_root: PathBuf) -> Result<()> {
    match command {
        Commands::Init => {
            // 1. Create .index/ directories
            indexer::ensure_index_dirs(&wiki_root)?;
            println!("Initialized .index/ in {}", wiki_root.display());

            // 2. Add .index/ to .gitignore
            let gitignore_path = wiki_root.join(".gitignore");
            let existing = if gitignore_path.exists() {
                std::fs::read_to_string(&gitignore_path)?
            } else {
                String::new()
            };
            if !existing.contains(".index/") {
                let mut content = existing;
                if !content.ends_with('\n') && !content.is_empty() {
                    content.push('\n');
                }
                content.push_str(".index/\n");
                std::fs::write(&gitignore_path, content)?;
                println!("Added .index/ to .gitignore");
            }

            // 3. Register wiki in ~/.llmwiki/wikis.json
            let wiki_abs = std::fs::canonicalize(&wiki_root)
                .unwrap_or_else(|_| wiki_root.clone());
            let mut cfg = config::WikisConfig::load();
            let already_registered = cfg.wikis.values().any(|p| PathBuf::from(p) == wiki_abs);
            if !already_registered {
                let name = config::name_from_path(&wiki_abs);
                cfg.add(&name, &wiki_abs)?;
                println!("Registered as '{}' in ~/.llmwiki/wikis.json", name);
                if cfg.wikis.len() == 1 {
                    println!("(set as default wiki)");
                }
            } else {
                println!("Wiki already registered in ~/.llmwiki/wikis.json");
            }

            // 4. Print next steps
            println!("\nNext steps:");
            println!("  llmwiki index          # build search index");
            println!("  llmwiki watch          # auto-reindex on file changes");
            println!("  llmwiki serve          # start MCP server for Claude");
            println!("  llmwiki setup-claude   # configure Claude Code / Desktop");
        }

        Commands::Index { incremental } => {
            let start = Instant::now();
            // Force full rebuild if search index files are missing
            let tantivy_meta = wiki_root.join(".index").join("tantivy").join("meta.json");
            #[cfg(feature = "semantic")]
            let index_complete =
                tantivy_meta.exists() && wiki_root.join(".index").join("vectors.usearch").exists();
            #[cfg(not(feature = "semantic"))]
            let index_complete = tantivy_meta.exists();
            let effective_incremental = incremental && index_complete;
            let stats = indexer::index_root(&wiki_root, effective_incremental)?;
            let elapsed = start.elapsed().as_secs_f64();
            let total = stats.added + stats.updated + stats.skipped;
            println!(
                "Indexed {} files ({} added, {} updated, {} skipped, {} removed) in {:.2}s",
                total, stats.added, stats.updated, stats.skipped, stats.removed, elapsed
            );
        }

        Commands::List { path, tag } => {
            let metas = indexer::load_meta(&wiki_root)?;
            let filtered: Vec<_> = metas
                .iter()
                .filter(|m| {
                    if let Some(ref p) = path {
                        if !m.path.starts_with(p.as_str()) {
                            return false;
                        }
                    }
                    if let Some(ref t) = tag {
                        if !m.tags.iter().any(|tag| tag == t) {
                            return false;
                        }
                    }
                    true
                })
                .collect();

            if filtered.is_empty() {
                println!("No pages found.");
                return Ok(());
            }

            for meta in filtered {
                println!("{}", meta.path);
                println!("  {}", meta.description);
                let tags_str = meta.tags.join(", ");
                let mut meta_parts = vec![format!("tags: [{}]", tags_str)];
                if let Some(conf) = meta.confidence {
                    meta_parts.push(format!("confidence: {:.2}", conf));
                }
                if let Some(ref upd) = meta.updated {
                    meta_parts.push(format!("updated: {}", upd));
                }
                println!("  {}", meta_parts.join(" | "));
            }
        }

        Commands::Search {
            query,
            keyword,
            semantic,
            graph,
            hops,
            backlinks,
            similarity,
        } => {
            let all_meta = indexer::load_meta(&wiki_root)?;
            // Build graph from meta before consuming the Vec into a HashMap
            let page_graph = if graph {
                Some(crate::graph::build_graph_from_meta(&all_meta))
            } else {
                None
            };
            let meta_map: HashMap<String, indexer::FileMeta> =
                all_meta.into_iter().map(|m| (m.path.clone(), m)).collect();

            let raw: Vec<(String, f32)> = if keyword {
                inverted::keyword_search(&wiki_root, &query, 10)?
            } else if semantic {
                crate::semantic::semantic_search(&wiki_root, &query, 10)?
            } else {
                let kw_raw = inverted::keyword_search(&wiki_root, &query, 10)
                    .unwrap_or_default();
                let sem_raw = crate::semantic::semantic_search(&wiki_root, &query, 10)
                    .unwrap_or_default();
                search::rrf_merge(&kw_raw, &sem_raw, 60.0)
            };

            if raw.is_empty() {
                println!("No results found for \"{}\".", query);
                return Ok(());
            }

            // Build direct results first
            let mut results: Vec<search::SearchResult> = raw
                .iter()
                .enumerate()
                .map(|(i, (path, score))| {
                    let meta = meta_map.get(path);
                    let description = meta.map(|m| m.description.clone()).unwrap_or_default();
                    let match_locations = if !semantic {
                        inverted::get_match_locations(&wiki_root, path, &query)
                    } else {
                        vec![]
                    };
                    let tier = meta.map(|m| m.tier.label().to_string());
                    let superseded = meta.and_then(|m| m.superseded_by.as_ref()).is_some();
                    search::SearchResult {
                        rank: i + 1,
                        path: path.clone(),
                        score: *score,
                        description,
                        match_locations,
                        graph_hop: None,
                        tier,
                        superseded,
                        wiki_name: None,
                    }
                })
                .collect();

            // Graph expansion
            if let Some(pg) = page_graph {
                let seed_set: std::collections::HashSet<&str> =
                    raw.iter().map(|(p, _)| p.as_str()).collect();
                let expanded =
                    crate::graph::graph_expand(&pg, &raw, hops, backlinks, similarity);
                for (path, score, hop) in expanded {
                    if !seed_set.contains(path.as_str()) {
                        let description = meta_map
                            .get(&path)
                            .map(|m| m.description.clone())
                            .unwrap_or_default();
                        let tier = meta_map.get(&path).map(|m| m.tier.label().to_string());
                        let superseded = meta_map.get(&path).and_then(|m| m.superseded_by.as_ref()).is_some();
                        results.push(search::SearchResult {
                            rank: 0,
                            path,
                            score,
                            description,
                            match_locations: vec![],
                            graph_hop: Some(hop),
                            tier,
                            superseded,
                            wiki_name: None,
                        });
                    }
                }
                results.sort_by(|a, b| {
                    b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal)
                });
                for (i, r) in results.iter_mut().enumerate() {
                    r.rank = i + 1;
                }
            }

            println!("{}", search::format_results(&results));
        }

        Commands::Read { path, section } => {
            let abs_path = wiki_root.join(&path);

            if !abs_path.exists() {
                anyhow::bail!("File not found: {}", path);
            }

            if abs_path.extension().and_then(|e| e.to_str()) != Some("md") {
                anyhow::bail!("Not a markdown file: {}", path);
            }

            let content = std::fs::read_to_string(&abs_path)
                .with_context(|| format!("Failed to read {}", path))?;

            if let Some(heading) = section {
                match parser::extract_section(&content, &heading) {
                    Some(text) => println!("{}", text),
                    None => println!("Section not found: \"{}\"", heading),
                }
            } else {
                print!("{}", content);
            }
        }

        Commands::Mcp => {
            let name = config::name_from_path(&wiki_root);
            mcp::run_mcp_server(vec![(name, wiki_root)]).await?;
        }

        Commands::Watch => {
            watcher::watch(&wiki_root)?;
        }

        Commands::Write { path, content_file } => {
            let content = std::fs::read_to_string(&content_file)
                .with_context(|| format!("Failed to read content file: {}", content_file))?;
            let result = writer::write_page(&wiki_root, &path, &content)?;
            let action = if result.created { "created" } else { "updated" };
            println!("{}: {} (reindexed: {})", action, result.path, result.reindexed);
        }

        Commands::Serve { extra_wikis } => {
            // Build the list of wikis: primary from --wiki-root, then extra --wiki flags,
            // then fill from registry if no explicit --wiki-root was given.
            let mut cfg = config::WikisConfig::load();

            // Primary wiki: from --wiki-root or registry default
            let primary_path = wiki_root.clone();
            let primary_name = config::name_from_path(&primary_path);

            let mut wikis: Vec<(String, PathBuf)> = vec![(primary_name.clone(), primary_path.clone())];

            // Add extra wikis from --wiki name:path flags
            for spec in &extra_wikis {
                if let Some((name, raw_path)) = spec.split_once(':') {
                    let path = std::fs::canonicalize(raw_path)
                        .unwrap_or_else(|_| PathBuf::from(raw_path));
                    wikis.push((name.to_string(), path));
                } else {
                    eprintln!("Warning: --wiki '{}' ignored (expected name:path format)", spec);
                }
            }

            // If primary was not explicitly given (i.e. it's current dir), supplement with registry
            let current_dir = std::env::current_dir().unwrap_or_default();
            if primary_path == current_dir {
                for (name, path) in cfg.ordered() {
                    if !wikis.iter().any(|(_, p)| *p == path) {
                        wikis.push((name, path));
                    }
                }
            }

            // Auto-register primary wiki if not already in config
            if !cfg.wikis.values().any(|p| PathBuf::from(p) == primary_path) {
                let _ = cfg.add(&primary_name, &primary_path);
            }

            // Start file watcher for primary wiki
            let wiki_root_watcher = primary_path.clone();
            std::thread::spawn(move || {
                if let Err(e) = watcher::watch(&wiki_root_watcher) {
                    eprintln!("Watcher error: {:#}", e);
                }
            });

            eprintln!("Starting llmwiki MCP server with {} wiki(s):", wikis.len());
            for (name, path) in &wikis {
                eprintln!("  [{name}] {}", path.display());
            }

            mcp::run_mcp_server(wikis).await?;
        }

        Commands::Wikis { action } => {
            let mut cfg = config::WikisConfig::load();
            match action {
                WikisAction::Add { name, path } => {
                    cfg.add(&name, &path)?;
                    println!("Registered wiki '{}' → {}", name, path.display());
                    if cfg.default.as_deref() == Some(&name) {
                        println!("(set as default)");
                    }
                }
                WikisAction::List => {
                    let ordered = cfg.ordered();
                    if ordered.is_empty() {
                        println!("No wikis registered. Use `llmwiki wikis add <name> <path>`.");
                    } else {
                        for (name, path) in &ordered {
                            let marker = if cfg.default.as_deref() == Some(name) { " *" } else { "" };
                            println!("  {}{} → {}", name, marker, path.display());
                        }
                        println!("\n* = default wiki");
                    }
                }
                WikisAction::Remove { name } => {
                    if cfg.remove(&name)? {
                        println!("Removed wiki '{}'.", name);
                    } else {
                        println!("Wiki '{}' not found.", name);
                    }
                }
                WikisAction::Default { name } => {
                    cfg.set_default(&name)?;
                    println!("Default wiki set to '{}'.", name);
                }
            }
        }

        Commands::Use { name } => {
            let cfg = config::WikisConfig::load();
            if !cfg.wikis.contains_key(&name) {
                let available = cfg.wikis.keys().cloned().collect::<Vec<_>>().join(", ");
                anyhow::bail!("Wiki '{}' not registered. Available: {}", name, available);
            }
            config::set_current(&name)?;
            println!("Active wiki set to '{}'.", name);
        }

        Commands::Supersede { old_path, new_path } => {
            indexer::apply_supersession(&wiki_root, &old_path, &new_path)?;
            println!("Marked {} as superseded by {}.", old_path, new_path);
        }

        Commands::Decay { threshold } => {
            let report = indexer::compute_decay_report(&wiki_root, threshold)?;
            if report.is_empty() {
                println!("No indexed pages found.");
                return Ok(());
            }
            println!("{:<50} {:>8} {:>8} {:>8} {:>10}",
                "page", "base", "effect.", "days", "tier");
            println!("{}", "-".repeat(90));
            for r in &report {
                let stale_marker = if r.is_stale { " ← STALE" } else { "" };
                println!("{:<50} {:>7.2} {:>7.2} {:>8.0} {:>10}{}",
                    r.path, r.base_confidence, r.effective_confidence,
                    r.days_since_update, r.tier, stale_marker);
            }
            let stale = report.iter().filter(|r| r.is_stale).count();
            println!("\n{} pages total, {} stale (threshold: {:.2})", report.len(), stale, threshold);
        }

        Commands::Stale { threshold } => {
            let report = indexer::compute_decay_report(&wiki_root, threshold)?;
            let stale: Vec<_> = report.iter().filter(|r| r.is_stale).collect();
            if stale.is_empty() {
                println!("No stale pages below threshold {:.2}.", threshold);
                return Ok(());
            }
            for r in &stale {
                let reason = if r.effective_confidence < threshold {
                    format!("confidence {:.2} (decayed from {:.2})", r.effective_confidence, r.base_confidence)
                } else {
                    "explicitly superseded".to_string()
                };
                println!("{} — {}", r.path, reason);
            }
            println!("\n{} stale page(s) found.", stale.len());
        }

        Commands::Promote { path, tier } => {
            let tier = indexer::MemoryTier::from_str(&tier)
                .ok_or_else(|| anyhow::anyhow!("Unknown tier '{}'. Use: working | episodic | semantic | procedural", tier))?;
            indexer::set_tier(&wiki_root, &path, tier.clone())?;
            println!("Promoted {} to tier '{}'.", path, tier.label());
        }

        Commands::SessionStart => {
            let metas = indexer::load_meta(&wiki_root)?;
            let today = lifecycle::today();

            let mut working: Vec<&indexer::FileMeta> = metas
                .iter()
                .filter(|m| {
                    m.tier == indexer::MemoryTier::Working && m.superseded_by.is_none()
                })
                .collect();
            working.sort_by(|a, b| {
                let a_d = a.updated.as_deref().or(a.created.as_deref()).unwrap_or("0");
                let b_d = b.updated.as_deref().or(b.created.as_deref()).unwrap_or("0");
                b_d.cmp(a_d)
            });

            let attention: Vec<_> = metas
                .iter()
                .filter(|m| lifecycle::is_stale(m, 0.3) && m.tier != indexer::MemoryTier::Working)
                .take(5)
                .collect();

            println!("Session: {}", today);
            println!("Wiki: {} pages total\n", metas.len());

            if !working.is_empty() {
                println!("Working memory ({} pages):", working.len());
                for m in working.iter().take(10) {
                    let eff = lifecycle::effective_confidence(m);
                    println!("  [{:.2}] {} — {}", eff, m.path, m.description);
                }
            }
            if !attention.is_empty() {
                println!("\nNeeds attention:");
                for m in &attention {
                    println!("  [{}] {} (conf {:.2})", m.tier.label(), m.path, lifecycle::effective_confidence(m));
                }
            }
        }

        Commands::SessionEnd { summary } => {
            let today = lifecycle::today();
            let slug: String = summary.to_lowercase().chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
                .collect::<String>()
                .split('-').filter(|p| !p.is_empty()).collect::<Vec<_>>()
                .join("-").chars().take(50).collect();
            let path = format!("wiki/sessions/{}-{}.md", today, slug);
            let short_desc: String = summary.chars().take(200).collect();
            let content = format!(
                "---\ntitle: \"Session {today}\"\ndescription: \"{short_desc}\"\ntags:\n  - session\nconfidence: 0.70\n---\n\n{summary}\n"
            );
            let result = writer::write_page(&wiki_root, &path, &content)?;
            let action = if result.created { "Created" } else { "Updated" };
            println!("{}: {}", action, result.path);
        }

        Commands::Consolidate { from, max } => {
            let tier = indexer::MemoryTier::from_str(&from)
                .ok_or_else(|| anyhow::anyhow!("Unknown tier '{}'. Use: working | episodic | semantic", from))?;
            let metas = indexer::load_meta(&wiki_root)?;
            let mut candidates: Vec<&indexer::FileMeta> = metas.iter()
                .filter(|m| m.tier == tier && m.superseded_by.is_none())
                .collect();
            candidates.sort_by(|a, b| {
                lifecycle::effective_confidence(a)
                    .partial_cmp(&lifecycle::effective_confidence(b))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let shown: Vec<_> = candidates.iter().take(max).collect();
            if shown.is_empty() {
                println!("No '{}' tier pages found.", from);
                return Ok(());
            }
            println!("{} candidates from '{}' tier (lowest confidence first):\n", shown.len(), from);
            for m in &shown {
                println!("  [{:.2}] {}", lifecycle::effective_confidence(m), m.path);
                println!("    {}", m.description);
            }
            let next_tier = match tier {
                indexer::MemoryTier::Working => "episodic",
                indexer::MemoryTier::Episodic => "semantic",
                _ => "procedural",
            };
            println!("\nNext steps: read each page, write ONE consolidated page, call `supersede` on originals, then `promote` to '{}'.", next_tier);
        }

        Commands::FileInsight { query, answer, score, min_score } => {
            if score < min_score {
                println!("Not filed: score {:.2} is below threshold {:.2}.", score, min_score);
                return Ok(());
            }
            let today = lifecycle::today();
            let slug: String = query.to_lowercase().chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
                .collect::<String>()
                .split('-').filter(|p| !p.is_empty()).collect::<Vec<_>>()
                .join("-").chars().take(50).collect();
            let path = format!("wiki/insights/{}-{}.md", today, slug);
            let short_desc: String = query.chars().take(200).collect();
            let content = format!(
                "---\ntitle: \"{query}\"\ndescription: \"{short_desc}\"\ntags:\n  - insight\nconfidence: {score:.2}\n---\n\n## Question\n\n{query}\n\n## Answer\n\n{answer}\n"
            );
            let result = writer::write_page(&wiki_root, &path, &content)?;
            let action = if result.created { "Filed" } else { "Updated" };
            println!("{}: {} (score: {:.2})", action, result.path, score);
        }

        Commands::Entities { r#type, query } => {
            let entity_type = r#type.as_deref().map(entities::EntityType::from_str);
            let all = entities::load_entities(&wiki_root)?;
            let found = entities::search_entities(&all, entity_type.as_ref(), query.as_deref());
            if found.is_empty() {
                println!("No entities found.");
                return Ok(());
            }
            for e in found {
                let attrs: Vec<String> = e.attributes.iter()
                    .map(|(k, v)| format!("{}={}", k, v))
                    .collect();
                let attrs_str = if attrs.is_empty() { String::new() } else { format!("  {{{}}}", attrs.join(", ")) };
                println!("[{}] {}  ({}){}", e.entity_type.label(), e.name, e.id, attrs_str);
                if !e.pages.is_empty() {
                    println!("  pages: {}", e.pages.join(", "));
                }
            }
        }

        Commands::SetupClaude {
            desktop,
            code,
            global,
        } => {
            // If neither --desktop nor --code specified, do both
            let do_desktop = desktop || !code;
            let do_code = code || !desktop;

            if do_desktop {
                setup_claude_desktop(&wiki_root)?;
            }
            if do_code {
                setup_claude_code(&wiki_root, global)?;
            }
        }
    }

    Ok(())
}

fn claude_desktop_config_path() -> Result<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var("HOME").context("HOME not set")?;
        Ok(PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("Claude")
            .join("claude_desktop_config.json"))
    }
    #[cfg(target_os = "windows")]
    {
        let appdata = std::env::var("APPDATA").context("APPDATA not set")?;
        Ok(PathBuf::from(appdata)
            .join("Claude")
            .join("claude_desktop_config.json"))
    }
    #[cfg(target_os = "linux")]
    {
        let home = std::env::var("HOME").context("HOME not set")?;
        Ok(PathBuf::from(home)
            .join(".config")
            .join("Claude")
            .join("claude_desktop_config.json"))
    }
}

fn resolve_binary_and_wiki(wiki_root: &PathBuf) -> Result<(PathBuf, PathBuf)> {
    let binary_path = std::env::current_exe()
        .context("Failed to determine binary path")?
        .canonicalize()
        .context("Failed to canonicalize binary path")?;
    let wiki_root_abs = std::fs::canonicalize(wiki_root)
        .with_context(|| format!("Wiki root not found: {}", wiki_root.display()))?;
    Ok((binary_path, wiki_root_abs))
}

fn mcp_server_entry(binary_path: &PathBuf, wiki_root_abs: &PathBuf) -> serde_json::Value {
    serde_json::json!({
        "command": binary_path.to_string_lossy(),
        "args": ["serve", "--wiki-root", wiki_root_abs.to_string_lossy()]
    })
}

fn upsert_mcp_server(
    config_path: &PathBuf,
    server_name: &str,
    entry: serde_json::Value,
) -> Result<bool> {
    let mut config: serde_json::Value = if config_path.exists() {
        let data = std::fs::read_to_string(config_path)
            .with_context(|| format!("Failed to read {}", config_path.display()))?;
        serde_json::from_str(&data)
            .with_context(|| format!("Invalid JSON in {}", config_path.display()))?
    } else {
        serde_json::json!({})
    };

    if config.get("mcpServers").is_none() {
        config["mcpServers"] = serde_json::json!({});
    }

    let servers = config["mcpServers"]
        .as_object_mut()
        .ok_or_else(|| anyhow!("mcpServers is not an object"))?;

    let already_exists = servers.contains_key(server_name);
    servers.insert(server_name.to_string(), entry);

    if let Some(parent) = config_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create {}", parent.display()))?;
    }

    let formatted = serde_json::to_string_pretty(&config)?;
    std::fs::write(config_path, formatted)
        .with_context(|| format!("Failed to write {}", config_path.display()))?;

    Ok(already_exists)
}

fn setup_claude_code(wiki_root: &PathBuf, global: bool) -> Result<()> {
    let (binary_path, wiki_root_abs) = resolve_binary_and_wiki(wiki_root)?;
    let entry = mcp_server_entry(&binary_path, &wiki_root_abs);

    // Derive a unique server name from wiki folder name
    let wiki_name = wiki_root_abs
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("llmwiki");
    let server_name = format!("llmwiki-{}", wiki_name);

    if global {
        // Write to ~/.claude/settings.json
        let home = std::env::var("HOME").context("HOME not set")?;
        let config_path = PathBuf::from(home)
            .join(".claude")
            .join("settings.json");

        let already_exists = upsert_mcp_server(&config_path, &server_name, entry)?;

        let action = if already_exists { "Updated" } else { "Added" };
        println!("{} {} in {}", action, server_name, config_path.display());
    } else {
        // Write .mcp.json in the wiki root
        let config_path = wiki_root_abs.join(".mcp.json");

        let already_exists = upsert_mcp_server(&config_path, "llmwiki", entry)?;

        let action = if already_exists { "Updated" } else { "Created" };
        println!("{} {}", action, config_path.display());
    }

    println!("  command: {}", binary_path.display());
    println!("  wiki-root: {}", wiki_root_abs.display());
    Ok(())
}

fn setup_claude_desktop(wiki_root: &PathBuf) -> Result<()> {
    let config_path = claude_desktop_config_path()?;
    let (binary_path, wiki_root_abs) = resolve_binary_and_wiki(wiki_root)?;
    let entry = mcp_server_entry(&binary_path, &wiki_root_abs);

    let already_exists = upsert_mcp_server(&config_path, "llmwiki", entry)?;

    let action = if already_exists { "Updated" } else { "Added" };
    println!("{} llmwiki in {}", action, config_path.display());
    println!("  command: {}", binary_path.display());
    println!("  wiki-root: {}", wiki_root_abs.display());
    println!("\nRestart Claude Desktop to pick up the changes.");

    Ok(())
}
