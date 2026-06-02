use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

// ── Types ───────────────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum EntityType {
    Person,
    Project,
    Library,
    Concept,
    File,
    Decision,
    Bug,
    #[serde(other)]
    Other,
}

impl EntityType {
    pub fn from_str(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "person"   => Self::Person,
            "project"  => Self::Project,
            "library"  => Self::Library,
            "concept"  => Self::Concept,
            "file"     => Self::File,
            "decision" => Self::Decision,
            "bug"      => Self::Bug,
            _          => Self::Other,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Person   => "person",
            Self::Project  => "project",
            Self::Library  => "library",
            Self::Concept  => "concept",
            Self::File     => "file",
            Self::Decision => "decision",
            Self::Bug      => "bug",
            Self::Other    => "other",
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Entity {
    /// Slug identifier, e.g. "react", "sarah-chen"
    pub id: String,
    pub name: String,
    pub entity_type: EntityType,
    #[serde(default)]
    pub attributes: HashMap<String, String>,
    /// Wiki pages where this entity appears
    #[serde(default)]
    pub pages: Vec<String>,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    pub first_seen: String,
    pub last_updated: String,
}

fn default_confidence() -> f64 {
    0.7
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum RelationshipType {
    Uses,
    DependsOn,
    Contradicts,
    Caused,
    Fixed,
    Supersedes,
    Owns,
    MentionedIn,
    RelatedTo,
    #[serde(untagged)]
    Custom(String),
}

impl RelationshipType {
    pub fn from_str(s: &str) -> Self {
        match s.to_lowercase().replace([' ', '-'], "_").as_str() {
            "uses"         => Self::Uses,
            "depends_on"   => Self::DependsOn,
            "contradicts"  => Self::Contradicts,
            "caused"       => Self::Caused,
            "fixed"        => Self::Fixed,
            "supersedes"   => Self::Supersedes,
            "owns"         => Self::Owns,
            "mentioned_in" => Self::MentionedIn,
            "related_to"   => Self::RelatedTo,
            other          => Self::Custom(other.to_string()),
        }
    }

    #[allow(dead_code)]
    pub fn label(&self) -> String {
        match self {
            Self::Uses        => "uses".to_string(),
            Self::DependsOn   => "depends_on".to_string(),
            Self::Contradicts => "contradicts".to_string(),
            Self::Caused      => "caused".to_string(),
            Self::Fixed       => "fixed".to_string(),
            Self::Supersedes  => "supersedes".to_string(),
            Self::Owns        => "owns".to_string(),
            Self::MentionedIn => "mentioned_in".to_string(),
            Self::RelatedTo   => "related_to".to_string(),
            Self::Custom(s)   => s.clone(),
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct TypedRelationship {
    pub source: String,
    pub target: String,
    pub relationship: RelationshipType,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    /// Pages that provide evidence for this relationship
    #[serde(default)]
    pub sources: Vec<String>,
    pub created: String,
}

// ── Persistence ─────────────────────────────────────────────────────────────

pub fn entities_path(wiki_root: &Path) -> std::path::PathBuf {
    wiki_root.join(".index").join("entities.jsonl")
}

pub fn relationships_path(wiki_root: &Path) -> std::path::PathBuf {
    wiki_root.join(".index").join("relationships.jsonl")
}

pub fn load_entities(wiki_root: &Path) -> Result<Vec<Entity>> {
    let path = entities_path(wiki_root);
    if !path.exists() {
        return Ok(vec![]);
    }
    let file = fs::File::open(&path)?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let e: Entity = serde_json::from_str(&line)
            .with_context(|| format!("Failed to parse entity: {}", line))?;
        out.push(e);
    }
    Ok(out)
}

pub fn save_entities(wiki_root: &Path, entities: &[Entity]) -> Result<()> {
    let path = entities_path(wiki_root);
    let tmp = path.with_extension("jsonl.tmp");
    let mut file = fs::File::create(&tmp)?;
    for e in entities {
        writeln!(file, "{}", serde_json::to_string(e)?)?;
    }
    file.flush()?;
    fs::rename(&tmp, &path)?;
    Ok(())
}

pub fn load_relationships(wiki_root: &Path) -> Result<Vec<TypedRelationship>> {
    let path = relationships_path(wiki_root);
    if !path.exists() {
        return Ok(vec![]);
    }
    let file = fs::File::open(&path)?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let r: TypedRelationship = serde_json::from_str(&line)
            .with_context(|| format!("Failed to parse relationship: {}", line))?;
        out.push(r);
    }
    Ok(out)
}

pub fn save_relationships(wiki_root: &Path, rels: &[TypedRelationship]) -> Result<()> {
    let path = relationships_path(wiki_root);
    let tmp = path.with_extension("jsonl.tmp");
    let mut file = fs::File::create(&tmp)?;
    for r in rels {
        writeln!(file, "{}", serde_json::to_string(r)?)?;
    }
    file.flush()?;
    fs::rename(&tmp, &path)?;
    Ok(())
}

// ── Upsert operations ───────────────────────────────────────────────────────

/// Add or update an entity. If the id already exists, merges pages and
/// attributes, and raises confidence if the new value is higher.
pub fn upsert_entity(wiki_root: &Path, entity: Entity) -> Result<Entity> {
    let mut entities = load_entities(wiki_root)?;
    if let Some(existing) = entities.iter_mut().find(|e| e.id == entity.id) {
        for page in &entity.pages {
            if !existing.pages.contains(page) {
                existing.pages.push(page.clone());
            }
        }
        for (k, v) in &entity.attributes {
            existing.attributes.insert(k.clone(), v.clone());
        }
        if entity.confidence > existing.confidence {
            existing.confidence = entity.confidence;
        }
        existing.last_updated = entity.last_updated.clone();
        let result = existing.clone();
        save_entities(wiki_root, &entities)?;
        Ok(result)
    } else {
        let result = entity.clone();
        entities.push(entity);
        save_entities(wiki_root, &entities)?;
        Ok(result)
    }
}

/// Add or strengthen a typed relationship. If the same (source, target, type)
/// already exists, merges evidence pages and slightly increases confidence.
pub fn upsert_relationship(wiki_root: &Path, rel: TypedRelationship) -> Result<TypedRelationship> {
    let mut rels = load_relationships(wiki_root)?;
    let existing = rels.iter_mut().find(|r| {
        r.source == rel.source && r.target == rel.target && r.relationship == rel.relationship
    });
    if let Some(existing) = existing {
        for page in &rel.sources {
            if !existing.sources.contains(page) {
                existing.sources.push(page.clone());
            }
        }
        // Each new evidence source strengthens confidence (diminishing returns)
        existing.confidence = (existing.confidence + (1.0 - existing.confidence) * 0.1).min(0.99);
        let result = existing.clone();
        save_relationships(wiki_root, &rels)?;
        Ok(result)
    } else {
        let result = rel.clone();
        rels.push(rel);
        save_relationships(wiki_root, &rels)?;
        Ok(result)
    }
}

// ── Graph traversal ─────────────────────────────────────────────────────────

/// BFS traversal of the entity relationship graph starting from `start_id`.
/// Returns `(entity, hop_count)` for all reachable entities, optionally
/// filtered to a specific relationship type.
pub fn traverse(
    entities: &[Entity],
    rels: &[TypedRelationship],
    start_id: &str,
    rel_filter: Option<&RelationshipType>,
    max_hops: usize,
) -> Vec<(Entity, usize)> {
    let entity_map: HashMap<&str, &Entity> =
        entities.iter().map(|e| (e.id.as_str(), e)).collect();

    let mut visited: HashSet<String> = HashSet::from([start_id.to_string()]);
    let mut result: Vec<(Entity, usize)> = Vec::new();
    let mut queue: VecDeque<(String, usize)> = VecDeque::from([(start_id.to_string(), 0)]);

    while let Some((id, hop)) = queue.pop_front() {
        if hop >= max_hops {
            continue;
        }
        let neighbors: Vec<&str> = rels
            .iter()
            .filter(|r| {
                (r.source == id || r.target == id)
                    && rel_filter.map(|f| f == &r.relationship).unwrap_or(true)
            })
            .map(|r| if r.source == id { r.target.as_str() } else { r.source.as_str() })
            .collect();

        for neighbor in neighbors {
            if !visited.contains(neighbor) {
                visited.insert(neighbor.to_string());
                if let Some(entity) = entity_map.get(neighbor) {
                    result.push(((*entity).clone(), hop + 1));
                    queue.push_back((neighbor.to_string(), hop + 1));
                }
            }
        }
    }
    result
}

/// Filter entities by type and/or query string (searches id, name, attributes).
pub fn search_entities<'a>(
    entities: &'a [Entity],
    entity_type: Option<&EntityType>,
    query: Option<&str>,
) -> Vec<&'a Entity> {
    entities
        .iter()
        .filter(|e| {
            if let Some(t) = entity_type {
                if &e.entity_type != t {
                    return false;
                }
            }
            if let Some(q) = query {
                let q = q.to_lowercase();
                return e.id.contains(&q)
                    || e.name.to_lowercase().contains(&q)
                    || e.attributes.values().any(|v| v.to_lowercase().contains(&q));
            }
            true
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn make_entity(id: &str, name: &str, et: EntityType) -> Entity {
        Entity {
            id: id.to_string(),
            name: name.to_string(),
            entity_type: et,
            attributes: HashMap::new(),
            pages: vec![],
            confidence: 0.8,
            first_seen: "2024-01-01".to_string(),
            last_updated: "2024-01-01".to_string(),
        }
    }

    fn make_rel(src: &str, tgt: &str, rel: RelationshipType) -> TypedRelationship {
        TypedRelationship {
            source: src.to_string(),
            target: tgt.to_string(),
            relationship: rel,
            confidence: 0.8,
            sources: vec![],
            created: "2024-01-01".to_string(),
        }
    }

    #[test]
    fn test_upsert_entity() {
        let tmp = TempDir::new().unwrap();
        std::fs::create_dir_all(tmp.path().join(".index")).unwrap();
        let e = make_entity("react", "React", EntityType::Library);
        let result = upsert_entity(tmp.path(), e.clone()).unwrap();
        assert_eq!(result.id, "react");

        // Re-insert with higher confidence — should merge
        let mut e2 = e.clone();
        e2.confidence = 0.95;
        e2.pages = vec!["page.md".to_string()];
        let result2 = upsert_entity(tmp.path(), e2).unwrap();
        assert!((result2.confidence - 0.95).abs() < 0.001);
        assert!(result2.pages.contains(&"page.md".to_string()));

        let loaded = load_entities(tmp.path()).unwrap();
        assert_eq!(loaded.len(), 1, "deduplication: still one entity");
    }

    #[test]
    fn test_upsert_relationship_strengthens() {
        let tmp = TempDir::new().unwrap();
        std::fs::create_dir_all(tmp.path().join(".index")).unwrap();
        let rel = make_rel("app", "react", RelationshipType::Uses);
        let r1 = upsert_relationship(tmp.path(), rel.clone()).unwrap();
        let mut rel2 = rel.clone();
        rel2.sources = vec!["page.md".to_string()];
        let r2 = upsert_relationship(tmp.path(), rel2).unwrap();
        assert!(r2.confidence > r1.confidence, "second evidence should strengthen");

        let loaded = load_relationships(tmp.path()).unwrap();
        assert_eq!(loaded.len(), 1, "same relationship not duplicated");
    }

    #[test]
    fn test_traverse_hops() {
        let entities = vec![
            make_entity("a", "A", EntityType::Project),
            make_entity("b", "B", EntityType::Library),
            make_entity("c", "C", EntityType::Library),
        ];
        let rels = vec![
            make_rel("a", "b", RelationshipType::Uses),
            make_rel("b", "c", RelationshipType::DependsOn),
        ];

        let result = traverse(&entities, &rels, "a", None, 2);
        let ids: Vec<&str> = result.iter().map(|(e, _)| e.id.as_str()).collect();
        assert!(ids.contains(&"b"));
        assert!(ids.contains(&"c"));

        let result1 = traverse(&entities, &rels, "a", None, 1);
        let ids1: Vec<&str> = result1.iter().map(|(e, _)| e.id.as_str()).collect();
        assert!(ids1.contains(&"b"));
        assert!(!ids1.contains(&"c"), "c is 2 hops away, should not appear with max_hops=1");
    }

    #[test]
    fn test_search_entities() {
        let entities = vec![
            make_entity("react", "React", EntityType::Library),
            make_entity("sarah", "Sarah Chen", EntityType::Person),
        ];

        let libs = search_entities(&entities, Some(&EntityType::Library), None);
        assert_eq!(libs.len(), 1);
        assert_eq!(libs[0].id, "react");

        let found = search_entities(&entities, None, Some("sarah"));
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, "sarah");
    }
}
