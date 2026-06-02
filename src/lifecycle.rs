use std::time::{SystemTime, UNIX_EPOCH};

use crate::indexer::{FileMeta, MemoryTier};

/// Return today's date as YYYY-MM-DD (UTC).
pub fn today() -> String {
    days_to_iso(today_days())
}

/// Days elapsed since a YYYY-MM-DD string (0.0 on parse error).
pub fn days_since(date_str: &str) -> f64 {
    match iso_to_days(date_str) {
        Some(d) => (today_days() - d).max(0) as f64,
        None => 0.0,
    }
}

/// Ebbinghaus decay: effective = base × e^(-t / S), clamped to [5% of base, base].
///
/// S (stability) comes from `decay_rate` override or the tier's default.
/// `t` is days since the most recent of `updated` and `created`.
pub fn effective_confidence(meta: &FileMeta) -> f64 {
    let base = meta.confidence.unwrap_or(0.5);
    let stability = meta.decay_rate.unwrap_or_else(|| meta.tier.stability_days());

    let last_reinforced = meta.updated.as_deref().or(meta.created.as_deref());
    let t = last_reinforced.map(days_since).unwrap_or(0.0);

    if t <= 0.0 {
        return base;
    }

    let retention = (-t / stability).exp();
    (base * retention).max(base * 0.05).min(base)
}

/// True if the page has been explicitly superseded OR its effective confidence
/// has fallen below `threshold`.
pub fn is_stale(meta: &FileMeta, threshold: f64) -> bool {
    meta.superseded_by.is_some() || effective_confidence(meta) < threshold
}

// ── date utilities (no external dependencies) ──────────────────────────────

fn today_days() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
        / 86400
}

fn iso_to_days(s: &str) -> Option<i64> {
    let mut p = s.splitn(3, '-');
    let y: i64 = p.next()?.parse().ok()?;
    let m: u32 = p.next()?.parse().ok()?;
    let d: u32 = p.next()?.parse().ok()?;
    Some(gregorian_to_epoch_days(y, m, d))
}

fn gregorian_to_epoch_days(y: i64, m: u32, d: u32) -> i64 {
    let (m, d) = (m as i64, d as i64);
    let y = if m <= 2 { y - 1 } else { y };
    let m = if m <= 2 { m + 9 } else { m - 3 };
    let era = (if y >= 0 { y } else { y - 399 }) / 400;
    let yoe = y - era * 400;
    let doy = (153 * m + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

fn days_to_iso(z: i64) -> String {
    let z = z + 719468;
    let era = (if z >= 0 { z } else { z - 146096 }) / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{:04}-{:02}-{:02}", y, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_today_format() {
        let t = today();
        assert_eq!(t.len(), 10);
        assert_eq!(t.chars().nth(4), Some('-'));
        assert_eq!(t.chars().nth(7), Some('-'));
    }

    #[test]
    fn test_epoch_round_trip() {
        assert_eq!(days_to_iso(0), "1970-01-01");
        assert_eq!(iso_to_days("1970-01-01"), Some(0));
        assert_eq!(iso_to_days("2024-01-01"), Some(gregorian_to_epoch_days(2024, 1, 1)));
    }

    #[test]
    fn test_effective_confidence_fresh() {
        let meta = make_meta(0.9, Some(today()), MemoryTier::Semantic, None);
        let eff = effective_confidence(&meta);
        assert!((eff - 0.9).abs() < 0.001, "fresh page should not decay");
    }

    #[test]
    fn test_effective_confidence_decays() {
        let meta = make_meta(0.9, Some("2020-01-01".to_string()), MemoryTier::Working, None);
        let eff = effective_confidence(&meta);
        assert!(eff < 0.5, "very old working-tier page should have decayed significantly");
        assert!(eff > 0.0);
    }

    #[test]
    fn test_decay_rate_override() {
        // Fast decay rate: stability = 1 day
        let old_meta = make_meta(0.9, Some("2022-01-01".to_string()), MemoryTier::Procedural, Some(1.0));
        let eff = effective_confidence(&old_meta);
        assert!(eff < 0.1, "custom fast decay should apply regardless of tier");
    }

    fn make_meta(
        confidence: f64,
        updated: Option<String>,
        tier: MemoryTier,
        decay_rate: Option<f64>,
    ) -> FileMeta {
        FileMeta {
            id: 1,
            path: "test.md".to_string(),
            title: "Test".to_string(),
            description: "Test".to_string(),
            tags: vec![],
            confidence: Some(confidence),
            updated,
            links: vec![],
            similar: vec![],
            tier,
            created: None,
            superseded_by: None,
            supersedes: None,
            decay_rate,
        }
    }
}
