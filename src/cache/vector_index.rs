use crate::budget::Database;
use crate::cache::embedder::cosine_similarity;
use crate::metrics::Metrics;
use chrono::Utc;
use rusqlite::params;
use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;
use tokio::task::JoinHandle;
use tracing::debug;

#[derive(Debug, Clone)]
pub struct CachedRecord {
    pub exact_key: String,
    pub scope_key: String,
    pub response_json: String,
    pub embedding: Option<Vec<f32>>,
    pub expires_at: i64,
    pub last_accessed_at: i64,
}

#[derive(Debug)]
pub struct ExactEntry {
    pub exact_key: String,
    pub scope_key: String,
    pub response_json: String,
    pub expires_at: i64,
    pub last_accessed_at: AtomicI64,
}

impl ExactEntry {
    /// Atomically updates `last_accessed_at` under a shared read lock and returns the previous timestamp.
    pub fn touch_relaxed(&self, now_unix: i64) -> i64 {
        self.last_accessed_at.swap(now_unix, Ordering::Relaxed)
    }
}

#[derive(Debug, Clone)]
struct SemanticSlot {
    exact_key: String,
    expires_at: i64,
    embedding: Vec<f32>,
}

#[derive(Default)]
pub struct VectorIndex {
    exact: HashMap<String, ExactEntry>,
    by_scope: HashMap<String, Vec<SemanticSlot>>,
}

impl VectorIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.exact.len()
    }

    pub fn is_empty(&self) -> bool {
        self.exact.is_empty()
    }

    pub fn insert(&mut self, record: CachedRecord) {
        let exact_key = record.exact_key;
        let scope_key = record.scope_key;
        let expires_at = record.expires_at;

        if let Some(old) = self.exact.insert(
            exact_key.clone(),
            ExactEntry {
                exact_key: exact_key.clone(),
                scope_key: scope_key.clone(),
                response_json: record.response_json,
                expires_at,
                last_accessed_at: AtomicI64::new(record.last_accessed_at),
            },
        ) {
            if let Some(slots) = self.by_scope.get_mut(&old.scope_key) {
                slots.retain(|s| s.exact_key != exact_key);
                if slots.is_empty() {
                    self.by_scope.remove(&old.scope_key);
                }
            }
        }

        if let Some(embedding) = record.embedding {
            self.by_scope
                .entry(scope_key)
                .or_default()
                .push(SemanticSlot {
                    exact_key,
                    expires_at,
                    embedding,
                });
        }
    }

    pub fn remove(&mut self, exact_key: &str) {
        if let Some(old) = self.exact.remove(exact_key) {
            if let Some(slots) = self.by_scope.get_mut(&old.scope_key) {
                slots.retain(|s| s.exact_key != exact_key);
                if slots.is_empty() {
                    self.by_scope.remove(&old.scope_key);
                }
            }
        }
    }

    pub fn get_exact(&self, exact_key: &str, now_unix: i64) -> Option<&ExactEntry> {
        let rec = self.exact.get(exact_key)?;
        if rec.expires_at <= now_unix {
            None
        } else {
            Some(rec)
        }
    }

    pub fn has_active_semantic_candidates(&self, scope_key: &str, now_unix: i64) -> bool {
        self.by_scope
            .get(scope_key)
            .is_some_and(|slots| slots.iter().any(|s| s.expires_at > now_unix))
    }

    pub fn search_semantic(
        &self,
        scope_key: &str,
        query_vec: &[f32],
        threshold: f32,
        now_unix: i64,
    ) -> Option<(f32, &ExactEntry)> {
        let slots = self.by_scope.get(scope_key)?;
        let mut best: Option<(f32, &str)> = None;

        for slot in slots {
            if slot.expires_at <= now_unix {
                continue;
            }
            let sim = cosine_similarity(query_vec, &slot.embedding);
            if sim >= threshold && best.is_none_or(|(b_sim, _)| sim > b_sim) {
                best = Some((sim, &slot.exact_key));
            }
        }

        let (sim, best_key) = best?;
        let entry = self.exact.get(best_key)?;
        Some((sim, entry))
    }

    pub fn touch(&self, exact_key: &str, now_unix: i64) -> Option<i64> {
        self.exact
            .get(exact_key)
            .map(|rec| rec.touch_relaxed(now_unix))
    }

    pub fn purge_expired(&mut self, now_unix: i64) -> usize {
        let expired: Vec<String> = self
            .exact
            .values()
            .filter(|r| r.expires_at <= now_unix)
            .map(|r| r.exact_key.clone())
            .collect();
        let count = expired.len();
        for k in expired {
            self.remove(&k);
        }
        count
    }

    pub fn evict_to_max(&mut self, max_entries: usize) -> usize {
        if self.exact.len() <= max_entries {
            return 0;
        }
        let mut items: Vec<(String, i64)> = self
            .exact
            .values()
            .map(|r| {
                (
                    r.exact_key.clone(),
                    r.last_accessed_at.load(Ordering::Relaxed),
                )
            })
            .collect();
        items.sort_by_key(|(_, ts)| *ts);
        let to_remove = self.exact.len() - max_entries;
        for (k, _) in items.into_iter().take(to_remove) {
            self.remove(&k);
        }
        to_remove
    }
}

pub fn encode_embedding(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn decode_embedding(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

/// Spawns a background task that periodically purges expired cache records from RAM and SQLite.
pub fn spawn_ttl_cleaner(
    index: Arc<RwLock<VectorIndex>>,
    db: Database,
    interval: Duration,
    metrics: Option<Arc<Metrics>>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        ticker.tick().await;

        loop {
            ticker.tick().await;
            let now = Utc::now().timestamp();
            let (purged_ram, remaining) = {
                let mut guard = index.write().await;
                let purged = guard.purge_expired(now);
                (purged, guard.len())
            };

            let db_clone = db.clone();
            let purged_db = tokio::task::spawn_blocking(move || -> usize {
                let Ok(conn) = db_clone.lock() else {
                    return 0;
                };
                conn.execute(
                    "DELETE FROM cache_entries WHERE expires_at <= ?1",
                    params![now],
                )
                .unwrap_or(0)
            })
            .await
            .unwrap_or(0);

            if let Some(ref m) = metrics {
                m.cache_entries.set(remaining as i64);
            }

            if purged_ram > 0 || purged_db > 0 {
                debug!(
                    purged_ram,
                    purged_db, remaining, "TTL cache cleaner swept expired entries"
                );
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::embedder::l2_normalize;

    fn unit_vec(vals: [f32; 3]) -> Vec<f32> {
        let mut v = vals.to_vec();
        l2_normalize(&mut v);
        v
    }

    #[test]
    fn scoped_cosine_search_and_isolation() {
        let mut idx = VectorIndex::new();
        idx.insert(CachedRecord {
            exact_key: "k1".to_string(),
            scope_key: "scope-a".to_string(),
            response_json: "resp-a".to_string(),
            embedding: Some(unit_vec([1.0, 0.0, 0.0])),
            expires_at: 2000,
            last_accessed_at: 100,
        });
        idx.insert(CachedRecord {
            exact_key: "k2".to_string(),
            scope_key: "scope-b".to_string(),
            response_json: "resp-b".to_string(),
            embedding: Some(unit_vec([1.0, 0.0, 0.0])),
            expires_at: 2000,
            last_accessed_at: 100,
        });

        let query = unit_vec([0.99, 0.1, 0.0]);
        let (sim, rec) = idx.search_semantic("scope-a", &query, 0.90, 1000).unwrap();
        assert!(sim > 0.99);
        assert_eq!(rec.response_json, "resp-a");

        assert!(idx.search_semantic("scope-c", &query, 0.90, 1000).is_none());
    }

    #[test]
    fn ttl_purge_and_lru_eviction() {
        let mut idx = VectorIndex::new();
        for i in 0..4 {
            idx.insert(CachedRecord {
                exact_key: format!("k{i}"),
                scope_key: "s".to_string(),
                response_json: format!("r{i}"),
                embedding: Some(unit_vec([1.0, i as f32 * 0.1, 0.0])),
                expires_at: if i == 0 { 500 } else { 2000 },
                last_accessed_at: i as i64 * 10,
            });
        }
        assert_eq!(idx.purge_expired(1000), 1);
        assert_eq!(idx.len(), 3);
        assert!(idx.get_exact("k0", 1000).is_none());

        assert_eq!(idx.evict_to_max(2), 1);
        assert_eq!(idx.len(), 2);
        assert!(idx.get_exact("k1", 1000).is_none());
        assert!(idx.get_exact("k2", 1000).is_some());
        assert!(idx.get_exact("k3", 1000).is_some());
    }
}
