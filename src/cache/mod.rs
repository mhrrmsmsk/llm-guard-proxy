pub mod embedder;
pub mod vector_index;

use crate::budget::Database;
use crate::config::CacheConfig;
use crate::metrics::Metrics;
use anyhow::Result;
use chrono::Utc;
use embedder::Embedder;
use rusqlite::params;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;
use tokio::task::JoinHandle;
use tracing::warn;
use vector_index::{
    decode_embedding, encode_embedding, spawn_ttl_cleaner, CachedRecord, VectorIndex,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheHitType {
    Exact,
    Semantic,
}

impl CacheHitType {
    pub fn as_str(&self) -> &'static str {
        match self {
            CacheHitType::Exact => "exact",
            CacheHitType::Semantic => "semantic",
        }
    }

    pub fn ledger_status(&self) -> &'static str {
        match self {
            CacheHitType::Exact => "HIT_EXACT",
            CacheHitType::Semantic => "HIT_SEMANTIC",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CacheHit {
    pub exact_key: String,
    pub response_json: String,
    pub cache_type: CacheHitType,
    pub similarity: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct CacheStoreInput {
    pub exact_key: String,
    pub scope_key: String,
    pub model: String,
    pub last_user_message: Option<String>,
    pub response_json: String,
    pub temperature: Option<f64>,
    pub precomputed_embedding: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
struct StoredCacheEntry {
    exact_key: String,
    scope_key: String,
    model: String,
    last_user_message: Option<String>,
    response_json: String,
    embedding: Option<Vec<f32>>,
    created_at: i64,
    expires_at: i64,
    hit_count: u64,
    last_accessed_at: i64,
}

pub struct CacheManager {
    config: CacheConfig,
    db: Database,
    embedder: Option<Arc<dyn Embedder>>,
    index: Arc<RwLock<VectorIndex>>,
}

impl CacheManager {
    pub fn new(
        config: CacheConfig,
        db: Database,
        embedder: Option<Arc<dyn Embedder>>,
    ) -> Result<Self> {
        let now = Utc::now().timestamp();
        let _ = delete_expired_cache(&db, now);
        let active = load_active_cache_entries(&db, now)?;
        let mut index = VectorIndex::new();
        for entry in active {
            index.insert(CachedRecord {
                exact_key: entry.exact_key,
                scope_key: entry.scope_key,
                response_json: entry.response_json,
                embedding: entry.embedding,
                expires_at: entry.expires_at,
                last_accessed_at: entry.last_accessed_at,
            });
        }
        if config.max_entries > 0 {
            index.evict_to_max(config.max_entries);
        }

        Ok(Self {
            config,
            db,
            embedder,
            index: Arc::new(RwLock::new(index)),
        })
    }

    pub fn start_ttl_cleaner(
        &self,
        interval: Duration,
        metrics: Option<Arc<Metrics>>,
    ) -> JoinHandle<()> {
        spawn_ttl_cleaner(Arc::clone(&self.index), self.db.clone(), interval, metrics)
    }

    pub fn is_temperature_eligible(&self, temperature: Option<f64>) -> bool {
        match temperature {
            Some(t) => t <= self.config.max_temperature,
            None => self.config.cache_when_temperature_omitted,
        }
    }

    pub fn embedder_name(&self) -> &'static str {
        self.embedder.as_ref().map(|e| e.name()).unwrap_or("none")
    }

    pub async fn entry_count(&self) -> usize {
        self.index.read().await.len()
    }

    const SQLITE_TOUCH_THROTTLE_SECS: i64 = 30;

    pub async fn lookup_exact(&self, exact_key: &str) -> Option<CacheHit> {
        if !self.config.enabled || !self.config.exact_enabled {
            return None;
        }
        let now = Utc::now().timestamp();
        let (hit, prev_ts) = {
            let guard = self.index.read().await;
            let rec = guard.get_exact(exact_key, now)?;
            let prev = rec.touch_relaxed(now);
            (
                CacheHit {
                    exact_key: rec.exact_key.clone(),
                    response_json: rec.response_json.clone(),
                    cache_type: CacheHitType::Exact,
                    similarity: None,
                },
                prev,
            )
        };

        if now - prev_ts >= Self::SQLITE_TOUCH_THROTTLE_SECS {
            self.spawn_sqlite_touch(&hit.exact_key, now);
        }
        Some(hit)
    }

    /// Searches semantic cache within `scope_key`.
    /// On miss, returns any computed normalized embedding so `store()` can reuse it without re-running inference.
    pub async fn lookup_semantic(
        &self,
        scope_key: &str,
        user_text: &str,
        temperature: Option<f64>,
    ) -> (Option<CacheHit>, Option<Vec<f32>>) {
        if !self.config.enabled || !self.config.semantic_enabled {
            return (None, None);
        }
        if !self.is_temperature_eligible(temperature) {
            return (None, None);
        }
        let Some(embedder) = self.embedder.as_ref().cloned() else {
            return (None, None);
        };
        let now = Utc::now().timestamp();

        let has_candidates = {
            let guard = self.index.read().await;
            guard.has_active_semantic_candidates(scope_key, now)
        };
        if !has_candidates {
            return (None, None);
        }

        let query_text = user_text.to_string();
        let query_vec = match tokio::task::spawn_blocking(move || embedder.embed(&query_text)).await
        {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => {
                warn!("Semantic embedding failed during lookup: {e}");
                return (None, None);
            }
            Err(e) => {
                warn!("Semantic embedding task panicked: {e}");
                return (None, None);
            }
        };

        let threshold = self.config.similarity_threshold;
        let best_hit = {
            let guard = self.index.read().await;
            guard
                .search_semantic(scope_key, &query_vec, threshold, now)
                .map(|(sim, rec)| {
                    let prev = rec.touch_relaxed(now);
                    (
                        CacheHit {
                            exact_key: rec.exact_key.clone(),
                            response_json: rec.response_json.clone(),
                            cache_type: CacheHitType::Semantic,
                            similarity: Some(sim),
                        },
                        prev,
                    )
                })
        };

        if let Some((hit, prev_ts)) = best_hit {
            if now - prev_ts >= Self::SQLITE_TOUCH_THROTTLE_SECS {
                self.spawn_sqlite_touch(&hit.exact_key, now);
            }
            (Some(hit), None)
        } else {
            (None, Some(query_vec))
        }
    }

    pub async fn store(&self, input: CacheStoreInput) -> Result<()> {
        if !self.config.enabled {
            return Ok(());
        }

        let CacheStoreInput {
            exact_key,
            scope_key,
            model,
            last_user_message,
            response_json,
            temperature,
            precomputed_embedding,
        } = input;

        let embedding = if let Some(vec) = precomputed_embedding {
            Some(vec)
        } else if self.config.semantic_enabled && self.is_temperature_eligible(temperature) {
            if let (Some(embedder), Some(text)) =
                (self.embedder.as_ref().cloned(), last_user_message.clone())
            {
                match tokio::task::spawn_blocking(move || embedder.embed(&text)).await {
                    Ok(Ok(vec)) => Some(vec),
                    Ok(Err(e)) => {
                        warn!("Failed to compute embedding on cache store: {e}");
                        None
                    }
                    Err(e) => {
                        warn!("Embedding task join error on cache store: {e}");
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        let now = Utc::now().timestamp();
        let expires_at = now + self.config.ttl_seconds as i64;

        let record = CachedRecord {
            exact_key: exact_key.clone(),
            scope_key: scope_key.clone(),
            response_json: response_json.clone(),
            embedding: embedding.clone(),
            expires_at,
            last_accessed_at: now,
        };

        let evicted = {
            let mut guard = self.index.write().await;
            if self.config.max_entries > 0 && guard.len() >= self.config.max_entries {
                guard.purge_expired(now);
            }
            guard.insert(record);
            if self.config.max_entries > 0 {
                guard.evict_to_max(self.config.max_entries)
            } else {
                0
            }
        };

        let stored = StoredCacheEntry {
            exact_key,
            scope_key,
            model,
            last_user_message,
            response_json,
            embedding,
            created_at: now,
            expires_at,
            hit_count: 0,
            last_accessed_at: now,
        };
        let db = self.db.clone();
        let max_entries = self.config.max_entries;
        tokio::spawn(async move {
            let res = tokio::task::spawn_blocking(move || {
                upsert_cache_entry(&db, &stored)?;
                if evicted > 0 && max_entries > 0 {
                    let _ = evict_oldest_cache_entries(&db, max_entries);
                }
                Ok::<_, anyhow::Error>(())
            })
            .await;
            match res {
                Ok(Ok(())) => {}
                Ok(Err(err)) => warn!("Background cache SQLite write failed: {err}"),
                Err(err) => warn!("Background cache SQLite task panicked: {err}"),
            }
        });

        Ok(())
    }

    fn spawn_sqlite_touch(&self, exact_key: &str, now_unix: i64) {
        let db = self.db.clone();
        let key = exact_key.to_string();
        tokio::spawn(async move {
            let _ = tokio::task::spawn_blocking(move || touch_cache_hit(&db, &key, now_unix)).await;
        });
    }
}

fn load_active_cache_entries(db: &Database, now_unix: i64) -> Result<Vec<StoredCacheEntry>> {
    let conn = db.lock()?;
    let mut stmt = conn.prepare(
        "SELECT exact_key, scope_key, model, last_user_message, response_json, embedding,
                created_at, expires_at, hit_count, last_accessed_at
         FROM cache_entries
         WHERE expires_at > ?1",
    )?;

    let rows = stmt.query_map(params![now_unix], |row| {
        let emb_bytes: Option<Vec<u8>> = row.get(5)?;
        Ok(StoredCacheEntry {
            exact_key: row.get(0)?,
            scope_key: row.get(1)?,
            model: row.get(2)?,
            last_user_message: row.get(3)?,
            response_json: row.get(4)?,
            embedding: emb_bytes.map(|b| decode_embedding(&b)),
            created_at: row.get(6)?,
            expires_at: row.get(7)?,
            hit_count: row.get::<_, i64>(8)? as u64,
            last_accessed_at: row.get(9)?,
        })
    })?;

    let mut entries = Vec::new();
    for row in rows {
        entries.push(row?);
    }
    Ok(entries)
}

fn upsert_cache_entry(db: &Database, entry: &StoredCacheEntry) -> Result<()> {
    let conn = db.lock()?;
    let emb_blob = entry.embedding.as_deref().map(encode_embedding);
    conn.execute(
        "INSERT INTO cache_entries (
            exact_key, scope_key, model, last_user_message, response_json,
            embedding, created_at, expires_at, hit_count, last_accessed_at
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
         ON CONFLICT(exact_key) DO UPDATE SET
            scope_key = excluded.scope_key,
            model = excluded.model,
            last_user_message = excluded.last_user_message,
            response_json = excluded.response_json,
            embedding = excluded.embedding,
            created_at = excluded.created_at,
            expires_at = excluded.expires_at,
            last_accessed_at = excluded.last_accessed_at",
        params![
            entry.exact_key,
            entry.scope_key,
            entry.model,
            entry.last_user_message,
            entry.response_json,
            emb_blob,
            entry.created_at,
            entry.expires_at,
            entry.hit_count as i64,
            entry.last_accessed_at,
        ],
    )?;
    Ok(())
}

fn touch_cache_hit(db: &Database, exact_key: &str, now_unix: i64) -> Result<()> {
    let conn = db.lock()?;
    conn.execute(
        "UPDATE cache_entries SET hit_count = hit_count + 1, last_accessed_at = ?1 WHERE exact_key = ?2",
        params![now_unix, exact_key],
    )?;
    Ok(())
}

fn delete_expired_cache(db: &Database, now_unix: i64) -> Result<usize> {
    let conn = db.lock()?;
    let deleted = conn.execute(
        "DELETE FROM cache_entries WHERE expires_at <= ?1",
        params![now_unix],
    )?;
    Ok(deleted)
}

fn evict_oldest_cache_entries(db: &Database, keep_max: usize) -> Result<usize> {
    let conn = db.lock()?;
    let deleted = conn.execute(
        "DELETE FROM cache_entries
         WHERE exact_key NOT IN (
             SELECT exact_key FROM cache_entries
             ORDER BY last_accessed_at DESC
             LIMIT ?1
         )",
        params![keep_max as i64],
    )?;
    Ok(deleted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::embedder::HashEmbedder;

    #[tokio::test]
    async fn exact_and_semantic_cache_hit_and_temperature_gate() {
        let db = Database::open_in_memory().unwrap();
        let cfg = CacheConfig {
            embedder: "hash".to_string(),
            similarity_threshold: 0.90,
            max_temperature: 0.2,
            ..Default::default()
        };
        let cache = CacheManager::new(cfg, db, Some(Arc::new(HashEmbedder::new()))).unwrap();

        cache
            .store(CacheStoreInput {
                exact_key: "exact-1".to_string(),
                scope_key: "scope-1".to_string(),
                model: "gpt-4o-mini".to_string(),
                last_user_message: Some("What is the capital of France?".to_string()),
                response_json: r#"{"id":"1","choices":[]}"#.to_string(),
                temperature: Some(0.1),
                precomputed_embedding: None,
            })
            .await
            .unwrap();

        let exact = cache.lookup_exact("exact-1").await.unwrap();
        assert_eq!(exact.cache_type, CacheHitType::Exact);

        let (sem, precomputed) = cache
            .lookup_semantic("scope-1", "What is the capital of France?!", Some(0.1))
            .await;
        let sem = sem.unwrap();
        assert!(precomputed.is_none());
        assert_eq!(sem.cache_type, CacheHitType::Semantic);
        assert!(sem.similarity.unwrap() >= 0.90);

        let (miss_high_temp, _) = cache
            .lookup_semantic("scope-1", "What is the capital of France?!", Some(0.8))
            .await;
        assert!(miss_high_temp.is_none());

        // Miss with an active scope candidate returns precomputed embedding for reuse
        let (miss_far, reusable_vec) = cache
            .lookup_semantic("scope-1", "Compile a Linux kernel module in C", Some(0.1))
            .await;
        assert!(miss_far.is_none());
        assert!(reusable_vec.is_some());
    }
}
