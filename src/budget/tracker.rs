use crate::budget::Database;
use crate::config::BudgetConfig;
use anyhow::Result;
use axum::http::HeaderMap;
use chrono::Utc;
use rusqlite::params;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;

#[derive(Debug, Clone)]
pub struct LedgerEntry {
    pub timestamp: i64,
    pub day: String,
    pub month: String,
    pub tenant: String,
    pub provider: String,
    pub model: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cost_usd: f64,
    pub cache_status: String,
    pub latency_ms: u64,
    pub ttft_ms: Option<u64>,
    pub fallback_used: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct StatsSnapshot {
    pub total_requests: u64,
    pub cache_hits: u64,
    pub exact_hits: u64,
    pub semantic_hits: u64,
    pub fallback_requests: u64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub daily_cost_usd: f64,
    pub monthly_cost_usd: f64,
    pub total_cost_usd: f64,
}

#[derive(Debug, Clone)]
pub struct BudgetStatus {
    pub tenant: String,
    pub daily_spent_usd: f64,
    pub daily_limit_usd: f64,
    pub monthly_spent_usd: f64,
    pub monthly_limit_usd: f64,
}

#[derive(Debug, Clone, thiserror::Error)]
#[error("Budget exceeded for tenant '{tenant}' ({window} window): spent ${spent_usd:.6} >= limit ${limit_usd:.6}")]
pub struct BudgetExceededError {
    pub tenant: String,
    pub window: &'static str,
    pub spent_usd: f64,
    pub limit_usd: f64,
}

pub struct BudgetTracker {
    config: BudgetConfig,
    db: Database,
    /// Cached spend keyed by `(tenant, period_key)` where `period_key` is `d:YYYY-MM-DD` or `m:YYYY-MM`.
    spend_cache: Arc<RwLock<HashMap<(String, String), f64>>>,
}

pub type BudgetGuard = BudgetTracker;

impl BudgetTracker {
    pub fn new(config: BudgetConfig, db: Database) -> Self {
        Self {
            config,
            db,
            spend_cache: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub fn current_day_month() -> (String, String) {
        let now = Utc::now();
        (
            now.format("%Y-%m-%d").to_string(),
            now.format("%Y-%m").to_string(),
        )
    }

    /// Priority: `X-Guard-Project` -> `X-API-Key` -> `Authorization: Bearer <token>` -> `"default"`.
    /// Unconfigured Bearer/API-Key tokens are hashed so raw secrets are never logged or persisted in SQLite.
    pub fn extract_tenant(&self, headers: &HeaderMap) -> String {
        if let Some(proj) = headers
            .get("x-guard-project")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return proj.to_string();
        }

        if let Some(api_key) = headers
            .get("x-api-key")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if self.config.keys.contains_key(api_key) {
                return api_key.to_string();
            }
            return format!("key:{}", short_hash(api_key));
        }

        if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
            if let Some(token) = auth
                .strip_prefix("Bearer ")
                .or_else(|| auth.strip_prefix("bearer "))
            {
                let token = token.trim();
                if !token.is_empty() {
                    if self.config.keys.contains_key(token) {
                        return token.to_string();
                    }
                    return format!("bearer:{}", short_hash(token));
                }
            }
        }

        "default".to_string()
    }

    pub fn limits_for_tenant(&self, tenant: &str) -> (f64, f64) {
        if let Some(override_limits) = self.config.keys.get(tenant) {
            (
                override_limits
                    .daily_limit_usd
                    .unwrap_or(self.config.default_daily_limit_usd),
                override_limits
                    .monthly_limit_usd
                    .unwrap_or(self.config.default_monthly_limit_usd),
            )
        } else {
            (
                self.config.default_daily_limit_usd,
                self.config.default_monthly_limit_usd,
            )
        }
    }

    async fn ensure_loaded(&self, tenant: &str, day: &str, month: &str) -> Result<(f64, f64)> {
        let day_key = (tenant.to_string(), format!("d:{day}"));
        let month_key = (tenant.to_string(), format!("m:{month}"));

        {
            let guard = self.spend_cache.read().await;
            if let (Some(&d), Some(&m)) = (guard.get(&day_key), guard.get(&month_key)) {
                return Ok((d, m));
            }
        }

        let db = self.db.clone();
        let tenant_owned = tenant.to_string();
        let day_owned = day.to_string();
        let month_owned = month.to_string();
        let (db_daily, db_monthly) = tokio::task::spawn_blocking(move || {
            get_tenant_spend_db(&db, &tenant_owned, &day_owned, &month_owned)
        })
        .await??;

        let mut guard = self.spend_cache.write().await;
        let d = *guard.entry(day_key).or_insert(db_daily);
        let m = *guard.entry(month_key).or_insert(db_monthly);
        Ok((d, m))
    }

    pub async fn check_budget(&self, tenant: &str) -> Result<BudgetStatus> {
        let (daily_limit, monthly_limit) = self.limits_for_tenant(tenant);
        if !self.config.enabled {
            return Ok(BudgetStatus {
                tenant: tenant.to_string(),
                daily_spent_usd: 0.0,
                daily_limit_usd: daily_limit,
                monthly_spent_usd: 0.0,
                monthly_limit_usd: monthly_limit,
            });
        }

        let (day, month) = Self::current_day_month();
        let (daily_spent, monthly_spent) = self.ensure_loaded(tenant, &day, &month).await?;

        if daily_limit >= 0.0 && daily_spent >= daily_limit {
            return Err(BudgetExceededError {
                tenant: tenant.to_string(),
                window: "daily",
                spent_usd: daily_spent,
                limit_usd: daily_limit,
            }
            .into());
        }
        if monthly_limit >= 0.0 && monthly_spent >= monthly_limit {
            return Err(BudgetExceededError {
                tenant: tenant.to_string(),
                window: "monthly",
                spent_usd: monthly_spent,
                limit_usd: monthly_limit,
            }
            .into());
        }

        Ok(BudgetStatus {
            tenant: tenant.to_string(),
            daily_spent_usd: daily_spent,
            daily_limit_usd: daily_limit,
            monthly_spent_usd: monthly_spent,
            monthly_limit_usd: monthly_limit,
        })
    }

    pub async fn record_ledger(&self, entry: LedgerEntry) -> Result<()> {
        if entry.cost_usd > 0.0 {
            let _ = self
                .ensure_loaded(&entry.tenant, &entry.day, &entry.month)
                .await;
            let day_key = (entry.tenant.clone(), format!("d:{}", entry.day));
            let month_key = (entry.tenant.clone(), format!("m:{}", entry.month));
            let mut guard = self.spend_cache.write().await;
            if guard.len() > 10_000 {
                let (cur_day, cur_month) = Self::current_day_month();
                let cur_day_key = format!("d:{cur_day}");
                let cur_month_key = format!("m:{cur_month}");
                guard.retain(|(_, period), _| *period == cur_day_key || *period == cur_month_key);
            }
            *guard.entry(day_key).or_insert(0.0) += entry.cost_usd;
            *guard.entry(month_key).or_insert(0.0) += entry.cost_usd;
        }

        let db = self.db.clone();
        tokio::task::spawn_blocking(move || record_ledger_entry_db(&db, &entry)).await??;
        Ok(())
    }

    pub fn get_global_stats(&self, day: &str, month: &str) -> Result<StatsSnapshot> {
        get_global_stats_db(&self.db, day, month)
    }
}

pub fn record_ledger_entry_db(db: &Database, entry: &LedgerEntry) -> Result<()> {
    let conn = db.lock()?;
    conn.execute(
        "INSERT INTO cost_ledger (
            timestamp, day, month, tenant, provider, model,
            prompt_tokens, completion_tokens, cost_usd, cache_status,
            latency_ms, ttft_ms, fallback_used
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
        params![
            entry.timestamp,
            entry.day,
            entry.month,
            entry.tenant,
            entry.provider,
            entry.model,
            entry.prompt_tokens as i64,
            entry.completion_tokens as i64,
            entry.cost_usd,
            entry.cache_status,
            entry.latency_ms as i64,
            entry.ttft_ms.map(|v| v as i64),
            if entry.fallback_used { 1_i64 } else { 0_i64 },
        ],
    )?;
    Ok(())
}

pub fn get_tenant_spend_db(
    db: &Database,
    tenant: &str,
    day: &str,
    month: &str,
) -> Result<(f64, f64)> {
    let conn = db.lock()?;
    let daily: f64 = conn.query_row(
        "SELECT COALESCE(SUM(cost_usd), 0.0) FROM cost_ledger WHERE tenant = ?1 AND day = ?2",
        params![tenant, day],
        |row| row.get(0),
    )?;
    let monthly: f64 = conn.query_row(
        "SELECT COALESCE(SUM(cost_usd), 0.0) FROM cost_ledger WHERE tenant = ?1 AND month = ?2",
        params![tenant, month],
        |row| row.get(0),
    )?;
    Ok((daily, monthly))
}

pub fn get_global_stats_db(db: &Database, day: &str, month: &str) -> Result<StatsSnapshot> {
    let conn = db.lock()?;
    let mut snap = conn.query_row(
        "SELECT
            COUNT(*),
            COALESCE(SUM(CASE WHEN cache_status IN ('HIT_EXACT', 'HIT_SEMANTIC') THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN cache_status = 'HIT_EXACT' THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN cache_status = 'HIT_SEMANTIC' THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(fallback_used), 0),
            COALESCE(SUM(prompt_tokens), 0),
            COALESCE(SUM(completion_tokens), 0),
            COALESCE(SUM(cost_usd), 0.0)
         FROM cost_ledger",
        [],
        |row| {
            Ok(StatsSnapshot {
                total_requests: row.get::<_, i64>(0)? as u64,
                cache_hits: row.get::<_, i64>(1)? as u64,
                exact_hits: row.get::<_, i64>(2)? as u64,
                semantic_hits: row.get::<_, i64>(3)? as u64,
                fallback_requests: row.get::<_, i64>(4)? as u64,
                total_prompt_tokens: row.get::<_, i64>(5)? as u64,
                total_completion_tokens: row.get::<_, i64>(6)? as u64,
                total_cost_usd: row.get(7)?,
                ..Default::default()
            })
        },
    )?;

    snap.daily_cost_usd = conn.query_row(
        "SELECT COALESCE(SUM(cost_usd), 0.0) FROM cost_ledger WHERE day = ?1",
        params![day],
        |row| row.get(0),
    )?;
    snap.monthly_cost_usd = conn.query_row(
        "SELECT COALESCE(SUM(cost_usd), 0.0) FROM cost_ledger WHERE month = ?1",
        params![month],
        |row| row.get(0),
    )?;

    Ok(snap)
}

fn short_hash(secret: &str) -> String {
    let digest = Sha256::digest(secret.as_bytes());
    hex::encode(&digest[..6])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::KeyBudgetLimit;

    #[tokio::test]
    async fn enforces_daily_budget_and_hashes_unconfigured_tokens() {
        let mut keys = HashMap::new();
        keys.insert(
            "team-alpha".to_string(),
            KeyBudgetLimit {
                daily_limit_usd: Some(0.001),
                monthly_limit_usd: Some(1.0),
            },
        );
        let cfg = BudgetConfig {
            enabled: true,
            default_daily_limit_usd: 10.0,
            default_monthly_limit_usd: 100.0,
            keys,
        };
        let guard = BudgetTracker::new(cfg, Database::open_in_memory().unwrap());

        let mut headers = HeaderMap::new();
        headers.insert("authorization", "Bearer sk-raw-secret-123".parse().unwrap());
        let tenant = guard.extract_tenant(&headers);
        assert!(tenant.starts_with("bearer:"));
        assert!(!tenant.contains("sk-raw-secret-123"));

        assert!(guard.check_budget("team-alpha").await.is_ok());

        let (day, month) = BudgetTracker::current_day_month();
        guard
            .record_ledger(LedgerEntry {
                timestamp: Utc::now().timestamp(),
                day,
                month,
                tenant: "team-alpha".to_string(),
                provider: "openai".to_string(),
                model: "gpt-4o-mini".to_string(),
                prompt_tokens: 1000,
                completion_tokens: 1000,
                cost_usd: 0.0015,
                cache_status: "MISS".to_string(),
                latency_ms: 50,
                ttft_ms: Some(20),
                fallback_used: false,
            })
            .await
            .unwrap();

        let err = guard.check_budget("team-alpha").await.unwrap_err();
        let exceeded = err.downcast_ref::<BudgetExceededError>().unwrap();
        assert_eq!(exceeded.window, "daily");
    }
}
