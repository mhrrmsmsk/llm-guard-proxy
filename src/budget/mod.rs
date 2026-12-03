pub mod pricing;
pub mod tracker;

use anyhow::{Context, Result};
use rusqlite::Connection;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

pub use pricing::{calculate_cost_usd_with_rates, PricingEngine, TokenCounter};
pub use tracker::{
    BudgetExceededError, BudgetGuard, BudgetStatus, BudgetTracker, LedgerEntry, StatsSnapshot,
};

#[derive(Clone)]
pub struct Database {
    conn: Arc<Mutex<Connection>>,
}

impl Database {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!(
                        "Failed to create parent directory for {}",
                        path_ref.display()
                    )
                })?;
            }
        }
        let conn = Connection::open(path_ref)
            .with_context(|| format!("Failed to open SQLite database at {}", path_ref.display()))?;
        Self::init_conn(conn)
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().context("Failed to open in-memory SQLite")?;
        Self::init_conn(conn)
    }

    pub fn lock(&self) -> Result<MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| anyhow::anyhow!("SQLite lock poisoned"))
    }

    fn init_conn(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA busy_timeout = 5000;

            CREATE TABLE IF NOT EXISTS cache_entries (
                exact_key TEXT PRIMARY KEY,
                scope_key TEXT NOT NULL,
                model TEXT NOT NULL,
                last_user_message TEXT,
                response_json TEXT NOT NULL,
                embedding BLOB,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0,
                last_accessed_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_cache_scope ON cache_entries(scope_key, expires_at);
            CREATE INDEX IF NOT EXISTS idx_cache_accessed ON cache_entries(last_accessed_at);

            CREATE TABLE IF NOT EXISTS cost_ledger (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp INTEGER NOT NULL,
                day TEXT NOT NULL,
                month TEXT NOT NULL,
                tenant TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                cost_usd REAL NOT NULL,
                cache_status TEXT NOT NULL,
                latency_ms INTEGER NOT NULL,
                ttft_ms INTEGER,
                fallback_used INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_ledger_tenant_day ON cost_ledger(tenant, day);
            CREATE INDEX IF NOT EXISTS idx_ledger_tenant_month ON cost_ledger(tenant, month);
            ",
        )
        .context("Failed to initialize SQLite schema")?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }
}
