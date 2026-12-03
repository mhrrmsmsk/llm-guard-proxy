use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use llm_guard_proxy::budget::{BudgetTracker, Database, PricingEngine, TokenCounter};
use llm_guard_proxy::cache::embedder::build_embedder;
use llm_guard_proxy::cache::CacheManager;
use llm_guard_proxy::config::GuardConfig;
use llm_guard_proxy::metrics::Metrics;
use llm_guard_proxy::proxy::handler::{build_router, AppState};
use llm_guard_proxy::proxy::router::ProviderRouter;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

#[derive(Parser, Debug)]
#[command(
    name = "llm-guard-proxy",
    version,
    about = "Single-binary semantic cache, cost guard, and fallback OpenAI-compatible AI gateway"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Path to guard.toml configuration file
    #[arg(short, long, default_value = "guard.toml", env = "LLM_GUARD_CONFIG")]
    config: PathBuf,

    /// Override server bind host
    #[arg(long, env = "LLM_GUARD_HOST")]
    host: Option<String>,

    /// Override server bind port
    #[arg(short, long, env = "LLM_GUARD_PORT")]
    port: Option<u16>,

    /// Validate configuration and exit without starting the HTTP server
    #[arg(long)]
    validate: bool,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Generate a starter guard.toml configuration file
    Init {
        /// Destination path for generated config
        #[arg(short, long, default_value = "guard.toml")]
        output: PathBuf,
        /// Overwrite file if it already exists
        #[arg(long)]
        force: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    if let Some(Commands::Init { output, force }) = cli.command {
        if output.exists() && !force {
            anyhow::bail!(
                "{} already exists (pass --force to overwrite)",
                output.display()
            );
        }
        std::fs::write(&output, GuardConfig::default_template())
            .with_context(|| format!("Failed to write {}", output.display()))?;
        println!(
            "Created starter config at {} — edit provider keys and run:\n  llm-guard-proxy --config {}",
            output.display(),
            output.display()
        );
        return Ok(());
    }

    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("llm_guard_proxy=info,tower_http=warn"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .compact()
        .init();

    let mut config = GuardConfig::from_file(&cli.config)?;
    if let Some(host) = cli.host {
        config.server.host = host;
    }
    if let Some(port) = cli.port {
        config.server.port = port;
    }
    config.validate()?;

    if cli.validate {
        println!(
            "Configuration valid: {} provider(s), bind {}:{}, storage '{}', embedder '{}'",
            config.providers.len(),
            config.server.host,
            config.server.port,
            config.server.storage_path,
            config.cache.embedder
        );
        return Ok(());
    }

    let db = Database::open(&config.server.storage_path)?;
    let embedder = match build_embedder(&config.cache) {
        Ok(e) => e,
        Err(err) => {
            warn!(
                error = %err,
                "Failed to initialize configured semantic embedder; falling back to exact-only cache"
            );
            None
        }
    };

    let cache = Arc::new(CacheManager::new(
        config.cache.clone(),
        db.clone(),
        embedder,
    )?);
    let metrics = Arc::new(Metrics::new()?);
    metrics.cache_entries.set(cache.entry_count().await as i64);

    let ttl_sweep_secs = (config.cache.ttl_seconds / 4).clamp(15, 300);
    let ttl_cleaner = cache.start_ttl_cleaner(
        Duration::from_secs(ttl_sweep_secs),
        Some(Arc::clone(&metrics)),
    );

    let budget = Arc::new(BudgetTracker::new(config.budget.clone(), db));
    let router = Arc::new(ProviderRouter::new(
        config.providers.clone(),
        config.routing.clone(),
        Arc::clone(&metrics),
    )?);

    let state = Arc::new(AppState {
        config: config.clone(),
        cache: Arc::clone(&cache),
        budget,
        router,
        tokenizer: TokenCounter::new(),
        pricing: PricingEngine::new(config.pricing.clone()),
        metrics,
    });

    let addr = format!("{}:{}", config.server.host, config.server.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("Failed to bind to {addr}"))?;

    let provider_names: Vec<String> = config
        .providers
        .iter()
        .map(|p| format!("{} (p={})", p.name, p.priority))
        .collect();

    info!(
        version = env!("CARGO_PKG_VERSION"),
        listen = %format!("http://{addr}"),
        storage = %config.server.storage_path,
        embedder = cache.embedder_name(),
        cached_entries = cache.entry_count().await,
        daily_budget_usd = config.budget.default_daily_limit_usd,
        monthly_budget_usd = config.budget.default_monthly_limit_usd,
        providers = %provider_names.join(" -> "),
        "llm-guard-proxy started"
    );

    let app = build_router(state);
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server error")?;

    ttl_cleaner.abort();
    info!("llm-guard-proxy stopped cleanly");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}
