use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GuardConfig {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub cache: CacheConfig,
    #[serde(default)]
    pub budget: BudgetConfig,
    #[serde(default)]
    pub routing: RoutingConfig,
    #[serde(default)]
    pub providers: Vec<ProviderConfig>,
    #[serde(default)]
    pub pricing: HashMap<String, ModelPricing>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub storage_path: String,
    /// Maximum HTTP request body size in bytes (default: 8 MiB)
    pub max_body_bytes: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            storage_path: "./guard.db".to_string(),
            max_body_bytes: 8 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct CacheConfig {
    pub enabled: bool,
    pub exact_enabled: bool,
    pub semantic_enabled: bool,
    pub cache_tool_calls: bool,
    pub similarity_threshold: f32,
    pub max_temperature: f64,
    pub cache_when_temperature_omitted: bool,
    pub ttl_seconds: u64,
    pub max_entries: usize,
    /// One of: "fastembed", "hash", "disabled"
    pub embedder: String,
    pub cache_dir: String,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            exact_enabled: true,
            semantic_enabled: true,
            cache_tool_calls: false,
            similarity_threshold: 0.92,
            max_temperature: 0.2,
            cache_when_temperature_omitted: true,
            ttl_seconds: 3600,
            max_entries: 50_000,
            embedder: "fastembed".to_string(),
            cache_dir: "./.fastembed_cache".to_string(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct BudgetConfig {
    pub enabled: bool,
    pub default_daily_limit_usd: f64,
    pub default_monthly_limit_usd: f64,
    #[serde(default)]
    pub keys: HashMap<String, KeyBudgetLimit>,
}

impl Default for BudgetConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            default_daily_limit_usd: 10.0,
            default_monthly_limit_usd: 100.0,
            keys: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct KeyBudgetLimit {
    pub daily_limit_usd: Option<f64>,
    pub monthly_limit_usd: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct RoutingConfig {
    pub ttft_timeout_ms: u64,
    pub request_timeout_ms: u64,
    pub circuit_breaker_failure_threshold: u32,
    pub circuit_breaker_cooldown_seconds: u64,
}

impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            ttft_timeout_ms: 3000,
            request_timeout_ms: 60_000,
            circuit_breaker_failure_threshold: 3,
            circuit_breaker_cooldown_seconds: 30,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ProviderConfig {
    pub name: String,
    pub base_url: String,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default = "default_priority")]
    pub priority: u32,
    #[serde(default = "default_models")]
    pub models: Vec<String>,
    #[serde(default)]
    pub model_rewrite: Option<String>,
    #[serde(default)]
    pub input_cost_per_1m_usd: Option<f64>,
    #[serde(default)]
    pub output_cost_per_1m_usd: Option<f64>,
    #[serde(default)]
    pub extra_headers: HashMap<String, String>,
}

fn default_priority() -> u32 {
    100
}

fn default_models() -> Vec<String> {
    vec!["*".to_string()]
}

impl ProviderConfig {
    /// Resolves the provider API key from `api_key_env` (preferred) or `${VAR}` interpolation in `api_key`.
    pub fn resolved_api_key(&self) -> Option<String> {
        if let Some(env_name) = &self.api_key_env {
            let env_name = env_name.trim();
            if !env_name.is_empty() {
                if let Ok(val) = std::env::var(env_name) {
                    if !val.is_empty() {
                        return Some(val);
                    }
                }
            }
        }
        self.api_key.as_deref().and_then(|raw| {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return None;
            }
            if trimmed.starts_with("${") && trimmed.ends_with('}') && trimmed.len() > 3 {
                let var_name = &trimmed[2..trimmed.len() - 1];
                std::env::var(var_name).ok().filter(|v| !v.is_empty())
            } else {
                Some(trimmed.to_string())
            }
        })
    }

    pub fn supports_model(&self, model: &str) -> bool {
        self.models.iter().any(|m| m == "*" || m == model)
    }

    pub fn chat_completions_url(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        format!("{base}/chat/completions")
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelPricing {
    pub input_per_1m_usd: f64,
    pub output_per_1m_usd: f64,
}

impl GuardConfig {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let raw = std::fs::read_to_string(path_ref)
            .with_context(|| format!("Failed to read config file: {}", path_ref.display()))?;
        Self::parse_toml(&raw)
    }

    pub fn parse_toml(raw: &str) -> Result<Self> {
        let mut cfg: GuardConfig =
            toml::from_str(raw).context("Failed to parse TOML configuration")?;
        cfg.providers.sort_by_key(|p| p.priority);
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.server.port == 0 {
            bail!("server.port must be > 0");
        }
        if self.server.max_body_bytes == 0 {
            bail!("server.max_body_bytes must be > 0");
        }
        if self.providers.is_empty() {
            bail!("At least one [[providers]] entry must be configured");
        }
        let mut seen_names = HashSet::new();
        for provider in &self.providers {
            let name = provider.name.trim();
            if name.is_empty() {
                bail!("Provider name cannot be empty");
            }
            if !seen_names.insert(name.to_string()) {
                bail!("Duplicate provider name '{}'", name);
            }
            let base = provider.base_url.trim();
            if base.is_empty() {
                bail!("Provider '{}' base_url cannot be empty", provider.name);
            }
            if !(base.starts_with("http://") || base.starts_with("https://")) {
                bail!(
                    "Provider '{}' base_url must start with http:// or https://, got '{}'",
                    provider.name,
                    base
                );
            }
        }
        if self.cache.enabled && self.cache.ttl_seconds == 0 {
            bail!("cache.ttl_seconds must be > 0 when cache is enabled");
        }
        if !self.cache.max_temperature.is_finite() || self.cache.max_temperature < 0.0 {
            bail!(
                "cache.max_temperature must be a finite number >= 0.0, got {}",
                self.cache.max_temperature
            );
        }
        if !(0.0 < self.cache.similarity_threshold && self.cache.similarity_threshold <= 1.0) {
            bail!(
                "cache.similarity_threshold must be in (0.0, 1.0], got {}",
                self.cache.similarity_threshold
            );
        }
        let embedder = self.cache.embedder.as_str();
        if !matches!(embedder, "fastembed" | "hash" | "disabled") {
            bail!(
                "cache.embedder must be one of 'fastembed', 'hash', 'disabled'; got '{}'",
                embedder
            );
        }
        validate_non_negative_finite(
            "budget.default_daily_limit_usd",
            self.budget.default_daily_limit_usd,
        )?;
        validate_non_negative_finite(
            "budget.default_monthly_limit_usd",
            self.budget.default_monthly_limit_usd,
        )?;
        for (key, limit) in &self.budget.keys {
            if let Some(d) = limit.daily_limit_usd {
                validate_non_negative_finite(&format!("budget.keys.{key}.daily_limit_usd"), d)?;
            }
            if let Some(m) = limit.monthly_limit_usd {
                validate_non_negative_finite(&format!("budget.keys.{key}.monthly_limit_usd"), m)?;
            }
        }
        if self.routing.ttft_timeout_ms == 0 {
            bail!("routing.ttft_timeout_ms must be > 0");
        }
        if self.routing.request_timeout_ms == 0 {
            bail!("routing.request_timeout_ms must be > 0");
        }
        if self.routing.circuit_breaker_failure_threshold == 0 {
            bail!("routing.circuit_breaker_failure_threshold must be > 0");
        }
        Ok(())
    }

    pub fn default_template() -> &'static str {
        DEFAULT_CONFIG_TEMPLATE
    }
}

fn validate_non_negative_finite(field: &str, val: f64) -> Result<()> {
    if !val.is_finite() || val < 0.0 {
        bail!("{field} must be a finite number >= 0.0, got {val}");
    }
    Ok(())
}

pub const DEFAULT_CONFIG_TEMPLATE: &str = r#"# llm-guard-proxy configuration
# Start proxy: llm-guard-proxy --config guard.toml

[server]
host = "127.0.0.1"
port = 8080
storage_path = "./guard.db"
max_body_bytes = 8388608

[cache]
enabled = true
exact_enabled = true
semantic_enabled = true
# Bypass cache automatically for requests/responses using tool_calls or tools (safe default for agents)
cache_tool_calls = false
similarity_threshold = 0.92
max_temperature = 0.2
cache_when_temperature_omitted = true
ttl_seconds = 3600
max_entries = 50000
# "fastembed" (ONNX AllMiniLML6V2Q), "hash" (zero-download lexical vectors), or "disabled"
embedder = "fastembed"
cache_dir = "./.fastembed_cache"

[budget]
enabled = true
default_daily_limit_usd = 10.0
default_monthly_limit_usd = 100.0

# Optional per-key or per-project overrides (matched via X-Guard-Project, X-API-Key, or Bearer token)
# [budget.keys."team-alpha"]
# daily_limit_usd = 25.0
# monthly_limit_usd = 300.0

[routing]
ttft_timeout_ms = 3000
request_timeout_ms = 60000
circuit_breaker_failure_threshold = 3
circuit_breaker_cooldown_seconds = 30

# Primary provider: local Ollama / vLLM (tried first due to priority = 1)
[[providers]]
name = "local-ollama"
base_url = "http://127.0.0.1:11434/v1"
priority = 1
models = ["*"]
# Optional: rewrite incoming model name (e.g. "gpt-4o-mini" -> "llama3.1:8b")
# model_rewrite = "llama3.1:8b"
input_cost_per_1m_usd = 0.0
output_cost_per_1m_usd = 0.0

# Fallback provider: OpenAI cloud (used automatically on 429, 5xx, or TTFT timeout)
[[providers]]
name = "openai-fallback"
base_url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"
priority = 2
models = ["*"]
# Optional model override if client requested a local model name
# model_rewrite = "gpt-4o-mini"

# Optional custom model pricing overrides (USD per 1M tokens)
# [pricing."gpt-4o-mini"]
# input_per_1m_usd = 0.15
# output_per_1m_usd = 0.60
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_template_parses_and_validates() {
        let cfg = GuardConfig::parse_toml(GuardConfig::default_template())
            .expect("default template should parse and validate");
        assert_eq!(cfg.server.port, 8080);
        assert_eq!(cfg.providers.len(), 2);
        assert_eq!(cfg.providers[0].name, "local-ollama");
        assert_eq!(cfg.providers[1].name, "openai-fallback");
        assert!((cfg.cache.similarity_threshold - 0.92).abs() < 1e-6);
    }

    #[test]
    fn rejects_empty_providers() {
        let err = GuardConfig::parse_toml("[server]\nport = 8080\n").unwrap_err();
        assert!(err.to_string().contains("At least one [[providers]]"));
    }

    #[test]
    fn rejects_invalid_similarity_threshold() {
        let raw = r#"
[cache]
similarity_threshold = 1.5

[[providers]]
name = "p1"
base_url = "http://localhost:8000/v1"
"#;
        let err = GuardConfig::parse_toml(raw).unwrap_err();
        assert!(err.to_string().contains("similarity_threshold"));
    }

    #[test]
    fn resolves_env_and_literal_api_keys() {
        std::env::set_var("LLM_GUARD_TEST_KEY_1", "secret-from-env");
        let p = ProviderConfig {
            name: "test".to_string(),
            base_url: "http://localhost/v1".to_string(),
            api_key: Some("${LLM_GUARD_TEST_KEY_1}".to_string()),
            api_key_env: None,
            priority: 1,
            models: vec!["*".to_string()],
            model_rewrite: None,
            input_cost_per_1m_usd: None,
            output_cost_per_1m_usd: None,
            extra_headers: HashMap::new(),
        };
        assert_eq!(p.resolved_api_key().as_deref(), Some("secret-from-env"));

        let p2 = ProviderConfig {
            api_key: Some("ignored".to_string()),
            api_key_env: Some("LLM_GUARD_TEST_KEY_1".to_string()),
            ..p
        };
        assert_eq!(p2.resolved_api_key().as_deref(), Some("secret-from-env"));
    }

    #[test]
    fn rejects_duplicate_provider_names_and_invalid_urls() {
        let dup_toml = r#"
[[providers]]
name = "vllm"
base_url = "http://localhost:8000/v1"

[[providers]]
name = "vllm"
base_url = "http://localhost:8001/v1"
"#;
        let err = GuardConfig::parse_toml(dup_toml).unwrap_err();
        assert!(err.to_string().contains("Duplicate provider name"));

        let bad_url = r#"
[[providers]]
name = "vllm"
base_url = "localhost:8000/v1"
"#;
        let err = GuardConfig::parse_toml(bad_url).unwrap_err();
        assert!(err.to_string().contains("http:// or https://"));
    }
}
