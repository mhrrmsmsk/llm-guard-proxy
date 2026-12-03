use crate::config::{ModelPricing, ProviderConfig};
use crate::proxy::ChatMessage;
use std::collections::HashMap;
use std::sync::OnceLock;
use tiktoken_rs::{cl100k_base, o200k_base, CoreBPE};

static O200K_BPE: OnceLock<CoreBPE> = OnceLock::new();
static CL100K_BPE: OnceLock<CoreBPE> = OnceLock::new();

#[derive(Debug, Default, Clone)]
pub struct TokenCounter;

impl TokenCounter {
    pub fn new() -> Self {
        Self
    }

    fn bpe_for_model(model: &str) -> &'static CoreBPE {
        let m = model.to_ascii_lowercase();
        if m.starts_with("gpt-4o")
            || m.starts_with("gpt-4.1")
            || m.starts_with("o1")
            || m.starts_with("o3")
            || m.starts_with("o4")
        {
            O200K_BPE.get_or_init(|| o200k_base().expect("o200k_base BPE initialization failed"))
        } else {
            CL100K_BPE.get_or_init(|| cl100k_base().expect("cl100k_base BPE initialization failed"))
        }
    }

    pub fn count_text(&self, model: &str, text: &str) -> u32 {
        if text.is_empty() {
            return 0;
        }
        Self::bpe_for_model(model)
            .encode_with_special_tokens(text)
            .len() as u32
    }

    pub fn count_messages(&self, model: &str, messages: &[ChatMessage]) -> u32 {
        let bpe = Self::bpe_for_model(model);
        let mut tokens: u32 = 3; // reply priming
        for msg in messages {
            tokens += 4; // message framing overhead
            tokens += bpe.encode_with_special_tokens(&msg.role).len() as u32;
            let content = msg.text_content();
            if !content.is_empty() {
                tokens += bpe.encode_with_special_tokens(&content).len() as u32;
            }
        }
        tokens
    }
}

#[derive(Debug, Clone)]
pub struct PricingEngine {
    overrides: HashMap<String, ModelPricing>,
}

impl PricingEngine {
    pub fn new(overrides: HashMap<String, ModelPricing>) -> Self {
        Self { overrides }
    }

    /// Resolves `(input_per_1m_usd, output_per_1m_usd)` with precedence:
    /// 1) `[pricing.<model>]` config override
    /// 2) provider `input_cost_per_1m_usd` / `output_cost_per_1m_usd`
    /// 3) built-in pricing table (or 0.0 for unknown/local models)
    pub fn resolve_rates(&self, model: &str, provider: Option<&ProviderConfig>) -> (f64, f64) {
        if let Some(override_pricing) = self.overrides.get(model) {
            return (
                override_pricing.input_per_1m_usd,
                override_pricing.output_per_1m_usd,
            );
        }

        if let Some(p) = provider {
            if let (Some(inp), Some(out)) = (p.input_cost_per_1m_usd, p.output_cost_per_1m_usd) {
                return (inp, out);
            }
        }

        let builtin = builtin_model_pricing(model);
        if let Some(p) = provider {
            let inp = p.input_cost_per_1m_usd.unwrap_or(builtin.0);
            let out = p.output_cost_per_1m_usd.unwrap_or(builtin.1);
            return (inp, out);
        }
        builtin
    }

    pub fn calculate_cost_usd(
        &self,
        model: &str,
        provider: Option<&ProviderConfig>,
        prompt_tokens: u32,
        completion_tokens: u32,
    ) -> f64 {
        let (input_per_1m, output_per_1m) = self.resolve_rates(model, provider);
        calculate_cost_usd_with_rates(
            prompt_tokens,
            completion_tokens,
            input_per_1m,
            output_per_1m,
        )
    }
}

pub fn calculate_cost_usd_with_rates(
    prompt_tokens: u32,
    completion_tokens: u32,
    input_per_1m: f64,
    output_per_1m: f64,
) -> f64 {
    let input_cost = (prompt_tokens as f64 / 1_000_000.0) * input_per_1m;
    let output_cost = (completion_tokens as f64 / 1_000_000.0) * output_per_1m;
    input_cost + output_cost
}

fn builtin_model_pricing(model: &str) -> (f64, f64) {
    let m = model.to_ascii_lowercase();
    if m.contains("gpt-4o-mini") {
        (0.15, 0.60)
    } else if m.contains("gpt-4o") {
        (2.50, 10.00)
    } else if m.contains("gpt-4.1-mini") {
        (0.40, 1.60)
    } else if m.contains("gpt-4.1-nano") {
        (0.10, 0.40)
    } else if m.contains("gpt-4.1") {
        (2.00, 8.00)
    } else if m.contains("o3-mini") || m.contains("o4-mini") {
        (1.10, 4.40)
    } else if m.contains("claude-3-5-sonnet") || m.contains("claude-3-7-sonnet") {
        (3.00, 15.00)
    } else if m.contains("claude-3-5-haiku") {
        (0.80, 4.00)
    } else if m.contains("deepseek-chat") {
        (0.27, 1.10)
    } else if m.contains("deepseek-reasoner") {
        (0.55, 2.19)
    } else if m.contains("gemini-2.5-flash") {
        (0.15, 0.60)
    } else if m.contains("gemini-2.5-pro") {
        (1.25, 10.00)
    } else if m.contains("gpt-oss-20b") {
        (0.17, 0.36)
    } else if m.contains("gpt-oss-120b") {
        (0.15, 0.75)
    } else {
        (0.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Map, Value};

    #[test]
    fn counts_tokens_and_calculates_cost() {
        let counter = TokenCounter::new();
        let msg = ChatMessage {
            role: "user".to_string(),
            content: Value::String("Hello world, how are you?".to_string()),
            extra: Map::new(),
        };
        let count = counter.count_messages("gpt-4o-mini", &[msg]);
        assert!((8..=20).contains(&count));

        let pricing = PricingEngine::new(HashMap::new());
        let cost = pricing.calculate_cost_usd("gpt-4o-mini", None, 1_000_000, 1_000_000);
        assert!((cost - 0.75).abs() < 1e-9);
    }

    #[test]
    fn override_and_provider_pricing_precedence() {
        let mut overrides = HashMap::new();
        overrides.insert(
            "gpt-4o-mini".to_string(),
            ModelPricing {
                input_per_1m_usd: 1.0,
                output_per_1m_usd: 2.0,
            },
        );
        let engine = PricingEngine::new(overrides);
        let provider = ProviderConfig {
            name: "p".to_string(),
            base_url: "http://localhost".to_string(),
            api_key: None,
            api_key_env: None,
            priority: 1,
            models: vec!["*".to_string()],
            model_rewrite: None,
            input_cost_per_1m_usd: Some(5.0),
            output_cost_per_1m_usd: Some(6.0),
            extra_headers: HashMap::new(),
        };
        assert_eq!(
            engine.resolve_rates("gpt-4o-mini", Some(&provider)),
            (1.0, 2.0)
        );
        assert_eq!(engine.resolve_rates("llama3", Some(&provider)), (5.0, 6.0));
    }
}
