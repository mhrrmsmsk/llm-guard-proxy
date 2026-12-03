use crate::config::CacheConfig;
use anyhow::Result;
use sha2::{Digest, Sha256};
use std::sync::Arc;

pub trait Embedder: Send + Sync {
    fn embed(&self, text: &str) -> Result<Vec<f32>>;
    fn name(&self) -> &'static str;
}

pub fn l2_normalize(vec: &mut [f32]) {
    let norm_sq: f32 = vec.iter().map(|x| x * x).sum();
    if norm_sq > 0.0 {
        let inv_norm = 1.0 / norm_sq.sqrt();
        for x in vec.iter_mut() {
            *x *= inv_norm;
        }
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut acc = [0.0_f32; 8];
    let (chunks_a, rem_a) = a.as_chunks::<8>();
    let (chunks_b, rem_b) = b.as_chunks::<8>();
    for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
        for i in 0..8 {
            acc[i] += ca[i] * cb[i];
        }
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        sum += x * y;
    }
    sum
}

/// Deterministic 384-dimension feature-hashing embedder over normalized word tokens and char 3-grams.
/// Zero external model downloads; useful for tests and constrained environments.
#[derive(Debug, Default)]
pub struct HashEmbedder;

impl HashEmbedder {
    const DIM: usize = 384;

    pub fn new() -> Self {
        Self
    }

    fn hash_feature(feature: &[u8]) -> (usize, f32) {
        let digest = Sha256::digest(feature);
        let idx = u16::from_le_bytes([digest[0], digest[1]]) as usize % Self::DIM;
        let sign = if digest[2] & 1 == 0 { 1.0 } else { -1.0 };
        (idx, sign)
    }
}

impl Embedder for HashEmbedder {
    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let mut vec = vec![0.0_f32; Self::DIM];
        let normalized: String = text
            .to_lowercase()
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c.is_whitespace() {
                    c
                } else {
                    ' '
                }
            })
            .collect();

        for word in normalized.split_whitespace() {
            let (idx, sign) = Self::hash_feature(format!("w:{word}").as_bytes());
            vec[idx] += sign * 2.0;

            let chars: Vec<char> = word.chars().collect();
            if chars.len() >= 3 {
                for win in chars.windows(3) {
                    let gram: String = win.iter().collect();
                    let (g_idx, g_sign) = Self::hash_feature(format!("g:{gram}").as_bytes());
                    vec[g_idx] += g_sign;
                }
            }
        }

        l2_normalize(&mut vec);
        Ok(vec)
    }

    fn name(&self) -> &'static str {
        "hash"
    }
}

#[cfg(feature = "semantic-onnx")]
pub struct FastEmbedder {
    model: std::sync::Mutex<fastembed::TextEmbedding>,
}

#[cfg(feature = "semantic-onnx")]
impl FastEmbedder {
    pub fn try_new(cache_dir: &str) -> Result<Self> {
        use fastembed::{EmbeddingModel, InitOptions, TextEmbedding};
        let options = InitOptions::new(EmbeddingModel::AllMiniLML6V2Q)
            .with_cache_dir(std::path::PathBuf::from(cache_dir))
            .with_show_download_progress(false);
        let model = TextEmbedding::try_new(options)?;
        Ok(Self {
            model: std::sync::Mutex::new(model),
        })
    }
}

#[cfg(feature = "semantic-onnx")]
impl Embedder for FastEmbedder {
    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let guard = self
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("FastEmbedder mutex poisoned"))?;
        let mut embeddings = guard.embed(vec![text], None)?;
        let mut vec = embeddings
            .pop()
            .ok_or_else(|| anyhow::anyhow!("fastembed returned empty embeddings"))?;
        l2_normalize(&mut vec);
        Ok(vec)
    }

    fn name(&self) -> &'static str {
        "fastembed"
    }
}

pub fn build_embedder(config: &CacheConfig) -> Result<Option<Arc<dyn Embedder>>> {
    if !config.enabled || !config.semantic_enabled {
        return Ok(None);
    }

    match config.embedder.as_str() {
        "disabled" => Ok(None),
        "hash" => Ok(Some(Arc::new(HashEmbedder::new()))),
        "fastembed" => {
            #[cfg(feature = "semantic-onnx")]
            {
                let embedder = FastEmbedder::try_new(&config.cache_dir)?;
                Ok(Some(Arc::new(embedder)))
            }
            #[cfg(not(feature = "semantic-onnx"))]
            {
                anyhow::bail!(
                    "cache.embedder = 'fastembed' requires building with the 'semantic-onnx' feature"
                );
            }
        }
        other => anyhow::bail!("Unsupported cache.embedder '{}'", other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_embedder_similarity_ordering() {
        let emb = HashEmbedder::new();
        let v1 = emb.embed("What is the capital of France?").unwrap();
        let v2 = emb.embed("What is the capital of France?!").unwrap();
        let v3 = emb
            .embed("How do I compile a Linux kernel module in C?")
            .unwrap();

        let sim_close = cosine_similarity(&v1, &v2);
        let sim_far = cosine_similarity(&v1, &v3);
        assert!(sim_close > 0.99, "expected >0.99, got {sim_close}");
        assert!(sim_far < 0.4, "expected <0.4, got {sim_far}");
    }

    #[test]
    fn cosine_similarity_handles_various_lengths() {
        assert_eq!(cosine_similarity(&[], &[]), 0.0);
        for len in [3_usize, 8, 17, 384] {
            let a: Vec<f32> = (0..len).map(|i| (i as f32 + 1.0) * 0.1).collect();
            let b: Vec<f32> = (0..len).map(|i| ((len - i) as f32) * 0.1).collect();
            let expected: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            let actual = cosine_similarity(&a, &b);
            assert!(
                (actual - expected).abs() < 1e-4,
                "len={len}: {actual} vs {expected}"
            );
        }
    }
}
