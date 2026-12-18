use anyhow::Result;
use mochi::embedder::{Embedder, l2_normalize};

pub struct BasisEmbedder;

impl Embedder for BasisEmbedder {
    fn dim(&self) -> usize {
        8
    }

    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|t| {
                let s = t.to_lowercase();
                let mut v = vec![0.0_f32; 8];
                if s.contains("minimal") || s.contains("linear") || s.contains("layout") { v[0] += 1.0; }
                if s.contains("habit") || s.contains("streak") || s.contains("hydrate") { v[1] += 1.0; }
                if s.contains("auth") || s.contains("login") || s.contains("password") { v[2] += 1.0; }
                if s.contains("sqlite") || s.contains("persist") || s.contains("database") { v[3] += 1.0; }
                if s.contains("trading") || s.contains("orderbook") || s.contains("latency") { v[4] += 1.0; }
                if s.contains("cli") || s.contains("terminal") { v[5] += 1.0; }
                if s.contains("dark") || s.contains("theme") { v[6] += 1.0; }
                if v.iter().all(|&x| x == 0.0) { v[7] = 1.0; }
                l2_normalize(&mut v);
                v
            })
            .collect())
    }
}
