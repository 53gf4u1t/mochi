use anyhow::Result;
use mochi::embedder::{Embedder, l2_normalize};
use std::fs;
use std::path::Path;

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

#[allow(dead_code)]
pub fn write_habit_adapter(path: &Path) -> Result<()> {
    fs::write(
        path,
        r#"#!/usr/bin/env python3
import json, sys
items = []
for line in sys.stdin:
    req = json.loads(line)
    sys.stderr.write("STDERR_NOISE_" * 10 + "\n")
    sys.stderr.flush()
    op = req.get("op")
    if op == "finalize":
        items.clear()
        print(json.dumps({"id": req["id"], "ok": True, "output": {"reset": True}, "metadata": {}}), flush=True)
        break
    if op == "cleanup":
        items.clear()
        print(json.dumps({"id": req["id"], "ok": True, "output": {"items": []}, "metadata": {}}), flush=True)
        continue
    if req.get("action") == "add":
        items.append(req["payload"]["name"])
    print(json.dumps({"id": req["id"], "ok": True, "output": {"items": list(items), "count": len(items)}, "metadata": {"rv": 1}}), flush=True)
"#,
    )?;
    Ok(())
}
