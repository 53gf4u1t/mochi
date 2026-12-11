mod common;

use anyhow::Result;
use common::BasisEmbedder;
use mochi::embedder::{DEFAULT_EMBED_DIM, Embedder, NomicVlEmbedder, bytes_to_i8, default_model_cache_dir, i8_to_bytes, l2_normalize, quantize_i8};
use mochi::rag::RagStore;
use std::collections::HashSet;
use std::fs;
use std::time::Instant;
use tempfile::tempdir;

#[test]
fn usearch_quantize_i8_preserves_cosine_ranking() {
    let (mut a, mut b, mut c) = (vec![0.0_f32; 256], vec![0.0_f32; 256], vec![0.0_f32; 256]);
    for i in 0..256 {
        a[i] = ((i as f32) * 0.13).sin();
        b[i] = ((i as f32) * 0.13).sin() + 0.05 * ((i as f32) * 0.3).cos();
        c[i] = -((i as f32) * 0.13).sin();
    }
    l2_normalize(&mut a); l2_normalize(&mut b); l2_normalize(&mut c);
    let (qa, qb, qc) = (quantize_i8(&a), quantize_i8(&b), quantize_i8(&c));
    assert_eq!(bytes_to_i8(&i8_to_bytes(&qa)), qa);
    let cos = |u: &[i8], v: &[i8]| -> f32 {
        let dot: f32 = u.iter().zip(v).map(|(&x, &y)| (x as f32) * (y as f32)).sum();
        let nu: f32 = u.iter().map(|&x| (x as f32).powi(2)).sum::<f32>().sqrt();
        let nv: f32 = v.iter().map(|&x| (x as f32).powi(2)).sum::<f32>().sqrt();
        dot / (nu * nv)
    };
    assert!(cos(&qa, &qb) > 0.99);
    assert!(cos(&qa, &qc) < -0.99);
}

#[test]
fn usearch_two_tier_lsm_insert_search_compact_mmap_reopen() -> Result<()> {
    let dir = tempdir()?;
    let db = dir.path().join("rag.db");
    let emb = BasisEmbedder;
    {
        let mut store = RagStore::open(&db, emb.dim())?;
        store.add_message(&emb, "habit-tracker", "c1", "Clean minimal Linear UI", "PASS", "Crisp layout", "qa")?;
        store.add_message(&emb, "habit-tracker", "c1", "SQLite streak persistence", "PASS", "Local storage", "qa")?;
        assert_eq!((store.stats()?.base_vectors, store.stats()?.delta_vectors), (0, 2));
        assert_eq!(store.search(&emb, "Linear minimal layout", 2)?[0].example.prompt, "Clean minimal Linear UI");
        assert_eq!(store.compact_index()?, 2);
        assert_eq!((store.stats()?.base_vectors, store.stats()?.delta_vectors), (2, 0));
    }
    let mut reopened = RagStore::open(&db, emb.dim())?;
    assert_eq!(reopened.stats()?.base_vectors, 2);
    reopened.add_message(&emb, "global", "c2", "Dark theme terminal palette", "PASS", "Easy on eyes", "qa")?;
    assert_eq!(reopened.search(&emb, "Minimal Linear layout", 1)?[0].example.prompt, "Clean minimal Linear UI");
    assert_eq!(reopened.search(&emb, "Dark theme palette", 1)?[0].example.prompt, "Dark theme terminal palette");
    Ok(())
}

#[test]
fn usearch_crash_recovery_rebuilds_uncompacted_delta() -> Result<()> {
    let dir = tempdir()?;
    let db = dir.path().join("rag.db");
    {
        let mut store = RagStore::open(&db, BasisEmbedder.dim())?;
        store.add_message(&BasisEmbedder, "proj-a", "c1", "Zero login CLI workflow", "PASS", "Instant", "qa")?;
    }
    let reopened = RagStore::open(&db, BasisEmbedder.dim())?;
    assert_eq!(reopened.stats()?.delta_vectors, 1);
    assert_eq!(reopened.search(&BasisEmbedder, "CLI terminal workflow", 1)?[0].example.project, "proj-a");
    Ok(())
}

#[test]
fn usearch_hybrid_fts5_rescues_exact_identifier() -> Result<()> {
    let dir = tempdir()?;
    let mut store = RagStore::open(dir.path().join("fts.db"), BasisEmbedder.dim())?;
    store.add_message(&BasisEmbedder, "global", "c1", "Generic note alpha", "PASS", "misc", "qa")?;
    store.add_message(&BasisEmbedder, "global", "c1", "Generic note beta", "PASS", "misc", "qa")?;
    store.add_message(&BasisEmbedder, "auth-app", "c2", "Enforce OAuth2 PKCE verifier", "PASS", "RFC 7636", "qa")?;
    store.compact_index()?;

    // BasisEmbedder maps "OAuth2 PKCE" and "Generic note ..." into identical orthogonal fallback vectors,
    // so only hybrid FTS5 BM25 + RRF can surface the exact identifier at rank #1!
    let hits = store.search(&BasisEmbedder, "OAuth2 PKCE?", 2)?;
    assert_eq!(hits[0].example.prompt, "Enforce OAuth2 PKCE verifier");
    assert!(hits[0].lexical_match);
    Ok(())
}

#[test]
fn usearch_filtered_search_needle_in_haystack_selectivity() -> Result<()> {
    let dir = tempdir()?;
    let mut store = RagStore::open(dir.path().join("filter.db"), BasisEmbedder.dim())?;
    let emb = BasisEmbedder;
    let generic = quantize_i8(&emb.embed_document("Minimal layout")?);
    let noise: Vec<(String, Vec<i8>)> = (0..2_000).map(|i| (format!("Noise {i}"), generic.clone())).collect();
    store.insert_precomputed_batch("noise-project", &noise)?;
    store.add_message(&emb, "needle-project", "c1", "Minimal layout crisp", "PASS", "Needle 1", "qa")?;
    store.add_message(&emb, "needle-project", "c1", "Linear dark theme", "PASS", "Needle 2", "qa")?;
    store.add_message(&emb, "needle-project", "c2", "SQLite persistence", "PASS", "Needle 3", "qa")?;
    store.compact_index()?;

    let scoped = store.search_scoped(&emb, "Minimal layout", 5, Some("needle-project"))?;
    assert_eq!(scoped.len(), 3);
    assert!(scoped.iter().all(|h| h.example.project == "needle-project"));
    Ok(())
}

#[test]
fn usearch_incremental_vacuum_reclaims_sqlite_space() -> Result<()> {
    let dir = tempdir()?;
    let db = dir.path().join("vacuum.db");
    let vec_i8 = vec![17_i8; 256];
    let batch: Vec<(String, Vec<i8>)> = (0..2_000).map(|i| (format!("row-{i}"), vec_i8.clone())).collect();
    let mut store = RagStore::open(&db, 256)?;
    store.insert_precomputed_batch("vacuum-proj", &batch)?;
    drop(store);
    let mut reopened = RagStore::open(&db, 256)?;
    let before = reopened.stats()?.db_bytes;
    reopened.compact_index()?;
    let after = reopened.stats()?.db_bytes;
    assert!(after * 2 < before, "expected VACUUM to cut db size by >50%: before={before} B vs after={after} B");
    Ok(())
}

#[test]
fn confidence_deduplicates_identical_precedents() -> Result<()> {
    let dir = tempdir()?;
    let mut s_dup = RagStore::open(dir.path().join("dup.db"), BasisEmbedder.dim())?;
    let mut s_one = RagStore::open(dir.path().join("one.db"), BasisEmbedder.dim())?;
    for _ in 0..4 {
        s_dup.add_message(&BasisEmbedder, "p", "c", "Linear minimal UI", "PASS", "Clean", "qa")?;
    }
    s_one.add_message(&BasisEmbedder, "p", "c", "Linear minimal UI", "PASS", "Clean", "qa")?;
    let (c_dup, _) = s_dup.confidence_score(&BasisEmbedder, "Linear minimal UI", 5)?;
    let (c_one, _) = s_one.confidence_score(&BasisEmbedder, "Linear minimal UI", 5)?;
    assert!((c_dup - c_one).abs() < 1e-4, "duplicates inflated score: dup={c_dup} vs one={c_one}");
    Ok(())
}

#[test]
#[ignore = "requires local Nomic multimodal ONNX model"]
fn test_real_nomic_usearch_i8_semantic() -> Result<()> {
    let dir = tempdir()?;
    let db = dir.path().join("nomic_usearch.db");
    let embedder = NomicVlEmbedder::try_new(default_model_cache_dir(), DEFAULT_EMBED_DIM)?;
    let (seed_prompt, seed_reason) = ("Clean minimal design akin to Linear, crisp and uncluttered layout", "User prefers Linear minimalism");
    let (near_q, subtle_q, far_q) = ("Minimalist crisp UI inspired by Linear without visual clutter", "Rounded button corner radius 6px", "Kubernetes helm chart ingress TLS certificate rotation");

    let exact_f32_cos: f32 = embedder.embed_document(&format!("{seed_prompt}\n{seed_reason}"))?.iter()
        .zip(&embedder.embed_query(near_q)?).map(|(a, b)| a * b).sum();
    let t_hit = Instant::now();
    let _ = embedder.embed_query(near_q)?;
    let cache_hit_us = t_hit.elapsed().as_micros();

    let near_before;
    {
        let mut store = RagStore::open(&db, embedder.dim())?;
        store.add_message(&embedder, "habit-tracker", "c1", seed_prompt, "PASS", seed_reason, "seed")?;
        near_before = store.confidence_score(&embedder, near_q, 1)?.0;
        store.compact_index()?;
    }
    let reopened = RagStore::open(&db, embedder.dim())?;
    let (near_score, near_hits) = reopened.confidence_score(&embedder, near_q, 1)?;
    let (subtle_diff, _) = reopened.confidence_score(&embedder, subtle_q, 1)?;
    let (far_score, _) = reopened.confidence_score(&embedder, far_q, 1)?;
    println!("Qwen3+USearch I8 mmap | exact_f32={exact_f32_cos:.4} i8_mmap={near_score:.4} | subtle={subtle_diff:.4} | far={far_score:.4} | embed_cache_hit={cache_hit_us}us | top1='{}'", near_hits[0].example.prompt);
    assert!((exact_f32_cos - near_score).abs() < 0.015);
    assert!((near_score - near_before).abs() < 1e-4);
    assert!(near_score > subtle_diff + 0.10);
    assert!(near_score > far_score + 0.25);
    Ok(())
}

#[test]
#[ignore = "scaling benchmark up to 250k vectors"]
fn bench_usearch_lsm_scaling() -> Result<()> {
    const DIM: usize = 256;
    const CLUSTERS: usize = 64;
    struct Lcg(u64);
    impl Lcg {
        fn next_unit(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((self.0 >> 40) as f32) / 8_388_608.0) - 1.0
        }
    }
    let mut rng = Lcg(42);
    let centroids: Vec<Vec<f32>> = (0..CLUSTERS).map(|_| { let mut c: Vec<f32> = (0..DIM).map(|_| rng.next_unit()).collect(); l2_normalize(&mut c); c }).collect();
    let mut make_clustered = |cluster_id: usize, noise: f32| -> Vec<i8> {
        let mut v: Vec<f32> = centroids[cluster_id % CLUSTERS].iter().map(|&b| b + noise * rng.next_unit()).collect();
        l2_normalize(&mut v); quantize_i8(&v)
    };
    println!("\n=== USearch Two-Tier LSM-HNSW (M=24, I8, mmap) + SQLite VACUUM Benchmark ===");
    for &n in &[1_000usize, 10_000, 100_000, 250_000] {
        let dir = tempdir()?;
        let db = dir.path().join(format!("bench_{n}.db"));
        let all_vecs: Vec<(String, Vec<i8>)> = (0..n).map(|i| (format!("msg-{i}"), make_clustered(i, 0.22))).collect();
        let t_ins = Instant::now();
        let mut store = RagStore::open(&db, DIM)?;
        for (c_idx, chunk) in all_vecs.chunks(50_000).enumerate() {
            let proj = if c_idx == 0 { "proj-0" } else { "proj-rest" };
            store.insert_precomputed_batch(proj, chunk)?;
        }
        let ins_ms = t_ins.elapsed().as_secs_f64() * 1000.0;
        let pre_vac_mb = fs::metadata(&db)?.len() as f64 / 1_048_576.0;
        let t_cmp = Instant::now();
        store.compact_index()?;
        let cmp_ms = t_cmp.elapsed().as_secs_f64() * 1000.0;
        let st = store.stats()?;
        drop(store);

        let t_open = Instant::now();
        let reopened = RagStore::open(&db, DIM)?;
        let mmap_open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
        let queries: Vec<Vec<i8>> = (0..200).map(|q| make_clustered(q, 0.24)).collect();
        let mut lats = Vec::with_capacity(queries.len());
        for qv in &queries {
            let ts = Instant::now();
            assert_eq!(reopened.search_raw_i8(qv, 5, None)?.len(), 5);
            lats.push(ts.elapsed().as_secs_f64() * 1000.0);
        }
        lats.sort_by(|a, b| a.total_cmp(b));
        let (p50, p95) = (lats[lats.len() / 2], lats[(lats.len() * 95) / 100]);

        let filter_ids: Vec<u64> = (1..=(n.min(250) as u64)).collect();
        let tf = Instant::now();
        assert_eq!(reopened.search_raw_i8(&queries[0], 5, Some(&filter_ids))?.len(), 5);
        let filt_ms = tf.elapsed().as_secs_f64() * 1000.0;

        let mut hits_total = 0usize;
        for qv in queries.iter().take(20) {
            let qn: f32 = qv.iter().map(|&x| (x as f32).powi(2)).sum::<f32>().sqrt();
            let mut exact: Vec<(u64, f32)> = all_vecs.iter().enumerate().map(|(i, (_, v))| {
                let dot: f32 = qv.iter().zip(v).map(|(&a, &b)| (a as f32) * (b as f32)).sum();
                let vn: f32 = v.iter().map(|&x| (x as f32).powi(2)).sum::<f32>().sqrt();
                ((i + 1) as u64, 1.0 - (dot / (qn * vn)))
            }).collect();
            exact.select_nth_unstable_by(4, |a, b| a.1.total_cmp(&b.1));
            let truth: HashSet<u64> = exact[..5].iter().map(|(id, _)| *id).collect();
            let ann: HashSet<u64> = reopened.search_raw_i8(qv, 5, None)?.into_iter().map(|(id, _)| id).collect();
            hits_total += truth.intersection(&ann).count();
        }
        let recall5 = (hits_total as f64) / 100.0;
        println!(
            "N={n:>6} | ins={ins_ms:>7.1}ms | cmp={cmp_ms:>6.1}ms | idx={:>6.2}MB | db={pre_vac_mb:>5.2}->{:>5.2}MB | open={mmap_open_ms:>5.2}ms | p50={p50:>5.3}ms p95={p95:>5.3}ms filt={filt_ms:>5.3}ms | R@5={recall5:.3}",
            st.base_index_bytes as f64 / 1_048_576.0, st.db_bytes as f64 / 1_048_576.0,
        );
        assert!(recall5 >= 0.90, "Recall@5 dropped unexpectedly: {recall5}");
        assert!(filt_ms < 5.0, "Sparse filtered search exceeded 5ms: {filt_ms}ms");
    }
    Ok(())
}
