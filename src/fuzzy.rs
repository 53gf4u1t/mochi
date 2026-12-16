//! Multi-token fuzzy matching & relevance ranking backed by `strsim`.

fn lower_fields(fields: &[(&str, f32)]) -> Vec<(String, f32)> { fields.iter().filter(|(t, w)| !t.is_empty() && *w > 0.0).map(|(t, w)| (t.to_lowercase(), *w)).collect() }
fn best_token_score(tok: &str, lowered: &[(String, f32)]) -> f32 { lowered.iter().map(|(f, w)| token_field_score(tok, f) * *w).fold(0.0f32, f32::max) }
fn alnum_only(s: &str) -> String { s.chars().filter(|c| c.is_alphanumeric()).collect() }
fn words(s: &str) -> impl Iterator<Item = &str> { s.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()) }

pub fn score_fields_all(query: &str, fields: &[(&str, f32)]) -> Option<f32> {
    let q = query.trim().to_lowercase();
    if q.is_empty() { return Some(0.0); }
    let lowered = lower_fields(fields);
    if lowered.is_empty() { return None; }
    let (mut total, mut tok_count) = (0.0f32, 0usize);
    for tok in q.split_whitespace() {
        tok_count += 1;
        let best = best_token_score(tok, &lowered);
        if best <= 0.0 { return None; }
        total += best;
    }
    if tok_count == 0 { return Some(0.0); }
    let q_alnum = alnum_only(&q);
    let q_alnum_ok = q_alnum.chars().count() >= 2;
    let best_phrase = lowered.iter().map(|(f, w)| {
        let factor = if f == &q { 0.60 } else if f.starts_with(&q) { 0.35 } else if f.contains(&q) { 0.20 }
        else if q_alnum_ok { let fa = alnum_only(f); if fa == q_alnum { 0.50 } else if fa.starts_with(&q_alnum) { 0.30 } else { 0.0 } }
        else { 0.0 };
        factor * *w
    }).fold(0.0f32, f32::max);
    Some(total + best_phrase)
}

pub fn score_fields_any(query: &str, fields: &[(&str, f32)]) -> f32 {
    let q = query.trim().to_lowercase();
    if q.is_empty() { return 0.0; }
    let lowered = lower_fields(fields);
    if lowered.is_empty() { return 0.0; }
    q.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_').filter(|t| t.chars().count() >= 2).map(|tok| best_token_score(tok, &lowered)).sum()
}

fn token_field_score(tok: &str, field_lo: &str) -> f32 {
    if field_lo == tok { return 1.00; }
    if field_lo.starts_with(tok) { return 0.94; }
    if words(field_lo).any(|w| w.starts_with(tok)) { return 0.90; }
    if field_lo.contains(tok) { return 0.82; }
    let tok_alnum = alnum_only(tok);
    if tok_alnum.chars().count() >= 2 {
        let fa = alnum_only(field_lo);
        if fa == tok_alnum { return 0.95; }
        if fa.starts_with(&tok_alnum) { return 0.88; }
        if fa.contains(&tok_alnum) { return 0.78; }
    }
    if let Some(sub_score) = compact_subsequence_score(tok, field_lo) { return sub_score; }
    let tok_len = tok.chars().count();
    if tok_len >= 3 {
        let max_edits = if tok_len <= 5 { 1 } else { 2 };
        let best_typo = words(field_lo).filter_map(|word| {
            let w_len = word.chars().count();
            if w_len < 3 || tok_len.abs_diff(w_len) > max_edits + 1 { return None; }
            let osa = strsim::osa_distance(tok, word);
            if osa <= max_edits && osa * 2 < tok_len.max(w_len) { Some((0.74 - 0.14 * osa as f32).max(0.45)) }
            else if tok_len >= 5 { let jw = strsim::jaro_winkler(tok, word) as f32; (jw >= 0.88).then_some(0.42 + (jw - 0.88) * 1.5) }
            else { None }
        }).fold(0.0f32, f32::max);
        if best_typo > 0.0 { return best_typo; }
    }
    0.0
}

fn compact_subsequence_score(tok: &str, field_lo: &str) -> Option<f32> {
    let q_chars: Vec<char> = tok.chars().filter(|c| c.is_alphanumeric()).collect();
    if q_chars.len() < 2 { return None; }
    let best = words(field_lo).filter_map(|w| word_subsequence_score(&q_chars, w)).fold(0.0f32, f32::max);
    if best > 0.0 { return Some(best); }
    let initials: Vec<char> = words(field_lo).filter_map(|w| w.chars().next()).collect();
    (initials.len() >= q_chars.len() && is_subsequence(&q_chars, &initials)).then_some(0.64)
}

fn word_subsequence_score(q_chars: &[char], word: &str) -> Option<f32> {
    let w_chars: Vec<char> = word.chars().collect();
    if w_chars.len() < q_chars.len() || w_chars.len() > q_chars.len() * 3 + 2 { return None; }
    let (mut qi, mut first_pos, mut last_pos, mut consecutive, mut prev_pos) = (0, None, 0, 0usize, None);
    for (wi, &wc) in w_chars.iter().enumerate() {
        if wc == q_chars[qi] {
            first_pos.get_or_insert(wi);
            if prev_pos == Some(wi.saturating_sub(1)) { consecutive += 1; }
            (prev_pos, last_pos, qi) = (Some(wi), wi, qi + 1);
            if qi == q_chars.len() { break; }
        }
    }
    if qi != q_chars.len() { return None; }
    let start = first_pos.unwrap_or(0);
    let density = q_chars.len() as f32 / (last_pos - start + 1).max(1) as f32;
    Some((0.56 + density * 0.12 + (consecutive as f32 / q_chars.len() as f32) * 0.08 + if start == 0 { 0.06 } else { 0.0 }).min(0.74))
}

fn is_subsequence(needle: &[char], haystack: &[char]) -> bool {
    let mut ni = 0;
    for &hc in haystack { if hc == needle[ni] { ni += 1; if ni == needle.len() { return true; } } }
    false
}
