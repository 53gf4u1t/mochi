//! Unified multi-token fuzzy matching & relevance ranking shared across Mochi's
//! TUI pickers (Model Picker, Command Palette, Sessions Modal) and Extension FTS5 fallback.
//! Reuses `strsim` (already in `Cargo.lock`) for UTF-8-safe edit distance and Jaro-Winkler.

/// Scores `query` against weighted `(field_text, weight)` pairs requiring EVERY whitespace
/// token in `query` to match at least one field (ideal for interactive TUI pickers).
/// Returns `None` if any query token fails to match.
pub fn score_fields_all(query: &str, fields: &[(&str, f32)]) -> Option<f32> {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return Some(0.0);
    }
    let lowered: Vec<(String, f32)> = fields
        .iter()
        .filter(|(txt, w)| !txt.is_empty() && *w > 0.0)
        .map(|(txt, w)| (txt.to_lowercase(), *w))
        .collect();
    if lowered.is_empty() {
        return None;
    }

    let mut total = 0.0f32;
    let mut tok_count = 0usize;
    for tok in q.split_whitespace() {
        tok_count += 1;
        let mut best = 0.0f32;
        for (f, w) in &lowered {
            let s = token_field_score(tok, f) * *w;
            if s > best {
                best = s;
            }
        }
        if best <= 0.0 {
            return None;
        }
        total += best;
    }
    if tok_count == 0 {
        return Some(0.0);
    }
    // Phrase bonus: reward exact/prefix/substring match (including punctuation-folded prefix) in high-weight fields.
    let q_alnum: String = q.chars().filter(|c| c.is_alphanumeric()).collect();
    let mut best_phrase = 0.0f32;
    for (f, w) in &lowered {
        let bonus = if f == &q {
            0.60 * *w
        } else if f.starts_with(&q) {
            0.35 * *w
        } else if f.contains(&q) {
            0.20 * *w
        } else if q_alnum.chars().count() >= 2 {
            let f_alnum: String = f.chars().filter(|c| c.is_alphanumeric()).collect();
            if f_alnum == q_alnum {
                0.50 * *w
            } else if f_alnum.starts_with(&q_alnum) {
                0.30 * *w
            } else {
                0.0
            }
        } else {
            0.0
        };
        if bonus > best_phrase {
            best_phrase = bonus;
        }
    }
    total += best_phrase;
    Some(total)
}

/// Scores `query` against weighted `(field_text, weight)` pairs summing ALL matching tokens
/// (ideal for natural-language extension search fallback where some query terms may be absent).
pub fn score_fields_any(query: &str, fields: &[(&str, f32)]) -> f32 {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return 0.0;
    }
    let lowered: Vec<(String, f32)> = fields
        .iter()
        .filter(|(txt, w)| !txt.is_empty() && *w > 0.0)
        .map(|(txt, w)| (txt.to_lowercase(), *w))
        .collect();
    if lowered.is_empty() {
        return 0.0;
    }

    let mut total = 0.0f32;
    for tok in q
        .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
        .filter(|t| t.chars().count() >= 2)
    {
        let mut best = 0.0f32;
        for (f, w) in &lowered {
            let s = token_field_score(tok, f) * *w;
            if s > best {
                best = s;
            }
        }
        total += best;
    }
    total
}

fn token_field_score(tok: &str, field_lo: &str) -> f32 {
    if field_lo == tok {
        return 1.00;
    }
    if field_lo.starts_with(tok) {
        return 0.94;
    }
    if field_lo
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| !w.is_empty() && w.starts_with(tok))
    {
        return 0.90;
    }
    if field_lo.contains(tok) {
        return 0.82;
    }

    // Punctuation-folded match (e.g. "gpt4" -> "gpt-4o", "claude35" -> "claude-3.5").
    let tok_alnum: String = tok.chars().filter(|c| c.is_alphanumeric()).collect();
    if tok_alnum.chars().count() >= 2 {
        let field_alnum: String = field_lo.chars().filter(|c| c.is_alphanumeric()).collect();
        if field_alnum == tok_alnum {
            return 0.95;
        }
        if field_alnum.starts_with(&tok_alnum) {
            return 0.88;
        }
        if field_alnum.contains(&tok_alnum) {
            return 0.78;
        }
    }

    // Tight ordered subsequence match (e.g. "clde" -> "claude", "snt" -> "sonnet").
    if let Some(sub_score) = compact_subsequence_score(tok, field_lo) {
        return sub_score;
    }

    // Edit-distance / Jaro-Winkler typo tolerance per word (e.g. "postrgres" -> "postgres").
    let tok_len = tok.chars().count();
    if tok_len >= 3 {
        let max_edits = if tok_len <= 5 { 1 } else { 2 };
        let mut best_typo = 0.0f32;
        for word in field_lo
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
        {
            let w_len = word.chars().count();
            if w_len < 3 || tok_len.abs_diff(w_len) > max_edits + 1 {
                continue;
            }
            let osa = strsim::osa_distance(tok, word);
            if osa <= max_edits && osa * 2 < tok_len.max(w_len) {
                let s = (0.74 - 0.14 * osa as f32).max(0.45);
                if s > best_typo {
                    best_typo = s;
                }
            } else if tok_len >= 5 {
                let jw = strsim::jaro_winkler(tok, word) as f32;
                if jw >= 0.88 {
                    let s = 0.42 + (jw - 0.88) * 1.5;
                    if s > best_typo {
                        best_typo = s;
                    }
                }
            }
        }
        if best_typo > 0.0 {
            return best_typo;
        }
    }

    0.0
}

/// Ordered character subsequence match constrained to a compact span inside a single word or
/// across word starts so long descriptions don't produce noisy false positives.
fn compact_subsequence_score(tok: &str, field_lo: &str) -> Option<f32> {
    let q_chars: Vec<char> = tok.chars().filter(|c| c.is_alphanumeric()).collect();
    if q_chars.len() < 2 {
        return None;
    }
    // 1. Try matching tightly inside any individual word first (e.g. "clde" in "claude").
    let mut best = 0.0f32;
    for word in field_lo
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
    {
        if let Some(s) = word_subsequence_score(&q_chars, word)
            && s > best
        {
            best = s;
        }
    }
    if best > 0.0 {
        return Some(best);
    }
    // 2. Acronym / word-initial match across short titles (e.g. "wse" -> "Web Search Exa").
    let initials: Vec<char> = field_lo
        .split(|c: char| !c.is_alphanumeric())
        .filter_map(|w| w.chars().next())
        .collect();
    if initials.len() >= q_chars.len() && is_subsequence(&q_chars, &initials) {
        return Some(0.64);
    }
    None
}

fn word_subsequence_score(q_chars: &[char], word: &str) -> Option<f32> {
    let w_chars: Vec<char> = word.chars().collect();
    if w_chars.len() < q_chars.len() || w_chars.len() > q_chars.len() * 3 + 2 {
        return None;
    }
    let mut qi = 0usize;
    let mut first_pos = None;
    let mut last_pos = 0usize;
    let mut consecutive = 0usize;
    let mut prev_pos: Option<usize> = None;
    for (wi, &wc) in w_chars.iter().enumerate() {
        if wc == q_chars[qi] {
            if first_pos.is_none() {
                first_pos = Some(wi);
            }
            if prev_pos == Some(wi.saturating_sub(1)) {
                consecutive += 1;
            }
            prev_pos = Some(wi);
            last_pos = wi;
            qi += 1;
            if qi == q_chars.len() {
                break;
            }
        }
    }
    if qi != q_chars.len() {
        return None;
    }
    let start = first_pos.unwrap_or(0);
    let span = (last_pos - start + 1).max(1);
    let density = q_chars.len() as f32 / span as f32;
    let consec_bonus = (consecutive as f32 / q_chars.len() as f32) * 0.08;
    let start_bonus = if start == 0 { 0.06 } else { 0.0 };
    Some((0.56 + density * 0.12 + consec_bonus + start_bonus).min(0.74))
}

fn is_subsequence(needle: &[char], haystack: &[char]) -> bool {
    let mut ni = 0usize;
    for &hc in haystack {
        if hc == needle[ni] {
            ni += 1;
            if ni == needle.len() {
                return true;
            }
        }
    }
    false
}
