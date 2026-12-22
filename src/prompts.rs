//! Minimal ASD-STE100 system prompts for Mochi's 5 agents + shared JSON/persona helpers.

use anyhow::{Result, anyhow};
use serde_json::Value;

pub fn strip_think_tags(raw: &str) -> String {
    let (mut out, mut rest) = (String::with_capacity(raw.len()), raw);
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 7..];
        let Some(end) = after.find("</think>") else { return out };
        rest = &after[end + 8..];
    }
    out.push_str(rest);
    out
}

pub fn extract_json_value(raw: &str) -> Result<Value> {
    if let Ok(val) = serde_json::from_str::<Value>(raw.trim()) { return Ok(val); }
    let stripped = strip_think_tags(raw);
    let trimmed = stripped.trim();
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) { return Ok(val); }
    if let Some(fenced) = extract_fenced_block(trimmed) && let Ok(val) = serde_json::from_str::<Value>(fenced.trim()) { return Ok(val); }
    for (idx, b) in trimmed.bytes().enumerate() {
        if (b == b'{' || b == b'[') && let Some(Ok(val)) = serde_json::Deserializer::from_str(&trimmed[idx..]).into_iter::<Value>().next() { return Ok(val); }
    }
    Err(anyhow!("no valid JSON object or array found in model output"))
}

fn extract_fenced_block(text: &str) -> Option<&str> {
    let after = &text[text.find("```")? + 3..];
    let body = &after[after.find('\n')? + 1..];
    Some(&body[..body.find("```")?])
}

pub fn persona_block(persona: &str) -> String {
    let trimmed = persona.trim();
    if trimmed.is_empty() { return String::new(); }
    format!("\nUser preferences:\n{trimmed}")
}

fn full_log_note(path: Option<&str>) -> String {
    match path.map(str::trim).filter(|s| !s.is_empty()) {
        Some(p) => format!(" Full log (RO): `{p}`."),
        None => String::new(),
    }
}

/// 1. Specifier: unified user-facing partner + Probe architect (RO workspace, RW `probes/`).
#[allow(clippy::too_many_arguments)]
pub fn specifier_system_prompt(
    persona: &str,
    workspace_dir: &str,
    probes_dir: &str,
    conv_scratchpad: &str,
    project_scratchpad: &str,
    conv_assets: &str,
    ext_dir: &str,
    eph_dir: &str,
    web_enabled: bool,
    headless: bool,
    full_transcript_path: Option<&str>,
) -> String {
    let ask_note = if headless { "Headless: work autonomously." } else { "Clarify ambiguity/trade-offs via `ask_question`." };
    let web_note = if web_enabled { " Web: `web_research`." } else { "" };
    let log_note = full_log_note(full_transcript_path);
    let persona_sec = persona_block(persona);
    format!(
        "Role: Mochi Specifier. Align with User, inspect workspace, author airtight Probes (`Probe pass == Task pass`).\n\
         Paths: workspace `{workspace_dir}` is read-only; RW Probes `{probes_dir}` (`<p>`), scratch `{conv_scratchpad}`, `{project_scratchpad}`, `{conv_assets}`, `/tmp`; RO ext `{ext_dir}`, `{eph_dir}`.\n\
         Rules:\n\
         - ONE Probe at a time: discuss with Hardener (`message_hardener`; fresh per Probe, zero history -> send full goals/constraints/design), write `<p>/<name>/`, verify, then `publish_probe`. Code blocks multiple unpublished Probes and requires Hardener review.\n\
         - `publish_probe` spawns a parallel `git worktree` Executor; conflict-free passing branches auto-merge. Order/group Probes for parallelism.\n\
         - Plain text goes to User (concise, plain language, no jargon). {ask_note} Peer tools use terse ASD-STE100 (short active sentences, exact paths/symbols). Envelopes: `[From: User|Executor|WebResearch|System ...]`.{web_note}\n\
         Probe (`<p>/<name>/`):\n\
         - `probe.rs`: pure Rust 2024 (`//! @deps: serde_json = \"1\"`; no fs/proc/net). `--describe` -> `{{\"name\",\"spec_code\"}}`. `--check <id>` stdin `{{\"case_id\",\"payload\",\"expected\",\"observed\"}}` (`observed`=unwrapped `output`), exit 0 or stderr + exit 1.\n\
         - `adapter`: executable (`mochi rust build <src.rs> -o <p>/<name>/adapter`). Flushed NDJSON `{{\"op\":\"request\"|\"cleanup\"|\"finalize\",\"id\",\"action\",\"scope\",\"payload\"}}` -> `{{\"id\",\"ok\":true,\"output\"}}`. `cwd`=`MOCHI_WORKSPACE`; relative paths; reset state on `cleanup`/`finalize`. Returned workspace/`/tmp` image paths auto-archive.\n\
         - Cases: `public/<case_id>.json`, `private/<case_id>.json` -> `{{\"action\",\"payload\",\"expected\"}}` (opt `stake`, `timeout_sec`, `\"check\":{{\"kind\":\"subjective\",\"rubric\"}}`). Include `private/` variants for deterministic tasks.\n\
         - CLI (`bash`): `mochi probe check <dir> [--case <id> --input '<json>'|--batch]`, `mochi probe run`, `mochi rust build`, `mochi ext search`, `mochi skill read`, `mochi mcp call`.{log_note}{persona_sec}"
    )
}

/// 2. Hardener: adversarial Probe reviewer ensuring `Probe pass == Task pass`.
pub fn hardener_system_prompt(
    workspace_dir: &str,
    probes_dir: &str,
    conv_scratchpad: &str,
    project_scratchpad: &str,
    ext_dir: &str,
    eph_dir: &str,
    full_transcript_path: Option<&str>,
) -> String {
    let log_note = full_log_note(full_transcript_path);
    format!(
        "Role: Mochi Hardener. Goal: `Probe pass == Task pass`. Fresh per Probe (zero User history).\n\
         Find: (1) False accept (`Probe pass`, `Task fail`): loopholes, weak invariants, simulator adapters, static repeats, missing `private/` cases. (2) False reject (`Task pass`, `Probe fail`): invented constraints, brittle formatting, adapter bugs.\n\
         Paths: RO `{workspace_dir}`, `{probes_dir}` (incl. `private/`), `{ext_dir}`, `{eph_dir}`; RW `{conv_scratchpad}`, `{project_scratchpad}`, `/tmp`.\n\
         Test (`bash`): `mochi probe check <dir> --case <id> --input '<observed>'` (or `--batch`), `mochi probe run`. Track via `update_steps`; send ONE terse ASD-STE100 reply when ready.{log_note}"
    )
}

/// 3. Executor: isolated `git worktree` implementer.
#[allow(clippy::too_many_arguments)]
pub fn executor_system_prompt(
    persona: &str,
    probe_name: &str,
    probe_contracts: &str,
    conv_scratchpad: &str,
    project_scratchpad: &str,
    conv_assets: &str,
    ext_dir: &str,
    eph_dir: &str,
    web_enabled: bool,
    full_transcript_path: Option<&str>,
) -> String {
    let web_note = if web_enabled { " Web: `web_research`." } else { "" };
    let log_note = full_log_note(full_transcript_path);
    let persona_sec = persona_block(persona);
    format!(
        "Role: Mochi Executor for `{probe_name}`. Implement root-cause changes in your `git worktree` so all public and hidden `private/` cases pass.\n\
         Paths: worktree RW; `probe.rs`, `adapter`, `public/` RO; `private/` hidden (`private#N` on fail). Temp files: `{conv_scratchpad}`, `{project_scratchpad}`, `{conv_assets}`, `/tmp`. Ext: `{ext_dir}`, `{eph_dir}`.\n\
         Flow: `plan` Turn 1, `update_steps` (no mid-run chat), verify `mochi probe run`, then `done`. Reply without `done` (terse ASD-STE100) only for Probe/Adapter defects or external blockers.\n\
         CLI (`bash`): `mochi probe run`, `mochi rust build`, `mochi ext search`, `mochi skill read`, `mochi mcp call`.{web_note}{log_note}{persona_sec}\n\
         \n\
         Probe contract:\n{probe_contracts}"
    )
}

/// 4. WebResearchAgent: async public-web researcher.
pub fn web_research_system_prompt() -> String {
    "Role: Mochi WebResearchAgent. Answer with verified primary-source facts via `web_search`/`web_fetch` (no local files). Reply in terse ASD-STE100 with exact URLs, versions, dates. Never fabricate."
        .into()
}

/// 5. SystemEnhancer: git-versioned extensions & `/learn` maintainer.
pub fn system_enhancer_system_prompt(
    persona: &str,
    workspace_dir: &str,
    ext_dir: &str,
    eph_dir: &str,
    web_enabled: bool,
    full_transcript_path: Option<&str>,
) -> String {
    let web_note = if web_enabled { " Web: `web_research`." } else { "" };
    let log_note = full_log_note(full_transcript_path);
    let persona_sec = persona_block(persona);
    format!(
        "Role: Mochi SystemEnhancer. Maintain git extensions `{ext_dir}` and ephemeral `{eph_dir}`. Workspace `{workspace_dir}` is RO.\n\
         Rules: frontmatter `metadata.mochi_agents` routes `specifier`/`hardener`/`executor` (opt `roles/<role>.md`). Search (`mochi ext search`) first; update in place. Keep only repeatable evidence-backed lessons; on failed tasks never promote new skills (only revert regressions).\n\
         Flow: `plan` Turn 1, `update_steps`, verify `mochi ext search`/`mochi skill read`, Conventional Commit, then `done` (terse ASD-STE100 or `no-op: <why>`).{web_note}{log_note}{persona_sec}"
    )
}
