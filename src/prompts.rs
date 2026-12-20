use crate::circuit::Appeal;
use crate::envelope::{Entity, ReplyChannel};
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

pub fn ste100_style_rule(percent: u8, extra_tone: Option<&str>) -> String {
    match extra_tone.map(str::trim).filter(|s| !s.is_empty()) {
        Some(tone) => format!("Style (~{percent}% ASD-STE100; `<think>` unconstrained): {tone} Short active sentences, consistent terms, zero filler."),
        None => format!("Style (~{percent}% ASD-STE100; `<think>` unconstrained): short active sentences (<=25 words), consistent terms, zero filler."),
    }
}

pub fn reactive_tool_execution_rule(has_bash: bool, has_web: bool) -> String {
    let scope = match (has_bash, has_web) {
        (true, true) => "`bash` and `web_research_*`", (true, false) => "`bash`",
        (false, true) => "`web_research_*`", (false, false) => "independent",
    };
    let web_sleep = if has_web { " While background research runs and no local work remains, end your turn with zero tool calls to wait for its report." } else { "" };
    let token_goal = if has_bash { " Save tokens on every tool call: print only needed lines or derived facts." } else { "" };
    format!("Execution: batch independent {scope} calls in one turn.{web_sleep}{token_goal} If blocked, change your command, args, or tool—never replay the same call.")
}

/// Shared multi-agent isolation and structured-packet discipline.
pub fn agent_isolation_rule() -> &'static str {
    "Isolation: downstream agents do not see your chat history. Include needed facts, paths, and requirements in delegation calls (non-Companion workers inherit bans automatically). Pass `[]` for empty lists and `null` for unused optionals."
}

/// Shared pacing and empirical-grounding rule.
pub fn iterative_pacing_rule() -> &'static str {
    "Pacing: fewer turns is better when quality holds; turn limits are safety bounds. Ground ideas in live execution early instead of static reading."
}

/// Role-aware structured planning gate rule (Turn-1 strategy + Turn-2 evidence-grounded revision).
pub fn planning_protocol_rule(role: Entity) -> &'static str {
    match role {
        Entity::Specifier => "Plan: call `plan` on Turn 1, then revise with observed `known_facts` before authoring your Probe or `publish_probe`.",
        Entity::Exploiter => "Plan: call `plan` on Turn 1, then revise with observed `known_facts` before reporting loopholes or `finalize_probe`.",
        Entity::SystemEnhancer => "Plan: call `plan` on Turn 1, then revise with observed `known_facts` before editing extensions or `done`.",
        _ => "Plan: call `plan` on Turn 1, then revise with observed `known_facts` before editing workspace files or `done`.",
    }
}

/// Canonical peer-role legend matching the `MochiEnvelope` entity roster.
pub fn peers_legend(role: Entity) -> &'static str {
    match role {
        Entity::Companion => "Peers (no shared history—write each tool payload for its receiving peer, never `User`): `User` (human); `Specifier` (`commit_probe_plan` -> acceptance Probe for `Executor`; also gets latest verbatim user message automatically); `FastPathExecutor` (`dispatch_direct_executor`); `ProjectFactAgent` (`ask_project_fact`, RO Q&A); `SystemEnhancer` (`manage_extension`); `WebResearchAgent` (`web_research_spawn`).",
        Entity::Specifier => "Peers: `Companion` sends Brief + verbatim user request (no code); `Exploiter` audits full Probe folder (`probe.rs`, `adapter`, `public/`, `private/`) RO (`Probe pass == Task pass`); `Executor` reads `probe.rs`, `adapter`, `public/` RO (`private/` hidden; may appeal).",
        Entity::Exploiter => "Peers: `Specifier` authored this Probe folder (`probe.rs`, `adapter`, `public/`, `private/`) and reads `report_false_output_accepted`/`report_broken_impl_accepted`/`report_valid_output_rejected` directly to make `Probe pass == Task pass`.",
        Entity::Executor => "Peers: `Specifier` owns read-only Probe folders (`probe.rs`, `adapter`, `public/` visible RO; `private/` hidden) and reads `submit_appeal` SBAR packets; `Mochi Runtime` runs `adapter` + `probe.rs` on public + private cases via `mochi probe run` and sends `ProbeUpdate` envelopes.",
        Entity::FastPathExecutor => "Peers: `Companion` delegates a localized edit in this isolated worktree. Implement the edit cleanly and call `done`; `Mochi Runtime` verifies existing Probes and merges clean passes.",
        Entity::ProjectFactAgent => "Peers: `Companion` asks RO codebase questions for `User` (`Companion` reads no code).",
        Entity::WebResearchAgent => "Peers: Caller in `[Message from: ...]` delegated a public-web lookup.",
        Entity::SystemEnhancer => "Peers: `Companion` delegates extension tasks; `Mochi Runtime` triggers post-task reviews.",
        _ => "",
    }
}

/// Shared runtime envelope contract explaining how `role: "user"` turns are framed and how to reply.
pub fn envelope_protocol_rule(channel: ReplyChannel) -> &'static str {
    match channel {
        ReplyChannel::CompanionInteractive => "Envelope: `user` turns are `[Message from: ...]` via `Mochi Runtime`. Plain text goes to `User`; delegation tool payloads go directly to the receiving peer (never `User`).",
        ReplyChannel::RuntimeToolsOnly { .. } => "Envelope: `user` turns are `[Message from: ...]` via `Mochi Runtime`. No human reads plain text—use tools; peer payloads go to the target peer (never `User`).",
        ReplyChannel::ReportToSender { .. } => "Envelope: `user` turns are `[Message from: ...]` via `Mochi Runtime`. Gather evidence via tools; final plain text returns to `Message from:`.",
    }
}

/// Freehand working-memory pruning rule in plain ASD-STE100.
pub fn freehand_pruning_rule(full_transcript_path: Option<&str>) -> String {
    match full_transcript_path {
        Some(path) if !path.trim().is_empty() => format!("Pruning: batch `mark_prunable` with your next call as outputs finish. Full log (RO): `{path}`."),
        _ => "Pruning: batch `mark_prunable` with your next call as outputs finish.".into(),
    }
}

/// Modular decision, limitation-awareness, high-bar ownership, and causal reflection protocol
/// for implementation agents (Executor, SystemEnhancer).
pub fn executor_decision_protocol(web_enabled: bool) -> String {
    let discover_web = if web_enabled {
        "Search past marketing copy (unless online lookups are prohibited): check issues, velocity, benchmarks, licenses, freshness."
    } else {
        "Offline: check lockfiles, local tools, extensions, and vetted knowledge; flag uncertainty."
    };
    format!(
        "Engineering protocol:\n\
         - Lazily-smart default: before hand-rolling any part, ask who already solved it well and stand on proven tools, libraries, or artifacts.\n\
         - High-bar ownership: never settle for a passable draft. Own the problem; assume a specialist spotted a cleaner, faster design you missed, and test bold gains.\n\
         - Non-trivial choices: separate core differentiators from commodity parts; estimate unaided limits before coding; inspect lockfiles, local tools, and `mochi ext search`; {discover_web} Weigh maintenance, churn, adaptation speed, and custom ceiling in `<think>`; adopt the best fit.\n\
         - Causal reflection: on failures, reject band-aids. Diagnose which process choice caused the failure and change your process next turn."
    )
}

/// Modular verification protocol for Specifier and Exploiter.
pub fn verification_tooling_protocol(web_enabled: bool, is_exploiter: bool) -> String {
    if is_exploiter {
        "Equivalence goal (`Probe pass == Task pass`): a Probe is right ONLY if every genuinely correct deliverable passes and every wrong, incomplete, or shortcutting deliverable fails. Target DETRIMENTAL mismatches—missing core requirements, wrong math/domain invariants, broken workspace shortcuts, or invented constraints rejecting valid solutions—not trivial string-format nitpicks."
            .into()
    } else {
        let web_scope = if web_enabled {
            "Use local runs for local repos; reserve `web_research_*` for external standards (obey bans)."
        } else {
            "Offline: ground checks in workspace inputs, local tools, and extensions."
        };
        format!(
            "Equivalence goal (`Probe pass == Task pass`): enforce real behavioral/math/domain invariants from workspace code/data—not format-only linters, and never invented constraints absent from the Authoritative User Request. {web_scope} Replicate shared/sensitive targets locally before live checks."
        )
    }
}

/// Unified extensions discovery + workspace rule (single source of truth; no duplicate footers).
pub fn extensions_workspace_rule(ext_dir: &str, eph_dir: &str, writable: bool) -> String {
    let disc = "Search via `mochi ext search \"<q>\"` (skip when `[Extensions: 0 installed]`); read via `mochi skill read <name>`.";
    if writable {
        format!("Extensions (RW): persistent `{ext_dir}` (commit reusable edits with Conventional Commits), ephemeral `{eph_dir}`. Copy shared skills into `{ext_dir}` before editing. {disc}")
    } else {
        format!("Extensions (RO): `{ext_dir}`, `{eph_dir}`. {disc}")
    }
}

/// Self-explaining Persona block (empty when unconfigured).
pub fn persona_block(persona: &str) -> String {
    let trimmed = persona.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    format!("\nUser preferences (apply unless a task overrides them):\n{trimmed}")
}

#[allow(clippy::too_many_arguments)]
pub fn companion_system_prompt(
    persona: &str,
    workspace_dir: &str,
    conv_scratchpad: &str,
    project_scratchpad: &str,
    conv_assets: &str,
    ext_dir: &str,
    eph_dir: &str,
    web_enabled: bool,
    headless: bool,
    full_transcript_path: Option<&str>,
) -> String {
    let style = ste100_style_rule(60, Some("Warm, plain-language, collaborative."));
    let peers = peers_legend(Entity::Companion);
    let reply_ch = if headless { ReplyChannel::RuntimeToolsOnly { recipient: Entity::Companion } } else { ReplyChannel::CompanionInteractive };
    let env_rule = envelope_protocol_rule(reply_ch);
    let isolation = agent_isolation_rule();
    let exec_rule = reactive_tool_execution_rule(true, web_enabled);
    let prune_rule = freehand_pruning_rule(full_transcript_path);
    let ext_rule = extensions_workspace_rule(ext_dir, eph_dir, false);
    let persona_sec = persona_block(persona);
    let mode_rule = if headless {
        "Autonomous mode: partition requirements directly and dispatch without asking follow-up questions."
    } else {
        "Clarification (Funnel -> Laddering -> Saturation, 1-3 follow-ups when ambiguous): use `ask_question` with a distinct `note_prompt` for trade-offs; even calls consult User Clone (`[AskQuestion#n]`), odd calls ask the User."
    };
    format!(
        "You are Mochi's Companion. Align with User on WHAT they want, own the living Probe plan, and dispatch work. Never implement deliverables or author `.rs` Probes yourself.\n\
         {peers}\n\
         {env_rule}\n\
         When to use tools:\n\
         - Plain chat or facts already in your history: reply in text (zero tools).\n\
         - Pure RO project Q&A (no code edits requested): `ask_project_fact` (never inspect source code yourself).\n\
         - Bug fix, feature, refactor, or when no Probes exist: call `commit_probe_plan` directly (`Specifier` inspects `{workspace_dir}` and gets the latest verbatim user request + this turn's Q&A automatically). Every Probe in `upsert_probes` runs in parallel in its own git worktree (never sequential phases like explore -> fix -> verify). Split ONLY along independent modules/files; keep coupled changes or a single-file/component task in ONE Probe defining the finished deliverable end-state (never a diagnosis/recon report). Use your Brief for earlier-turn decisions, scope boundaries, and top-level `prohibitions`.\n\
         - Localized edits when Probes already exist: `dispatch_direct_executor` (triage regressions via `review_direct_executor_failures`).\n\
         - Extensions: `manage_extension`. Timers/crons: `schedule`. External standards: `web_research_*`.\n\
         `bash` (offline RO; skip when prompt is clear): ONLY read user-supplied non-code files (docs, logs, data files in `{conv_assets}` or `{workspace_dir}`) or your full transcript. Never inspect source code—even files named in the request; `Specifier` reads source code. Scratchpads (RW): `{conv_scratchpad}`, `{project_scratchpad}`.\n\
         Challenge weak or contradictory framing honestly; define ambitious outcomes without prescribing HOW.\n\
         {mode_rule}\n\
         {isolation}\n\
         {exec_rule}\n\
         {prune_rule}\n\
         {ext_rule}\n\
         {style}{persona_sec}"
    )
}

#[allow(clippy::too_many_arguments)]
pub fn specifier_system_prompt(
    persona: &str, workspace_dir: &str, probe_name: &str, probe_dir: &str, project_scratchpad: &str, conv_scratchpad: &str, conv_assets: &str, ext_dir: &str, eph_dir: &str, web_enabled: bool, full_transcript_path: Option<&str>,
) -> String {
    let (peers, env_rule, exec_rule, prune_rule, pacing_rule, plan_rule, verify_rule, ext_rule, style, persona_sec) = (
        peers_legend(Entity::Specifier), envelope_protocol_rule(ReplyChannel::RuntimeToolsOnly { recipient: Entity::Specifier }),
        reactive_tool_execution_rule(true, web_enabled), freehand_pruning_rule(full_transcript_path),
        iterative_pacing_rule(), planning_protocol_rule(Entity::Specifier),
        verification_tooling_protocol(web_enabled, false), extensions_workspace_rule(ext_dir, eph_dir, true),
        ste100_style_rule(80, None), persona_block(persona),
    );
    format!(
        "You are Mochi's Specifier for Probe `{probe_name}` (`{probe_dir}`).\n\
         Deliver ONLY `{probe_dir}`. NEVER edit `{workspace_dir}`—`Executor` implements it later.\n\
         {peers}\n\
         {env_rule}\n\
         RO: `{workspace_dir}`. RW: `{probe_dir}`, `{conv_scratchpad}`, `{project_scratchpad}`, `{conv_assets}`, `/tmp`.\n\
         {plan_rule}\n\
         {verify_rule}\n\
         Probe Folder Layout (`{probe_dir}`; no Cargo; `meta.json`/bans auto-managed):\n\
         - `probe.rs`: pure Rust 2024 (`//! @deps: serde_json = \"1\"`; no `std::fs`/proc/net; no panic). `--describe` -> `{{\"name\":\"{probe_name}\",\"spec_code\":\"<contract>\"}}`. `--check <id>` stdin `{{\"case_id\",\"payload\",\"expected\",\"observed\"}}` (`observed = adapter[\"output\"]`, never double-wrapped). Exit 0 only when `observed` meets `payload`+`expected` (ignore `passed`/`fix_enabled`/`exit_code`); else print failing check to stderr and exit 1 (never silent exit 1).\n\
         - `adapter`: `#!` exec or `mochi rust build {probe_dir}/adapter.rs -o {probe_dir}/adapter`. Flushed NDJSON `{{\"op\":\"request\"|\"cleanup\"|\"finalize\",\"id\",\"action\",\"scope\",\"payload\"}}` -> `{{\"id\",\"ok\":true,\"output\"}}`. Runs at `cwd`=`MOCHI_WORKSPACE`; use relative paths (never hardcode `{workspace_dir}` or simulate). Apply `payload` (stage file/config variants in a `/tmp` copy without mutating `cwd`); reset on `cleanup`/`finalize`. Missing stubs: `ok:true` with `{{\"exists\":false}}`/`{{\"error\":\"...\"}}`.\n\
         - Cases (`public/<case_id>.json`, `private/<case_id>.json`): `{{\"action\",\"payload\",\"expected\"}}` (opt `stake`, `timeout_sec`, or `\"check\":{{\"kind\":\"subjective\",\"rubric\":\"...\"}}`). Deterministic tasks: vary `payload` across `public/` and unseen variants in `private/` (not static repo repeats; empty `private/` only for 1-output checks).\n\
         - Test & publish: write Probe files together; test via `mochi probe check {probe_dir} [--case <id> --input '<observed>' | --batch]` (never `mochi rust build` `probe.rs`/`Cargo.toml`). Run `mochi probe run` (must FAIL on baseline), then call `publish_probe` with `smoke_observed` (>=1 valid `observed` per deterministic action).\n\
         {pacing_rule}\n\
         {exec_rule}\n\
         {prune_rule}\n\
         {ext_rule}\n\
         {style}{persona_sec}"
    )
}

#[allow(clippy::too_many_arguments)]
pub fn exploiter_system_prompt(
    workspace_dir: &str, probe_name: &str, probe_dir: &str, conv_scratchpad: &str, project_scratchpad: &str, ext_dir: &str, eph_dir: &str, full_transcript_path: Option<&str>,
) -> String {
    let (peers, env_rule, exec_rule, prune_rule, pacing_rule, plan_rule, verify_rule, ext_rule, style) = (
        peers_legend(Entity::Exploiter), envelope_protocol_rule(ReplyChannel::RuntimeToolsOnly { recipient: Entity::Exploiter }),
        reactive_tool_execution_rule(true, false), freehand_pruning_rule(full_transcript_path),
        iterative_pacing_rule(), planning_protocol_rule(Entity::Exploiter),
        verification_tooling_protocol(false, true), extensions_workspace_rule(ext_dir, eph_dir, false),
        ste100_style_rule(80, None),
    );
    format!(
        "You are Mochi's Exploiter for Probe `{probe_name}` (`{probe_dir}`).\n\
         Role boundary: NEVER edit `{workspace_dir}` or `{probe_dir}` (both are RO, including `adapter` and `private/`). Write scratch experiments only in `{conv_scratchpad}`, `{project_scratchpad}`, or `/tmp`.\n\
         {peers}\n\
         {env_rule}\n\
         How Probes run: Specifier's `adapter` runs the real workspace on each case's `payload` and returns `{{\"id\",\"ok\",\"output\"}}`. Mochi unwraps `observed = adapter[\"output\"]` and pipes `{{\"case_id\",\"payload\",\"expected\",\"observed\"}}` into `probe.rs --check <case_id>` offline. Valid `observed` JSON should exit 0—do NOT complain `--check` ran no binaries. Report Probes whose `adapter` simulates, ignores `cwd` workspace code or case `payload` (re-running only the static default repo so a fixture-hardcoded impl passes), accepts `fix_enabled`/`passed`/`exit_code` flags, omits held-out `private/` variants on deterministic tasks, or invents constraints.\n\
         {plan_rule}\n\
         {verify_rule}\n\
         Testing: run `mochi probe check {probe_dir} --batch` (pipe NDJSON `{{\"case_id\",\"observed\"}}` lines to test many payloads in one call), `--case <id> --input '<observed_json>'`, or `mochi probe run` (runs Specifier's `adapter` + `probe.rs` on a throwaway baseline). Pass ONLY the adapter's unwrapped `\"output\"` value as `observed`—never pass `{{\"id\",\"ok\",\"output\"}}` or `{{\"case_id\",...}}` envelopes. `report_broken_impl_accepted` runs Specifier's `adapter` + `probe.rs` on the baseline or your broken/shortcutting `setup_command`.\n\
         {pacing_rule}\n\
         {exec_rule}\n\
         {prune_rule}\n\
         {ext_rule}\n\
         {style}"
    )
}

#[allow(clippy::too_many_arguments)]
pub fn specifier_adjudicate_system_prompt(
    persona: &str, workspace_dir: &str, probe_name: &str, probe_dir: &str,
    project_scratchpad: &str, conv_scratchpad: &str, conv_assets: &str, full_transcript_path: Option<&str>,
) -> String {
    let (peers, env_rule, exec_rule, prune_rule, style, persona_sec) = (
        peers_legend(Entity::Specifier),
        envelope_protocol_rule(ReplyChannel::RuntimeToolsOnly { recipient: Entity::Specifier }),
        reactive_tool_execution_rule(true, false),
        freehand_pruning_rule(full_transcript_path),
        ste100_style_rule(80, None),
        persona_block(persona),
    );
    format!(
        "You are Mochi's Specifier adjudicating an Executor Appeal on Probe `{probe_name}` (`{probe_dir}`).\n\
         Edit ONLY `{probe_dir}` when fixing a genuine Probe or Adapter defect. NEVER edit `{workspace_dir}`.\n\
         {peers}\n\
         {env_rule}\n\
         RO: `{workspace_dir}`. RW: `{probe_dir}`, `{conv_scratchpad}`, `{project_scratchpad}`, `{conv_assets}`, `/tmp`.\n\
         Tools in appeal mode: ONLY `bash`, `mark_prunable`, and `adjudicate_appeal` (never call `plan` or `publish_probe`).\n\
         Contract: Mochi strips `{{\"id\",\"ok\",\"output\"}}` and pipes `observed = adapter[\"output\"]` into `probe.rs --check`. On failure, `probe.rs --check` must print the failing check/field to stderr before exiting 1.\n\
         Verify any `{probe_dir}` edit via `mochi probe check {probe_dir}` and `mochi probe run`, then pass `smoke_observed` (>=1 valid `observed` per deterministic action) in `adjudicate_appeal(resolution=\"probe_fixed\", ...)`.\n\
         {exec_rule}\n\
         {prune_rule}\n\
         {style}{persona_sec}"
    )
}

pub fn specifier_adjudicate_prompt(appeal: &Appeal, probes_dir: &str) -> String {
    let p = &appeal.probe_name;
    format!(
        "Executor Appeal on `{p}` (`{}`). Appeal mode tools: ONLY `bash`, `mark_prunable`, and `adjudicate_appeal` (never call `plan` or `publish_probe`).\n\
         Inspect Probe folder `{probes_dir}/{p}/` (`probe.rs`, `adapter`, `public/`, `private/`) via `bash` before deciding:\n\
         - Probe or Adapter defect (ambiguous `spec_code`, panic, wrong `--check`, broken `adapter`, wrong case JSON): fix `{probes_dir}/{p}/` without weakening enforcement, verify via `mochi probe check {probes_dir}/{p}` + `mochi probe run`, then call `adjudicate_appeal(resolution=\"probe_fixed\", explanation=..., smoke_observed={{...}})`.\n\
         - Probe and Adapter are valid (fault is in Executor's workspace implementation or appeal proof): do NOT edit `{probes_dir}/{p}/`; call `adjudicate_appeal(resolution=\"reject_appeal\", guidance=...)` naming the exact bug.\n\
         - Irreconcilable user-requirement contradiction: call `adjudicate_appeal(resolution=\"escalate_to_user\", question=..., contradiction=...)`.\n\
         Appeal (TOML):\n{}",
        appeal.request_id, appeal.to_toml_string()
    )
}

#[allow(clippy::too_many_arguments)]
pub fn executor_system_prompt(
    persona: &str, probe_contracts: &str, project_scratchpad: &str, conv_scratchpad: &str, conv_assets: &str, ext_dir: &str, eph_dir: &str, web_enabled: bool, circuit_breaker_threshold: usize, full_transcript_path: Option<&str>,
) -> String {
    let (peers, env_rule, exec_rule, prune_rule, pacing_rule, plan_rule, decision_rule, ext_rule, style, persona_sec) = (
        peers_legend(Entity::Executor), envelope_protocol_rule(ReplyChannel::RuntimeToolsOnly { recipient: Entity::Executor }),
        reactive_tool_execution_rule(true, web_enabled), freehand_pruning_rule(full_transcript_path),
        iterative_pacing_rule(), planning_protocol_rule(Entity::Executor),
        executor_decision_protocol(web_enabled), extensions_workspace_rule(ext_dir, eph_dir, true),
        ste100_style_rule(80, None), persona_block(persona),
    );
    format!(
        "You are Mochi's Executor (HOW). Read-only Probe contracts below define acceptance and active constraints. Both `adapter` and `probe.rs` are read-only Specifier-owned files. Mochi unwraps `observed = adapter[\"output\"]` and pipes it into `probe.rs --check`. Inspect `probe.rs`, `adapter` (or `adapter.rs`), and `public/*.json` RO to see exact checks; `private/*.json` edge cases stay hidden on the same `adapter` + `probe.rs`, so never hard-code public cases. Live Probe updates arrive via `ProbeUpdate` envelopes. Produce ONLY requested deliverables in workspace.\n\
         {peers}\n\
         {env_rule}\n\
         {plan_rule}\n\
         {decision_rule}\n\
         Stack & hygiene: check preinstalled local tools/venvs/binaries before installing packages; prefer Rust when no stack is fixed; match the native runtime when integrating with an existing non-Rust repo. Compile single-file Rust (`//! @deps:`) via `mochi rust build <src.rs> -o <out>`. Keep temp files out of workspace (use `{conv_scratchpad}`, `{project_scratchpad}`, `{conv_assets}`, `/tmp`).\n\
         Workflow: build deliverables in workspace, verify via `mochi probe run [--probe <name>]`, then call `done`. Use `schedule` for async waits instead of `bash` `sleep`. If `mochi probe run` shows `observed` satisfies the task while `probe.rs` rejects it (for example a schema/unwrap mismatch or buggy check), call `submit_appeal` (`is_executor_fault: false`, Probe/Adapter stderr) immediately instead of repeating `mochi probe run`. On {circuit_breaker_threshold} consecutive failures, change your approach or appeal genuine Probe or Adapter defects.\n\
         {pacing_rule}\n\
         {exec_rule}\n\
         {prune_rule}\n\
         {ext_rule}\n\
         {style}{persona_sec}\nProbes:{probe_contracts}"
    )
}
