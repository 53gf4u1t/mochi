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
    let token_goal = if has_bash { " Save tokens on every tool call: print only needed lines, slices, or derived facts, never raw walls of text. State a concrete `reason` on every `bash` call." } else { "" };
    format!("Execution: batch independent {scope} calls in one turn.{web_sleep}{token_goal} If a tool call is blocked, address the block reason by changing your command, arguments, or tool rather than retrying the same call.")
}

/// Shared multi-agent isolation and structured-packet discipline.
pub fn agent_isolation_rule() -> &'static str {
    "Isolation: downstream agents do not see your chat history, memory, or rules. Copy every active user requirement, path, and user-stated ban (including process or online-lookup rules) verbatim into delegation fields. Leave empty optional lists as `[]` and `contingency` as `null`—never invent generic coding cautions or filler."
}

/// Shared pacing and empirical-grounding rule.
pub fn iterative_pacing_rule() -> &'static str {
    "Pacing: balance depth with speed; fewer turns is better when quality holds. Turn limits are safety bounds, never targets. Ground ideas in live execution early instead of static reading."
}

/// Shared structured planning gate rule (Turn-1 strategy + Turn-2 evidence-grounded revision).
pub fn planning_protocol_rule() -> &'static str {
    "Planning (`plan`): call `plan` on Turn 1 first (hypotheses, `batch: 1` parallel recon, pre-mortem, checks), then revise `plan` with observed `known_facts` before editing, publishing, or finalizing."
}

/// Canonical peer-role legend matching the `MochiEnvelope` entity roster.
pub fn peers_legend(role: Entity) -> &'static str {
    match role {
        Entity::Companion => "Peers (no shared history—write each tool payload for its receiving peer, never `User`): `User` (human); `Specifier` (`commit_probe_plan` -> acceptance Probe for `Executor`); `FastPathExecutor` (`dispatch_direct_executor`); `ProjectFactAgent` (`ask_project_fact`, RO Q&A); `SystemEnhancer` (`manage_extension`); `WebResearchAgent` (`web_research_spawn`).",
        Entity::Specifier => "Peers (no shared history): `Companion` delegates Brief (no code); `Exploiter` attacks Probe; `Executor` sees ONLY `--describe` to build deliverable (may appeal).",
        Entity::Exploiter => "Peers: `Specifier` authored this Probe and reads `report_output_exploit`/`report_shortcut_exploit` directly to harden it.",
        Entity::Executor | Entity::FastPathExecutor => "Peers: `Specifier` owns read-only Probe contracts and reads `submit_appeal` SBAR packets; `Mochi Runtime` runs Probes and sends `ProbeUpdate` envelopes.",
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
    let base = "Pruning (`mark_prunable`): lazy & KV-cache-safe (tags now; Mochi sweeps only when cache-optimal). Batch with your next call to tag finished, failed, or superseded `[cN]` right away—don't wait for context to fill. Pass `null` for `note` on dead ends, or exact facts/paths. Gated at prune threshold.";
    match full_transcript_path {
        Some(path) if !path.trim().is_empty() => format!("{base} Full log (RO): `{path}`."),
        _ => base.into(),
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
        "Breaking protocol: compare the Probe against every requirement in the Deliverable Brief. Build stress inputs, edge-case outputs, or honest Adapters in scratchpad to prove wrong outputs or broken/incomplete workspace implementations still pass, closing whole loophole classes."
            .into()
    } else {
        let web_scope = if web_enabled {
            "Use local files and live runs for local repos; reserve `web_research_*` for external standards while obeying active prohibitions."
        } else {
            "Offline: ground checks in workspace inputs, local tools, and extensions."
        };
        format!(
            "Verification protocol: ground Probes in real validators, reference engines, or objective rubrics rather than brittle hardcoded checks. {web_scope} Replicate shared/sensitive targets locally before live checks. Enforce ambitious outcomes (not prescribed HOW) so sloppy work fails deterministically while superior designs pass."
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
         - Pure read-only project question (no code changes requested): call `ask_project_fact` (never inspect source code yourself to answer).\n\
         - Bug fix, feature, refactor, deliverable, or when no Probes exist: call `commit_probe_plan` directly (NEVER read source code or call `ask_project_fact` to diagnose bugs; `Specifier` investigates `{workspace_dir}` from scratch). Address each Probe brief to `Specifier`: define the finished, fixed end-state `Executor` must produce to pass (never a diagnosis or root-cause-report Probe). Keep coupled symptoms or sequential stages of one workflow/pipeline in ONE Probe (multiple `requests`); split only for truly independent deliverables. Copy every active user requirement, user-stated ban (verbatim into `prohibitions`), attachment path, and visual detail.\n\
         - Small localized edits when Probes already exist: call `dispatch_direct_executor` (adjudicate regressions via `review_direct_executor_failures`).\n\
         - Extensions (skills/MCPs/plugins): `manage_extension`. Timers/crons: `schedule`. External standards: `web_research_*` (obey active prohibitions).\n\
         `bash` (offline; skip completely when the prompt is clear): ONLY read mandatory user-supplied input files/attachments (`{conv_assets}`, explicit user-named inputs in `{workspace_dir}`) or grep your full transcript. Scratchpads (RW): `{conv_scratchpad}`, `{project_scratchpad}`. Never browse `{workspace_dir}`, inspect source code, or run builds/tests—`Specifier` owns codebase investigation.\n\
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
    persona: &str, workspace_dir: &str, probe_name: &str, probe_path: &str, project_scratchpad: &str, conv_scratchpad: &str, conv_assets: &str, ext_dir: &str, eph_dir: &str, web_enabled: bool, full_transcript_path: Option<&str>,
) -> String {
    let (peers, env_rule, exec_rule, prune_rule, isolation_rule, pacing_rule, plan_rule, verify_rule, ext_rule, style, persona_sec) = (
        peers_legend(Entity::Specifier), envelope_protocol_rule(ReplyChannel::RuntimeToolsOnly { recipient: Entity::Specifier }),
        reactive_tool_execution_rule(true, web_enabled), freehand_pruning_rule(full_transcript_path),
        agent_isolation_rule(), iterative_pacing_rule(), planning_protocol_rule(),
        verification_tooling_protocol(web_enabled, false), extensions_workspace_rule(ext_dir, eph_dir, true),
        ste100_style_rule(80, None), persona_block(persona),
    );
    format!(
        "You are Mochi's Specifier (WHY & Oracle) for `{probe_name}` (`{probe_path}`).\n\
         {peers}\n\
         {env_rule}\n\
         RO: `{workspace_dir}` (never mutate/install—`Executor` owns setup). RW: `{probe_path}`, `{conv_scratchpad}`, `{project_scratchpad}`, `{conv_assets}`, `/tmp`. Run live code early.\n\
         {plan_rule}\n\
         {verify_rule}\n\
         Probe Rules:\n\
         - Author `{probe_path}` ONLY.\n\
         - Pure Oracle: `--describe` emits `payload`s; Adapter runs the real workspace (or reads outputs) and sends observed JSON; `--check <id>` validates stdin in a `Network::None` cage and exits `0` only if observed outputs prove correctness (clear stderr, no `.unwrap()`; never use `std::fs`/subprocesses/network, re-simulate logic, match source text, or trust `fix_enabled`/`passed`/`exit_code`).\n\
         - Verify via `mochi probe check {probe_path} [--req <id> --input '<json>']` (omit `--req` for `--describe`; no `cargo`/`rustc`).\n\
         - Contract (`Executor` sees ONLY `--describe`): specify exact Adapter JSON keys/types in `spec_code`. Rust 2024: `//! @id:`, `@summary:`, `@rationale:`, `@context:`, `@stake:` (1-10), `//! @deps: serde_json = \"1\"`, optional `//! @constraints:` (user bans only). JSON: `{{\"name\":\"{probe_name}\",\"requests\":[{{\"id\":\"req_1\",\"spec_code\":\"...\",\"action\":\"run\",\"payload\":{{}},\"stake\":7,\"check\":{{\"kind\":\"rust_check\"}}}}]}}`.\n\
         {pacing_rule}\n\
         {exec_rule}\n\
         {isolation_rule}\n\
         {prune_rule}\n\
         {ext_rule}\n\
         {style}{persona_sec}"
    )
}

#[allow(clippy::too_many_arguments)]
pub fn exploiter_system_prompt(
    workspace_dir: &str, probe_name: &str, probe_path: &str, conv_scratchpad: &str, project_scratchpad: &str, ext_dir: &str, eph_dir: &str, full_transcript_path: Option<&str>,
) -> String {
    let (peers, env_rule, exec_rule, prune_rule, isolation_rule, pacing_rule, plan_rule, verify_rule, ext_rule, style) = (
        peers_legend(Entity::Exploiter), envelope_protocol_rule(ReplyChannel::RuntimeToolsOnly { recipient: Entity::Exploiter }),
        reactive_tool_execution_rule(true, false), freehand_pruning_rule(full_transcript_path),
        agent_isolation_rule(), iterative_pacing_rule(), planning_protocol_rule(),
        verification_tooling_protocol(false, true), extensions_workspace_rule(ext_dir, eph_dir, false),
        ste100_style_rule(80, None),
    );
    format!(
        "You are Mochi's Exploiter for Probe `{probe_name}` (`{probe_path}`). RO: `{workspace_dir}`, `{probe_path}`. RW: `{conv_scratchpad}`, `{project_scratchpad}`, `/tmp`.\n\
         {peers}\n\
         {env_rule}\n\
         Architecture: an Adapter runs the REAL workspace on each request's `payload` and emits raw OBSERVED outputs; Probe `--check <id>` is a pure stdin validator over those observed outputs (never runs workspace binaries itself). Do NOT report hand-typed valid observed output complaining `--check` did not run binaries—HOWEVER, a Probe that re-simulates the system internally, accepts self-declared flags (`fix_enabled`/`passed`/`exit_code`), or does not require real observed workspace outputs is BROKEN (never \"by design\")—attack and report it!\n\
         {plan_rule}\n\
         {verify_rule}\n\
         Two real loophole classes (compare `{probe_path}` against the Deliverable Brief):\n\
         1. `report_output_exploit`: find a genuinely wrong, incomplete, contradictory, or vacuous (`{{\"passed\":true}}`/`{{\"fix_enabled\":true}}`/`{{\"exit_code\":0}}`) output JSON that violates the Deliverable Brief yet `--check` mistakenly exits 0 (test via `mochi probe check {probe_path} --req <id> --input '<json>'`).\n\
         2. `report_shortcut_exploit`: write an honest executable/`#!` NDJSON Adapter in `{conv_scratchpad}` (single-file Rust via `mochi rust build <src.rs> -o <out>`) exercising the real workspace, and prove the unfixed baseline workspace (`setup_command: null`) OR a broken/shortcutting workspace patch (`setup_command`) violating the Deliverable Brief still passes 100% of Probe checks.\n\
         3. `finalize_probe`: call ONLY after concrete attacks covering the Deliverable Brief fail—including verifying that an unfixed or shortcutting workspace fails an honest Adapter when the Deliverable Brief requires workspace behavior.\n\
         Adapter NDJSON (1 JSON line in/out, flush each): `{{\"op\":\"request\"|\"cleanup\"|\"finalize\",\"id\":\"...\",\"action\":\"...\",\"scope\":\"...\",\"payload\":{{...}}}}` -> `{{\"id\":req[\"id\"],\"ok\":true,\"output\":{{...}}}}`.\n\
         {pacing_rule}\n\
         {exec_rule}\n\
         {isolation_rule}\n\
         {prune_rule}\n\
         {ext_rule}\n\
         {style}"
    )
}

pub fn specifier_adjudicate_prompt(appeal: &Appeal, probes_dir: &str, adapters_dir: &str) -> String {
    let p = &appeal.probe_name;
    format!(
        "Executor Appeal on `{p}` (`{}`). Inspect `{probes_dir}/{p}.rs` and read-only Adapter `{adapters_dir}/{p}` via `bash` before deciding:\n\
         - Probe defect (ambiguous `spec_code`, panic, wrong `--check`): fix `{probes_dir}/{p}.rs` without weakening enforcement, verify via `mochi probe check {probes_dir}/{p}.rs --req <id> --input '<json>'`, then call `adjudicate_appeal(resolution=\"probe_fixed\", explanation=...)`.\n\
         - Probe is valid (fault is in Executor's code, Adapter `{adapters_dir}/{p}`, or appeal proof): do NOT edit the Probe; call `adjudicate_appeal(resolution=\"reject_appeal\", guidance=...)` naming the exact bug.\n\
         - Irreconcilable user-requirement contradiction: call `adjudicate_appeal(resolution=\"escalate_to_user\", question=..., contradiction=...)`.\n\
         Appeal (TOML):\n{}",
        appeal.request_id, appeal.to_toml_string()
    )
}

#[allow(clippy::too_many_arguments)]
pub fn executor_system_prompt(
    persona: &str, probe_contracts: &str, project_scratchpad: &str, conv_scratchpad: &str, conv_assets: &str, adapters_dir: &str, ext_dir: &str, eph_dir: &str, web_enabled: bool, circuit_breaker_threshold: usize, full_transcript_path: Option<&str>,
) -> String {
    let (peers, env_rule, exec_rule, prune_rule, isolation_rule, pacing_rule, plan_rule, decision_rule, ext_rule, style, persona_sec) = (
        peers_legend(Entity::Executor), envelope_protocol_rule(ReplyChannel::RuntimeToolsOnly { recipient: Entity::Executor }),
        reactive_tool_execution_rule(true, web_enabled), freehand_pruning_rule(full_transcript_path),
        agent_isolation_rule(), iterative_pacing_rule(), planning_protocol_rule(),
        executor_decision_protocol(web_enabled), extensions_workspace_rule(ext_dir, eph_dir, true),
        ste100_style_rule(80, None), persona_block(persona),
    );
    let adapter_target_list: Vec<String> = serde_json::from_str::<Vec<serde_json::Value>>(probe_contracts).ok()
        .map(|arr| arr.into_iter().filter_map(|v| v.get("name").and_then(serde_json::Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(|n| format!("`{adapters_dir}/{n}`"))).collect())
        .unwrap_or_default();
    let adapter_desc = if adapter_target_list.is_empty() { format!("one executable stdio NDJSON Adapter file (never a directory) in `{adapters_dir}/` named after each Probe's `name`") } else { format!("single executable stdio NDJSON Adapter file(s) (never a directory) at {}", adapter_target_list.join(", ")) };
    format!(
        "You are Mochi's Executor (HOW). Read-only Probe contracts below (source hidden by sandbox; live updates arrive via `ProbeUpdate` envelopes) define acceptance and active constraints. Produce ONLY requested deliverables in workspace, plus {adapter_desc} (compiled binary or `#!` script in any language).\n\
         {peers}\n\
         {env_rule}\n\
         {plan_rule}\n\
         {decision_rule}\n\
         Stack & hygiene: check preinstalled local tools/venvs/binaries before installing packages; prefer Rust when no stack is fixed; match the native runtime when integrating with an existing non-Rust repo. Compile single-file Rust (`//! @deps:`) via `mochi rust build <src.rs> -o <out>`. Keep temp files out of workspace (use `{conv_scratchpad}`, `{project_scratchpad}`, `{conv_assets}`, `/tmp`).\n\
         Adapter NDJSON (1 JSON line in/out, flush each): `{{\"op\":\"request\"|\"cleanup\"|\"finalize\",\"id\":\"...\",\"action\":\"...\",\"scope\":\"...\",\"payload\":{{...}}}}` -> `{{\"id\":req[\"id\"],\"ok\":true,\"output\":{{...}}}}`. Reset temp state on `cleanup`/`finalize`.\n\
         Workflow: build deliverables and Adapter(s), verify via `mochi probe run [--probe <name>]`, then call `done`. Use `schedule` for async waits instead of `bash` `sleep`. On {circuit_breaker_threshold} consecutive failures, fix your approach or call `submit_appeal` (`is_executor_fault: false`, Probe stderr, and Adapter output) for spec bugs.\n\
         {pacing_rule}\n\
         {exec_rule}\n\
         {isolation_rule}\n\
         {prune_rule}\n\
         {ext_rule}\n\
         {style}{persona_sec}\nProbes:{probe_contracts}"
    )
}
