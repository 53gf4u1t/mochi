use anyhow::Result;
use opentui::input::KeyCode;
use mochi::archive::{
    DEFAULT_COLD_AGE_SECS, ZSTD_ARCHIVE_LEVEL, archive_conversation_dir, conversation_archive_path,
    is_conversation_archived, read_archived_conversation_meta, sweep_cold_conversations,
    unpack_conversation_archive,
};
use mochi::clone_trainer::CloneTunePreset;
use mochi::config::{DEFAULT_DECIDER_MODEL, DeciderKind, UserSettings};
use mochi::models_cache::ModelOption;
use mochi::session::SessionStore;
use mochi::setup_wizard::{SetupWizardState, WizardAction, WizardStep, handle_wizard_key};
use std::fs::{self, File};
use std::time::{SystemTime, UNIX_EPOCH};
use tempfile::tempdir;

#[test]
fn cold_conversations_archive_to_tar_zst_and_transparently_unpack_on_demand() -> Result<()> {
    let dir = tempdir()?;
    let data_dir = dir.path().join("data");
    let ws = dir.path().join("workspace");
    fs::create_dir_all(&ws)?;
    let store = SessionStore::new(data_dir.clone());
    let proj = store.ensure_project(&ws)?;

    let cold = store.create_conversation(&proj.id, Some("Old Design Sprint"))?;
    let active = store.create_conversation(&proj.id, Some("Active Sprint"))?;

    // Populate nested transcripts, probes, and ledger in cold conversation (repetitive JSONL compresses strongly).
    let specifier_path = store.specifier_transcript_path(&proj.id, &cold.id);
    let hardener_path = store.hardener_transcript_path(&proj.id, &cold.id, "layout");
    let probe_dir = store.conv_probes_dir(&proj.id, &cold.id).join("layout");
    fs::create_dir_all(probe_dir.join("public"))?;
    let probe_path = probe_dir.join("probe.rs");
    let big_jsonl = "{\"type\":\"message\",\"role\":\"user\",\"content\":\"Linear minimalist habit tracker with crisp clicks\"}\n".repeat(120);
    fs::write(&specifier_path, &big_jsonl)?;
    fs::write(&hardener_path, &big_jsonl)?;
    fs::write(&probe_path, "//! @id: layout\nfn main() {}\n")?;
    fs::write(probe_dir.join("public/c1.json"), r#"{"action":"run","payload":{},"expected":{"ok":true}}"#)?;

    // Simulate 10 days later (cold is untouched for > 7 days; active is currently open and skipped).
    let now_secs = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let future_now = now_secs + DEFAULT_COLD_AGE_SECS + 3 * 24 * 3600;
    let rep = sweep_cold_conversations(&data_dir, Some(&proj.id), Some(&active.id), DEFAULT_COLD_AGE_SECS, Some(future_now))?;
    assert_eq!(rep.archived, 1);
    assert_eq!(rep.skipped_active, 1);
    assert!(rep.bytes_after > 0 && rep.bytes_after < rep.bytes_before / 5, "expected >5x zstd compression: {rep:?}");

    // Cold folder is replaced by `.tar.zst`, while active folder remains untouched.
    assert!(is_conversation_archived(&store, &proj.id, &cold.id));
    assert!(!store.conversation_dir(&proj.id, &cold.id).exists());
    assert!(store.conversation_dir(&proj.id, &active.id).is_dir());

    // Listing conversations sees BOTH without unpacking the archived folder!
    let listed = store.list_conversations(&proj.id)?;
    assert_eq!(listed.len(), 2);
    assert!(listed.iter().any(|c| c.id == cold.id && c.title == "Old Design Sprint"));
    assert!(is_conversation_archived(&store, &proj.id, &cold.id), "list_conversations must NOT unpack archives");

    // Metadata peek works directly on the archive.
    let peeked = read_archived_conversation_meta(&conversation_archive_path(&store, &proj.id, &cold.id))?;
    assert_eq!(peeked.id, cold.id);

    // Switching to the archived conversation transparently decompresses it byte-for-byte & removes .tar.zst!
    let switched = store.switch_conversation(&proj.id, "Old Design Sprint")?;
    assert_eq!(switched.id, cold.id);
    assert!(!is_conversation_archived(&store, &proj.id, &cold.id));
    assert!(!conversation_archive_path(&store, &proj.id, &cold.id).exists());
    assert_eq!(fs::read_to_string(&specifier_path)?, big_jsonl);
    assert_eq!(fs::read_to_string(&hardener_path)?, big_jsonl);
    assert_eq!(fs::read_to_string(&probe_path)?, "//! @id: layout\nfn main() {}\n");

    // Deleting an archived conversation removes the .tar.zst cleanly.
    let arc_path = conversation_archive_path(&store, &proj.id, &cold.id);
    archive_conversation_dir(&store.conversation_dir(&proj.id, &cold.id), &arc_path, ZSTD_ARCHIVE_LEVEL)?;
    assert!(arc_path.is_file());
    store.delete_conversation(&proj.id, &cold.id)?;
    assert!(!arc_path.exists());
    assert_eq!(store.list_conversations(&proj.id)?.len(), 1);
    Ok(())
}

#[test]
fn archive_unpack_rejects_path_traversal() -> Result<()> {
    use std::io::Write;
    let dir = tempdir()?;
    let evil_arc = dir.path().join("evil.tar.zst");
    {
        // Craft a raw 512-byte tar header with `../escape.txt` to exercise Zip-Slip protection on unpack.
        let mut hdr = [0u8; 512];
        let name = b"../escape.txt";
        hdr[..name.len()].copy_from_slice(name);
        hdr[100..107].copy_from_slice(b"0000644");
        hdr[124..135].copy_from_slice(b"00000000005");
        hdr[136..147].copy_from_slice(b"00000000000");
        hdr[148..156].fill(b' ');
        hdr[156] = b'0';
        let cksum: u32 = hdr.iter().map(|&b| b as u32).sum();
        let ck_str = format!("{cksum:06o}\0 ");
        hdr[148..156].copy_from_slice(ck_str.as_bytes());

        let mut payload = [0u8; 512];
        payload[..5].copy_from_slice(b"pwned");
        let f = File::create(&evil_arc)?;
        let mut enc = zstd::stream::Encoder::new(f, 3)?;
        enc.write_all(&hdr)?;
        enc.write_all(&payload)?;
        enc.write_all(&[0u8; 1024])?;
        enc.finish()?;
    }
    let dst = dir.path().join("unpacked");
    let err = unpack_conversation_archive(&evil_arc, &dst).unwrap_err();
    assert!(err.to_string().contains("unsafe path"), "unexpected error: {err}");
    assert!(!dir.path().join("escape.txt").exists());
    Ok(())
}

#[test]
fn setup_wizard_stepper_searchable_models_decider_mode_and_persistence() -> Result<()> {
    let dir = tempdir()?;
    let cfg_path = dir.path().join("config.json");
    let data_dir = dir.path().join("data");
    let defaults = UserSettings::default();
    assert_eq!(defaults.decider_model, DEFAULT_DECIDER_MODEL);
    assert_eq!(defaults.decider_kind, DeciderKind::Decision);

    let mut w = SetupWizardState::from_settings(&defaults, cfg_path.clone(), data_dir, true);
    let mut log = Vec::new();
    assert_eq!(w.step, WizardStep::ProviderKey);

    // Step 1: Drill into OpenRouter -> "Set or update API key" -> type key -> Enter saves cleanly!
    w.provider_cursor = 1; // OpenRouter
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter);
    assert_eq!(w.editing_provider, "openrouter");
    assert_eq!(w.provider_view, mochi::setup_wizard::ProviderSubView::Configure);
    // First action on OpenRouter is EditKey
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter);
    assert!(w.is_editing_key());
    handle_wizard_key(&mut w, &mut log, KeyCode::Escape);
    assert!(!w.is_editing_key());
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter);
    for c in "sk-or-v1-testkey123456".chars() {
        assert_eq!(handle_wizard_key(&mut w, &mut log, KeyCode::Char(c)), WizardAction::None);
    }
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter);
    assert_eq!(w.provider_view, mochi::setup_wizard::ProviderSubView::List);
    // Right arrow advances cleanly from Providers to Profiles (no redundant fake navigation row!)
    handle_wizard_key(&mut w, &mut log, KeyCode::Right);
    assert_eq!(w.step, WizardStep::Profiles);
    assert_eq!(w.profile_view, mochi::setup_wizard::ProfileSubView::List);
    // Default profile is seeded automatically (providers are distinct from profiles!)
    assert_eq!(w.picker.profiles.len(), 1);
    assert_eq!(w.picker.profiles[0].0, "default");

    // Step 2a: Create a second profile ("fast-free"), rename it to "coding", edit its models without mutating "default"
    handle_wizard_key(&mut w, &mut log, KeyCode::Down); // "+ Create new profile"
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter);
    assert_eq!(w.profile_view, mochi::setup_wizard::ProfileSubView::Create);
    for c in "fast-free".chars() { handle_wizard_key(&mut w, &mut log, KeyCode::Char(c)); }
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter);
    assert_eq!(w.profile_view, mochi::setup_wizard::ProfileSubView::Configure);
    assert_eq!(w.editing_profile, "fast-free");
    assert_eq!(w.picker.profiles.len(), 2);

    // Rename "fast-free" -> "coding" (actions for inactive profile: [SetActive, EditModels, Rename, Delete])
    handle_wizard_key(&mut w, &mut log, KeyCode::Down); // EditModels
    handle_wizard_key(&mut w, &mut log, KeyCode::Down); // Rename
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter);
    assert_eq!(w.profile_view, mochi::setup_wizard::ProfileSubView::Rename);
    for _ in 0.."fast-free".len() { handle_wizard_key(&mut w, &mut log, KeyCode::Backspace); }
    for c in "coding".chars() { handle_wizard_key(&mut w, &mut log, KeyCode::Char(c)); }
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter);
    assert_eq!(w.editing_profile, "coding");
    assert_eq!(w.profile_view, mochi::setup_wizard::ProfileSubView::Configure);

    // Set "coding" as active profile (index 0: SetActive)
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter);
    assert_eq!(w.active_profile_name(), "coding");

    // Now open "Change models" (index 0 for active profile!)
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter);
    assert_eq!(w.profile_view, mochi::setup_wizard::ProfileSubView::EditModels);

    // Step 2b: Live catalog + direct-typing model filter + inline Decider toggle row
    w.apply_live_catalog(vec![
        ModelOption { id: "perplexity/pplx-decider-v1.3:free".into(), name: "PPLX Decider v1.3".into(), provider: "openrouter".into(), context_label: "S1".into(), free: true },
        ModelOption { id: "anthropic/claude-sonnet-4".into(), name: "Claude Sonnet 4".into(), provider: "openrouter".into(), context_label: "200K".into(), free: false },
        ModelOption { id: "openai/gpt-4.1".into(), name: "GPT-4.1".into(), provider: "openrouter".into(), context_label: "1M".into(), free: false },
    ]);
    assert!(w.picker.catalog_live);
    for c in "claude".chars() { handle_wizard_key(&mut w, &mut log, KeyCode::Char(c)); }
    assert_eq!(w.picker.filtered_models().len(), 1);
    assert_eq!(w.picker.filtered_models()[0].id, "anthropic/claude-sonnet-4");
    // Assign Specifier -> stores explicit `provider:model`, advances to role 1 (Hardener) and clears search
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter);
    assert_eq!(w.picker.models[0], "openrouter:anthropic/claude-sonnet-4");
    assert_eq!(w.picker.role.index(), 1);
    assert!(w.picker.search.is_empty());

    // Tab advances role tabs, Shift+Tab (BackTab) moves to previous role tab (never jumps steps!)
    handle_wizard_key(&mut w, &mut log, KeyCode::Tab);
    handle_wizard_key(&mut w, &mut log, KeyCode::Tab);
    assert_eq!(w.picker.role.index(), 3);
    handle_wizard_key(&mut w, &mut log, KeyCode::BackTab);
    assert_eq!(w.picker.role.index(), 2);
    assert_eq!(w.step, WizardStep::Profiles);
    handle_wizard_key(&mut w, &mut log, KeyCode::Tab);
    assert_eq!(w.picker.role.index(), 3);
    assert_eq!(w.picker.decider_row_offset(), 1);
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter);
    assert_eq!(w.picker.decider_kind, DeciderKind::Llm);

    // Esc leaves EditModels -> Configure, Esc again -> List, Right -> Search
    handle_wizard_key(&mut w, &mut log, KeyCode::Escape);
    assert_eq!(w.profile_view, mochi::setup_wizard::ProfileSubView::Configure);
    handle_wizard_key(&mut w, &mut log, KeyCode::Escape);
    assert_eq!(w.profile_view, mochi::setup_wizard::ProfileSubView::List);
    handle_wizard_key(&mut w, &mut log, KeyCode::Right);
    assert_eq!(w.step, WizardStep::Search);

    // Step 3 (Search): configure TinyFish API key, toggle Firecrawl keyless ON, & verify RustXNG stays opt-in (off by default)
    assert!(!w.rustxng_enabled);
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter); // open TinyFish Configure
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter); // open Set API key
    for ch in "tf_test_key_987654".chars() { handle_wizard_key(&mut w, &mut log, KeyCode::Char(ch)); }
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter); // save TinyFish key
    assert_eq!(w.search_view, mochi::setup_wizard::ProviderSubView::List);
    handle_wizard_key(&mut w, &mut log, KeyCode::Down); // select Firecrawl
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter); // open Firecrawl Configure
    handle_wizard_key(&mut w, &mut log, KeyCode::Down); // select Enable Firecrawl (keyless)
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter); // toggle keyless Firecrawl ON
    assert!(w.is_firecrawl_active());
    handle_wizard_key(&mut w, &mut log, KeyCode::Escape); // back to Search list
    handle_wizard_key(&mut w, &mut log, KeyCode::Right);
    assert_eq!(w.step, WizardStep::Extensions);
    // Step 4 (Extensions): all shared discovery defaults OFF; auto_evolve & confirm_new_mcps default ON.
    assert!(!w.extensions.sync_user_agents_skills && !w.extensions.sync_project_shared_skills);
    assert!(w.extensions.auto_evolve && w.extensions.confirm_new_mcps);
    handle_wizard_key(&mut w, &mut log, KeyCode::Right);
    assert_eq!(w.step, WizardStep::CloneTune);

    // Step 5 (CloneTune): Up/Down moves cursor, Enter selects & saves without jumping steps; Right advances to Install
    handle_wizard_key(&mut w, &mut log, KeyCode::Down);
    assert_eq!(w.clone_preset, CloneTunePreset::Feather);
    handle_wizard_key(&mut w, &mut log, KeyCode::Enter);
    assert_eq!(w.clone_preset, CloneTunePreset::Balanced);
    assert_eq!(w.step, WizardStep::CloneTune);
    handle_wizard_key(&mut w, &mut log, KeyCode::Right);
    assert_eq!(w.step, WizardStep::Install);

    // Step 5: Left/Right navigates steps cleanly without redundant Skip/Continue rows
    handle_wizard_key(&mut w, &mut log, KeyCode::Left);
    assert_eq!(w.step, WizardStep::CloneTune);
    handle_wizard_key(&mut w, &mut log, KeyCode::Right);
    assert_eq!(w.step, WizardStep::Install);
    handle_wizard_key(&mut w, &mut log, KeyCode::Right);
    assert_eq!(w.step, WizardStep::Summary);
    assert_eq!(handle_wizard_key(&mut w, &mut log, KeyCode::Enter), WizardAction::Launch);
    assert!(!w.active);

    // Verify everything persisted cleanly to config.json!
    let saved = UserSettings::load_from(&cfg_path)?;
    assert_eq!(saved.auth.api_key("openrouter").as_deref(), Some("sk-or-v1-testkey123456"));
    assert_eq!(saved.tinyfish_api_key.as_deref(), Some("tf_test_key_987654"));
    assert!(saved.tinyfish_enabled && saved.is_firecrawl_active() && !saved.rustxng_enabled);
    assert_eq!(saved.specifier_model, "openrouter:anthropic/claude-sonnet-4");
    assert_eq!(saved.decider_kind, DeciderKind::Llm);
    assert_eq!(saved.clone_tune.preset, CloneTunePreset::Balanced);
    Ok(())
}
