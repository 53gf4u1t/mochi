use crate::ledger::{LivingLedger, RequirementStatus};
use crate::theme::Theme;
use crate::tui_state::PipelinePhase;
use crate::tui_workspace_tree::truncate_chars;
use opentui::prelude::*;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

const SPINNER: [&str; 8] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧"];

struct TodoRowWidget {
    card: View,
    top_left: Text,
    top_right: Text,
    summary: Text,
}

type ProbeJumpCb = Rc<RefCell<Option<Box<dyn Fn(usize)>>>>;

/// High-level right-hand "Probes Todo List" progress rail for the Chat view.
/// Mirrors `AppState.ledger` + `pipeline_phase` in glanceable density; clicking or pressing Enter
/// opens that exact Probe in the detailed `Probes` tab.
pub struct ProgressRail {
    app: App,
    pub root: View,
    hdr_pill: Text,
    done_pill: Text,
    stage_line: Text,
    bar_line: Text,
    scroll: ScrollBox,
    rows: RefCell<Vec<TodoRowWidget>>,
    empty_hint: Text,
    footer: Text,
    on_jump: ProbeJumpCb,
}

impl ProgressRail {
    pub fn new(app: &App, t: &Theme) -> Self {
        let hdr_pill = Text::new(app, t.pill_spans("Progress", t.crust, t.teal, t.mantle)).shrink(0.0);
        let done_pill = Text::new(app, "").shrink(0.0);
        let hdr = View::new(app)
            .row()
            .justify(Justify::SpaceBetween)
            .align_items(Align::Center)
            .gap(1)
            .shrink(0.0)
            .child(&hdr_pill)
            .child(&done_pill);

        let stage_line = Text::new(app, "").shrink(0.0);
        let bar_line = Text::new(app, "").shrink(0.0);
        let meta = View::new(app)
            .gap(0)
            .shrink(0.0)
            .child(&stage_line)
            .child(&bar_line);

        let scroll = ScrollBox::new(app)
            .scrollbars(true)
            .scrollbar_colors(t.surface2, t.mantle)
            .content_gap(1)
            .grow(1.0);
        let empty_hint = Text::new(
            app,
            "No active Probes yet.\nAsk Mochi to build or fix something — live task progress appears here.",
        )
        .fg(t.overlay1)
        .wrap(WrapMode::Word)
        .grow(1.0)
        .visible(false);
        let footer = Text::new(app, "enter inspect in Probes ↗")
            .fg(t.overlay1)
            .shrink(0.0);

        let root = View::new(app)
            .width(34)
            .shrink(0.0)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.surface1)
            .bg(t.mantle)
            .padding_x(2)
            .padding_y(1)
            .gap(1)
            .child(&hdr)
            .child(&meta)
            .child(&scroll)
            .child(&empty_hint)
            .child(&footer);

        Self {
            app: app.clone(),
            root,
            hdr_pill,
            done_pill,
            stage_line,
            bar_line,
            scroll,
            rows: RefCell::new(Vec::new()),
            empty_hint,
            footer,
            on_jump: Rc::new(RefCell::new(None)),
        }
    }

    pub fn on_probe_jump(&self, f: impl Fn(usize) + 'static) {
        *self.on_jump.borrow_mut() = Some(Box::new(f));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sync(
        &self,
        ledger: &LivingLedger,
        probe_stages: &BTreeMap<String, String>,
        phase: &PipelinePhase,
        elapsed_secs: Option<u64>,
        spinner_tick: usize,
        cursor: usize,
        focused: bool,
        t: &Theme,
    ) {
        self.root
            .bg(t.mantle)
            .border_color(if focused { t.accent } else { t.surface1 });
        self.hdr_pill
            .set_text(t.pill_spans("Progress", t.crust, if focused { t.accent } else { t.teal }, t.mantle));

        let total = ledger.requirements.len();
        let passed = ledger
            .requirements
            .iter()
            .filter(|r| r.status == RequirementStatus::Pass)
            .count();
        let done_col = if total > 0 && passed == total {
            t.green
        } else if total > 0 {
            t.blue
        } else {
            t.surface0
        };
        let done_fg = if total > 0 { t.crust } else { t.subtext1 };
        self.done_pill.set_text(t.pill_spans(
            format!("{passed}/{total} done"),
            done_fg,
            done_col,
            t.mantle,
        ));

        let show_stage = phase.is_active() || (total > 0 && passed == total);
        self.stage_line.visible(show_stage);
        if show_stage {
            let stage_col = match phase {
                PipelinePhase::Idle => t.green,
                PipelinePhase::WaitingPermission { .. } => t.red,
                PipelinePhase::WaitingEscalation { .. } => t.peach,
                PipelinePhase::HardeningProbes { .. } => t.peach,
                PipelinePhase::PlanningProbes => t.lavender,
                _ => t.teal,
            };
            let stage_lbl = if matches!(phase, PipelinePhase::Idle) {
                "Verified".into()
            } else {
                phase.short_label()
            };
            let mut st_sp = t.pill_spans(stage_lbl, t.crust, stage_col, t.mantle);
            if phase.is_active() {
                let spin = SPINNER[spinner_tick % SPINNER.len()];
                st_sp.push(format!("  {spin}").fg(t.teal).bold());
                if let Some(secs) = elapsed_secs {
                    let dur = if secs >= 60 {
                        format!(" {}m {:02}s", secs / 60, secs % 60)
                    } else {
                        format!(" {secs}s")
                    };
                    st_sp.push(dur.fg(t.overlay1));
                }
            }
            self.stage_line.set_text(st_sp);
        }

        // Full-width horizontal progress bar spanning the entire inner rail width (34 - 1 border - 4 pad = 29).
        let pct = (passed * 100).checked_div(total).unwrap_or(0);
        let pct_label = format!("  {pct}%");
        let bar_w = 29usize.saturating_sub(pct_label.len()).max(8);
        let filled = (passed * bar_w).checked_div(total).unwrap_or(0);
        let bar_col = if total > 0 && passed == total { t.green } else { t.teal };
        self.bar_line.set_text(vec![
            "━".repeat(filled).fg(bar_col),
            "░".repeat(bar_w.saturating_sub(filled)).fg(t.surface1),
            pct_label.fg(t.subtext0),
        ]);

        self.footer.fg(t.overlay1);

        if total == 0 {
            self.scroll.visible(false);
            self.empty_hint.visible(true).fg(t.overlay1);
            return;
        }
        self.empty_hint.visible(false);
        self.scroll.visible(true).scrollbar_colors(t.surface2, t.mantle);

        let mut pool = self.rows.borrow_mut();
        if pool.len() != total {
            self.scroll.clear();
            pool.clear();
            for idx in 0..total {
                let top_left = Text::new(&self.app, "").wrap(WrapMode::None).shrink(0.0);
                let top_right = Text::new(&self.app, "").wrap(WrapMode::None).shrink(0.0);
                let top = View::new(&self.app)
                    .row()
                    .justify(Justify::SpaceBetween)
                    .align_items(Align::Center)
                    .gap(1)
                    .child(&top_left)
                    .child(&top_right);
                let summary = Text::new(&self.app, "").wrap(WrapMode::None).shrink(0.0);
                let card = View::new(&self.app)
                    .border(BorderStyle::Single)
                    .border_sides(Sides::LEFT)
                    .border_color(t.surface1)
                    .bg(t.base)
                    .padding_x(1)
                    .padding_y(0)
                    .gap(0)
                    .shrink(0.0)
                    .child(&top)
                    .child(&summary);
                let cb = Rc::clone(&self.on_jump);
                card.on_click(move |_, _| {
                    if let Some(f) = cb.borrow().as_ref() {
                        f(idx);
                    }
                });
                self.scroll.add(&card);
                pool.push(TodoRowWidget {
                    card,
                    top_left,
                    top_right,
                    summary,
                });
            }
        }

        let sel = cursor.min(total.saturating_sub(1));
        let spin = SPINNER[spinner_tick % SPINNER.len()];
        for (idx, (row, req)) in pool.iter().zip(ledger.requirements.iter()).enumerate() {
            let is_sel = focused && idx == sel;
            let row_bg = if is_sel { t.surface0 } else { t.base };
            let stage_txt = req
                .probe_name
                .as_deref()
                .and_then(|p| probe_stages.get(p))
                .map(String::as_str)
                .unwrap_or("");
            let is_hardening = stage_txt.to_ascii_lowercase().contains("harden")
                || stage_txt.to_ascii_lowercase().contains("exploit");
            let is_running = stage_txt.to_ascii_lowercase().contains("run")
                || stage_txt.to_ascii_lowercase().contains("build")
                || (req.status == RequirementStatus::Pending && phase.is_active());

            let (glyph, gcol, plbl, pfg, pbg, border_col) = match req.status {
                RequirementStatus::Pass => ("✓ ", t.green, "Pass", t.crust, t.green, t.green),
                RequirementStatus::Fail => ("✗ ", t.red, "Fail", t.crust, t.red, t.red),
                RequirementStatus::Appeal => ("! ", t.peach, "Appeal", t.crust, t.peach, t.peach),
                RequirementStatus::Escalated => ("! ", t.yellow, "Esc", t.crust, t.yellow, t.yellow),
                RequirementStatus::Pending if is_hardening => {
                    ("◆ ", t.peach, "Hard", t.crust, t.peach, t.peach)
                }
                RequirementStatus::Pending if is_running => {
                    (spin, t.teal, "Run", t.crust, t.teal, t.teal)
                }
                RequirementStatus::Pending => ("○ ", t.overlay1, "Wait", t.subtext1, t.surface1, t.surface1),
            };
            row.card
                .bg(row_bg)
                .border_color(if is_sel { t.accent } else { border_col });

            let name = req.probe_name.as_deref().unwrap_or(&req.id);
            let name_sp = if is_sel {
                truncate_chars(name, 16).fg(t.text).bold()
            } else {
                truncate_chars(name, 16).fg(t.subtext1)
            };
            let prefix = if glyph == spin {
                format!("{spin} ")
            } else {
                glyph.to_string()
            };
            row.top_left.set_text(vec![prefix.fg(gcol).bold(), name_sp]);
            row.top_right
                .set_text(t.pill_spans(plbl, pfg, pbg, row_bg));
            row.summary
                .set_text(format!("  {}", truncate_chars(&req.summary, 24)).fg(t.overlay1));
        }
        if focused {
            let target_y = (sel * 3).saturating_sub(3) as f64;
            self.scroll.scroll_to(0.0, target_y);
        }
    }
}
