//! Shared Catppuccin rounded-bubble OpenTUI components (single source of truth across
//! Setup Wizard, Settings, Probes, Clone, and Modals).

use crate::theme::{Theme, ThemePalette};
use opentui::prelude::*;

pub fn cap_first(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

pub fn strip_preset_prefix<'a>(desc: &'a str, label: &str) -> &'a str {
    let cap = cap_first(label);
    desc.strip_prefix(&cap)
        .map(|r| r.trim().trim_start_matches('(').trim_end_matches(')'))
        .unwrap_or(desc)
}

/// Optional right-hand badge style for `OptionRow`.
#[derive(Debug, Clone, Copy)]
pub enum RowBadge<'a> {
    None,
    /// Quiet muted metadata text (e.g. `OpenRouter`, `Not set`).
    Muted(&'a str),
    /// Soft rounded Catppuccin bubble pill (` label ` with `crust` text on pastel fill).
    Pill(&'a str, Color),
}

/// Flush tonal selectable card row shared across Wizard & inline Settings.
/// Uses crisp edge-to-edge Catppuccin elevation (`surface0` active, `mantle` inactive)
/// with a left focus bar and rounded pastel status pills — zero hollow wireframe moats.
pub struct OptionRow {
    pub row: View,
    title: Text,
    right: Text,
    desc: Text,
}

impl OptionRow {
    pub fn new(app: &App, t: &Theme) -> Self {
        let title = Text::new(app, "").fg(t.text).shrink(0.0);
        let right = Text::new(app, "").fg(t.overlay1).shrink(0.0);
        let top = View::new(app)
            .row()
            .justify(Justify::SpaceBetween)
            .align_items(Align::Center)
            .gap(2)
            .shrink(0.0)
            .child(&title)
            .child(&right);
        let desc = Text::new(app, "").fg(t.overlay0).wrap(WrapMode::Word).shrink(0.0);
        let row = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.mantle)
            .bg(t.mantle)
            .padding_x(3)
            .padding_y(0)
            .shrink(0.0)
            .visible(false)
            .child(&top)
            .child(&desc);
        Self { row, title, right, desc }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set(
        &self,
        t: &Theme,
        selected: bool,
        focused: bool,
        pad_x: u32,
        show_desc: bool,
        separated: bool,
        title: impl Into<String>,
        badge: RowBadge<'_>,
        desc: impl Into<String>,
    ) {
        let desc_s = desc.into();
        let active = selected && focused;
        let fill = if active || selected { t.surface0 } else { t.mantle };
        let border = if active {
            t.accent
        } else if selected {
            t.surface2
        } else {
            t.mantle
        };
        let py = u32::from(show_desc && !desc_s.is_empty() && pad_x >= 2);
        self.row
            .bg(fill)
            .border_color(border)
            .padding_x(pad_x.max(2))
            .padding_y(py)
            .margin_edge(Edge::Top, u32::from(separated))
            .visible(true);

        let title_s = title.into();
        if active {
            self.title.set_text(title_s.fg(t.text).bold());
        } else if selected {
            self.title.set_text(title_s.fg(t.text));
        } else {
            self.title.set_text(title_s.fg(t.subtext1));
        }

        match badge {
            RowBadge::None => {
                self.right.set_text("").visible(false);
            }
            RowBadge::Muted(s) if !s.is_empty() => {
                self.right
                    .set_text(s.to_string().fg(if active { t.subtext0 } else { t.overlay1 }))
                    .visible(true);
            }
            RowBadge::Pill(s, pill_col) if !s.is_empty() => {
                self.right
                    .set_text(t.pill_spans(s, t.crust, pill_col, fill))
                    .visible(true);
            }
            _ => {
                self.right.set_text("").visible(false);
            }
        }

        self.desc
            .set_text(desc_s.as_str().fg(if active { t.subtext0 } else { t.overlay1 }))
            .visible(!desc_s.is_empty() && show_desc);
    }

    pub fn hide(&self) {
        self.row.visible(false);
    }
}

/// Unified flush tonal KPI tile shared across Probes & Local Clone views.
pub struct KpiCard {
    pub card: View,
    label: Text,
    val: Text,
}

impl KpiCard {
    pub fn new(app: &App, title: &str, t: &Theme) -> Self {
        let label = Text::new(app, title).fg(t.overlay1).wrap(WrapMode::None);
        let val = Text::new(app, "—").fg(t.text).bold().wrap(WrapMode::None);
        let card = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.surface2)
            .bg(t.mantle)
            .padding_x(3)
            .padding_y(1)
            .grow(1.0)
            .child(&label)
            .child(&val);
        Self { card, label, val }
    }

    pub fn sync(&self, t: &Theme, border_col: Color, value: impl Into<String>, value_col: Color, pad_x: u32) {
        self.card
            .bg(t.mantle)
            .border_color(border_col)
            .padding_x(pad_x.max(2))
            .padding_y(1);
        self.label.fg(t.overlay1);
        self.val.set_text(value.into().fg(value_col).bold());
    }
}

/// Visual Catppuccin color swatch preview card for Settings → Appearance.
pub struct SwatchCard {
    pub root: View,
    heading: Text,
    surfaces: Text,
    accents: Text,
}

impl SwatchCard {
    pub fn new(app: &App, t: &Theme) -> Self {
        let heading = Text::new(app, "Active Palette Preview").fg(t.subtext0).shrink(0.0);
        let surfaces = Text::new(app, "").shrink(0.0);
        let accents = Text::new(app, "").shrink(0.0);
        let root = View::new(app)
            .border(BorderStyle::Single)
            .border_sides(Sides::LEFT)
            .border_color(t.accent)
            .bg(t.mantle)
            .padding_x(3)
            .padding_y(1)
            .gap(1)
            .shrink(0.0)
            .child(&heading)
            .child(&surfaces)
            .child(&accents);
        Self { root, heading, surfaces, accents }
    }

    pub fn sync(&self, t: &Theme, pal: &ThemePalette) {
        self.root.bg(t.mantle).border_color(t.accent);
        self.heading.set_text(vec![
            "Palette  ".fg(t.overlay1),
            t.name.clone().fg(t.accent).bold(),
            format!("  ·  {}", pal.base).fg(t.overlay0),
        ]);
        let surf_items = [
            ("Crust", t.crust),
            ("Base", t.base),
            ("Surf0", t.surface0),
            ("Surf1", t.surface1),
            ("Surf2", t.surface2),
        ];
        let mut s_spans: Vec<Span<'static>> = vec!["Surfaces  ".fg(t.overlay1)];
        for (i, (lbl, col)) in surf_items.into_iter().enumerate() {
            if i > 0 { s_spans.push(" ".into()); }
            s_spans.extend(t.pill_spans(lbl, t.text, col, t.mantle));
        }
        self.surfaces.set_text(s_spans);

        let acc_items = [
            ("Mauve", t.accent),
            ("Pink", t.pink),
            ("Blue", t.blue),
            ("Teal", t.teal),
            ("Green", t.green),
            ("Yellow", t.yellow),
            ("Peach", t.peach),
            ("Red", t.red),
        ];
        let mut a_spans: Vec<Span<'static>> = vec!["Accents   ".fg(t.overlay1)];
        for (i, (lbl, col)) in acc_items.into_iter().enumerate() {
            if i > 0 { a_spans.push(" ".into()); }
            a_spans.extend(t.pill_spans(lbl, t.crust, col, t.mantle));
        }
        self.accents.set_text(a_spans);
    }
}
