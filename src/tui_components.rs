//! Shared Catppuccin rounded-bubble OpenTUI components (single source of truth across
//! Setup Wizard, Settings, Probes, Clone, and Modals).

use crate::theme::{Theme, ThemePalette};
use opentui::prelude::*;
use opentui::widget::MacOsScroll;
use std::cell::RefCell;
use std::rc::Rc;

pub const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

pub fn cap_first(s: &str) -> String {
    let mut c = s.chars();
    c.next().map_or_else(String::new, |f| f.to_uppercase().collect::<String>() + c.as_str())
}

pub fn strip_preset_prefix<'a>(desc: &'a str, label: &str) -> &'a str {
    let cap = cap_first(label);
    desc.strip_prefix(&cap).map(|r| r.trim().trim_start_matches('(').trim_end_matches(')')).unwrap_or(desc)
}

pub fn left_card(app: &App, border: Color, bg: Option<Color>, px: u32, py: u32) -> View {
    let v = View::new(app).border(BorderStyle::Single).border_sides(Sides::LEFT)
        .border_color(border).padding_x(px).padding_y(py);
    if let Some(c) = bg { v.bg(c); }
    v
}

pub fn space_row(app: &App, gap: u32) -> View {
    View::new(app).row().justify(Justify::SpaceBetween).align_items(Align::Center).gap(gap)
}

pub fn mac_scroll(app: &App, thumb: Color, track: Color) -> ScrollBox {
    ScrollBox::new(app).scroll_acceleration(MacOsScroll::default()).scrollbars(true).scrollbar_colors(thumb, track)
}

pub fn card_input(app: &App, ph: &str) -> Input {
    Input::new(app).placeholder(ph).bind("ctrl+v", EditorAction::Paste)
}

pub fn pill_text(app: &App, t: &Theme, lbl: &str, fg: Color, bg: Color, canvas: Color) -> Text {
    Text::new(app, t.pill_spans(lbl, fg, bg, canvas)).shrink(0.0)
}

/// Pooled clickable 2-column row used by Command Palette, Probes Ledger, and Extensions list.
pub struct ClickRow { pub row: View, pub left: Text, pub right: Text }
pub type RowClickCb = Rc<RefCell<Option<Box<dyn Fn(usize)>>>>;

pub fn ensure_click_rows(app: &App, scroll: &ScrollBox, pool: &mut Vec<ClickRow>, total: usize, bg: Color, cb: &RowClickCb) {
    if pool.len() == total { return; }
    scroll.clear();
    pool.clear();
    for idx in 0..total {
        let (left, right) = (Text::new(app, "").wrap(WrapMode::None).shrink(0.0), Text::new(app, "").wrap(WrapMode::None).shrink(0.0));
        let row = left_card(app, bg, Some(bg), 2, 0).row().justify(Justify::SpaceBetween)
            .align_items(Align::Center).gap(2).height(1).shrink(0.0).child(&left).child(&right);
        let cb2 = Rc::clone(cb);
        row.on_mouse(move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) && let Some(f) = cb2.borrow().as_ref() { f(idx); }
        });
        scroll.add(&row);
        pool.push(ClickRow { row, left, right });
    }
}

/// Optional right-hand badge style for `OptionRow`.
#[derive(Debug, Clone, Copy)]
pub enum RowBadge<'a> { None, Muted(&'a str), Pill(&'a str, Color) }

/// Flush tonal selectable card row shared across Wizard & inline Settings.
pub struct OptionRow { pub row: View, title: Text, right: Text, desc: Text }

impl OptionRow {
    pub fn new(app: &App, t: &Theme) -> Self {
        let (title, right) = (Text::new(app, "").fg(t.text).shrink(0.0), Text::new(app, "").fg(t.overlay1).shrink(0.0));
        let top = space_row(app, 2).shrink(0.0).child(&title).child(&right);
        let desc = Text::new(app, "").fg(t.overlay0).wrap(WrapMode::Word).shrink(0.0);
        let row = left_card(app, t.mantle, Some(t.mantle), 3, 0).shrink(0.0).visible(false).child(&top).child(&desc);
        Self { row, title, right, desc }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set(
        &self, t: &Theme, selected: bool, focused: bool, pad_x: u32, show_desc: bool, separated: bool,
        title: impl Into<String>, badge: RowBadge<'_>, desc: impl Into<String>,
    ) {
        let (desc_s, active) = (desc.into(), selected && focused);
        let fill = if selected { t.surface0 } else { t.mantle };
        let border = if active { t.accent } else if selected { t.surface2 } else { t.mantle };
        let py = u32::from(show_desc && !desc_s.is_empty() && pad_x >= 2);
        self.row.bg(fill).border_color(border).padding_x(pad_x.max(2)).padding_y(py)
            .margin_edge(Edge::Top, u32::from(separated)).visible(true);
        let title_s = title.into();
        self.title.set_text(if active { title_s.fg(t.text).bold() } else { title_s.fg(if selected { t.text } else { t.subtext1 }) });
        match badge {
            RowBadge::Muted(s) if !s.is_empty() => { self.right.set_text(s.to_string().fg(if active { t.subtext0 } else { t.overlay1 })).visible(true); }
            RowBadge::Pill(s, col) if !s.is_empty() => { self.right.set_text(t.pill_spans(s, t.crust, col, fill)).visible(true); }
            _ => { self.right.set_text("").visible(false); }
        }
        self.desc.set_text(desc_s.as_str().fg(if active { t.subtext0 } else { t.overlay1 })).visible(!desc_s.is_empty() && show_desc);
    }

    pub fn hide(&self) { self.row.visible(false); }
}

/// Unified flush tonal KPI tile shared across Probes & Local Clone views.
pub struct KpiCard { pub card: View, label: Text, val: Text }

impl KpiCard {
    pub fn new(app: &App, title: &str, t: &Theme) -> Self {
        let label = Text::new(app, title).fg(t.overlay1).wrap(WrapMode::None);
        let val = Text::new(app, "—").fg(t.text).bold().wrap(WrapMode::None);
        let card = left_card(app, t.surface2, Some(t.mantle), 3, 1).grow(1.0).child(&label).child(&val);
        Self { card, label, val }
    }

    pub fn sync(&self, t: &Theme, border_col: Color, value: impl Into<String>, value_col: Color, pad_x: u32) {
        self.card.bg(t.mantle).border_color(border_col).padding_x(pad_x.max(2)).padding_y(1);
        self.label.fg(t.overlay1);
        self.val.set_text(value.into().fg(value_col).bold());
    }
}

/// Visual Catppuccin color swatch preview card for Settings -> Appearance.
pub struct SwatchCard { pub root: View, heading: Text, surfaces: Text, accents: Text }

impl SwatchCard {
    pub fn new(app: &App, t: &Theme) -> Self {
        let heading = Text::new(app, "Active Palette Preview").fg(t.subtext0).shrink(0.0);
        let (surfaces, accents) = (Text::new(app, "").shrink(0.0), Text::new(app, "").shrink(0.0));
        let root = left_card(app, t.accent, Some(t.mantle), 3, 1).gap(1).shrink(0.0).child(&heading).child(&surfaces).child(&accents);
        Self { root, heading, surfaces, accents }
    }

    pub fn sync(&self, t: &Theme, pal: &ThemePalette) {
        self.root.bg(t.mantle).border_color(t.accent);
        self.heading.set_text(vec!["Palette  ".fg(t.overlay1), t.name.clone().fg(t.accent).bold(), format!("  ·  {}", pal.base).fg(t.overlay0)]);
        let mk = |pfx: &'static str, fg: Color, items: &[(&str, Color)]| -> Vec<Span<'static>> {
            let mut sp = vec![pfx.fg(t.overlay1)];
            for (i, (lbl, col)) in items.iter().enumerate() {
                if i > 0 { sp.push(" ".into()); }
                sp.extend(t.pill_spans(*lbl, fg, *col, t.mantle));
            }
            sp
        };
        self.surfaces.set_text(mk("Surfaces  ", t.text, &[("Crust", t.crust), ("Base", t.base), ("Surf0", t.surface0), ("Surf1", t.surface1), ("Surf2", t.surface2)]));
        self.accents.set_text(mk("Accents   ", t.crust, &[("Mauve", t.accent), ("Pink", t.pink), ("Blue", t.blue), ("Teal", t.teal), ("Green", t.green), ("Yellow", t.yellow), ("Peach", t.peach), ("Red", t.red)]));
    }
}
