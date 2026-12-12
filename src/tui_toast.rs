use crate::theme::Theme;
use opentui::prelude::*;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;
use std::time::{Duration, Instant};

const SPLIT_BORDER: [char; 11] = [' ', ' ', ' ', ' ', ' ', '┃', ' ', ' ', ' ', ' ', ' '];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToastVariant { Info, Success, Warning, Error }

#[derive(Debug, Clone)]
pub struct ToastItem {
    pub title: Option<String>,
    pub message: String,
    pub variant: ToastVariant,
    pub duration_ms: u64,
}

impl ToastItem {
    pub fn info(msg: impl Into<String>) -> Self { Self { title: None, message: msg.into(), variant: ToastVariant::Info, duration_ms: 2500 } }
    pub fn success(msg: impl Into<String>) -> Self { Self { title: None, message: msg.into(), variant: ToastVariant::Success, duration_ms: 2800 } }
    pub fn warning(title: impl Into<String>, msg: impl Into<String>) -> Self { Self { title: Some(title.into()), message: msg.into(), variant: ToastVariant::Warning, duration_ms: 4500 } }
    pub fn error(title: impl Into<String>, msg: impl Into<String>) -> Self { Self { title: Some(title.into()), message: msg.into(), variant: ToastVariant::Error, duration_ms: 6000 } }
}

struct ToastQueueState {
    current: Option<ToastItem>,
    queue: VecDeque<ToastItem>,
    timer: Option<TimerId>,
    started_at: Option<Instant>,
    remaining_ms: u64,
    paused: bool,
}

/// OpenCode-style top-right floating toast with `┃` split accent borders, hover-pause, click-dismiss & queue.
#[derive(Clone)]
pub struct ToastHost {
    app: App,
    theme: Theme,
    pub container: View,
    header_row: View,
    title_text: Text,
    close_btn: Text,
    msg_text: Text,
    pending_text: Text,
    hovered: Rc<Cell<bool>>,
    state: Rc<RefCell<ToastQueueState>>,
}

impl ToastHost {
    pub fn new(app: &App, t: &Theme) -> Self {
        let title_text = Text::new(app, "").fg(t.text).bold();
        let close_btn = Text::new(app, "×").fg(t.overlay0).shrink(0.0);
        let header_row = View::new(app).row().gap(2).justify(Justify::SpaceBetween).align_items(Align::Center)
            .child(&title_text).child(&close_btn);
        let msg_text = Text::new(app, "").fg(t.text).wrap(WrapMode::Word);
        let pending_text = Text::new(app, "").fg(t.overlay0).visible(false);

        let inner = View::new(app).bg(t.surface0).padding_x(3).padding_y(1).gap(0)
            .child(&header_row).child(&msg_text).child(&pending_text);
        let container = View::new(app)
            .absolute().position(Edge::Top, 1).position(Edge::Right, 2).z_index(200)
            .max_width(56)
            .border(BorderStyle::Heavy).border_sides(Sides::LEFT)
            .border_chars(Some(SPLIT_BORDER)).border_color(t.accent)
            .visible(false).child(&inner);

        let host = Self {
            app: app.clone(), theme: t.clone(), container, header_row, title_text, close_btn, msg_text, pending_text,
            hovered: Rc::new(Cell::new(false)),
            state: Rc::new(RefCell::new(ToastQueueState {
                current: None, queue: VecDeque::new(), timer: None, started_at: None, remaining_ms: 0, paused: false,
            })),
        };

        // Hover pauses timer and highlights close glyph; click dismisses (unless selecting text).
        let h_hover = host.clone();
        host.container.on_hover(move |_cx, hovered| {
            h_hover.hovered.set(hovered);
            h_hover.close_btn.fg(if hovered { h_hover.theme.accent } else { h_hover.theme.overlay0 });
            if hovered { h_hover.pause(); } else { h_hover.resume(); }
        });
        let h_click = host.clone();
        host.container.on_mouse(move |_cx, ev| {
            if matches!(ev.kind, MouseEventKind::Up(MouseButton::Left)) && h_click.app.selected_text().is_none() {
                h_click.dismiss();
            }
        });
        host
    }

    pub fn is_visible(&self) -> bool { self.state.borrow().current.is_some() }

    pub fn show(&self, item: ToastItem) {
        let dur = item.duration_ms.max(800);
        {
            let mut st = self.state.borrow_mut();
            if let Some(cur) = &st.current
                && matches!(cur.variant, ToastVariant::Error | ToastVariant::Warning)
                && (cur.title != item.title || cur.message != item.message)
            {
                st.queue.push_back(item);
                drop(st);
                self.render_current();
                return;
            }
            if let Some(tid) = st.timer.take() { self.app.cancel_timer(tid); }
            st.current = Some(item);
            st.remaining_ms = dur;
            st.started_at = Some(Instant::now());
            st.paused = false;
        }
        self.schedule_dismiss(dur);
        self.render_current();
    }

    pub fn dismiss(&self) {
        let next_dur = {
            let mut st = self.state.borrow_mut();
            if let Some(tid) = st.timer.take() { self.app.cancel_timer(tid); }
            st.current = st.queue.pop_front();
            if let Some(cur) = &st.current {
                st.remaining_ms = cur.duration_ms.max(800);
                st.started_at = Some(Instant::now());
                (!st.paused).then_some(st.remaining_ms)
            } else {
                st.paused = false;
                st.started_at = None;
                None
            }
        };
        if let Some(ms) = next_dur { self.schedule_dismiss(ms); }
        self.render_current();
    }

    fn pause(&self) {
        let mut st = self.state.borrow_mut();
        if st.current.is_none() || st.paused { return; }
        st.paused = true;
        if let Some(t0) = st.started_at.take() {
            st.remaining_ms = st.remaining_ms.saturating_sub(t0.elapsed().as_millis() as u64);
        }
        if let Some(tid) = st.timer.take() { self.app.cancel_timer(tid); }
    }

    fn resume(&self) {
        let rem = {
            let mut st = self.state.borrow_mut();
            if st.current.is_none() || !st.paused { return; }
            st.paused = false;
            st.started_at = Some(Instant::now());
            st.remaining_ms.max(600)
        };
        self.schedule_dismiss(rem);
    }

    fn schedule_dismiss(&self, ms: u64) {
        let h = self.clone();
        let tid = self.app.set_timeout(Duration::from_millis(ms), move |_cx| h.dismiss());
        self.state.borrow_mut().timer = Some(tid);
    }

    fn render_current(&self) {
        let st = self.state.borrow();
        let Some(cur) = &st.current else { self.container.visible(false); return; };
        let col = match cur.variant {
            ToastVariant::Info => self.theme.blue,
            ToastVariant::Success => self.theme.green,
            ToastVariant::Warning => self.theme.yellow,
            ToastVariant::Error => self.theme.red,
        };
        self.container.border_color(col).visible(true);
        if let Some(title) = &cur.title {
            self.header_row.visible(true);
            self.title_text.set_text(title.clone().fg(col).bold());
            self.msg_text.set_text(cur.message.clone().fg(self.theme.text));
        } else {
            self.header_row.visible(true);
            self.title_text.set_text(cur.message.clone().fg(self.theme.text));
            self.msg_text.set_text("").visible(false);
        }
        self.msg_text.visible(cur.title.is_some());
        if st.queue.is_empty() {
            self.pending_text.visible(false);
        } else {
            self.pending_text.set_text(format!("+{} more", st.queue.len())).visible(true);
        }
    }
}
