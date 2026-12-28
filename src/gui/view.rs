use crate::app::{Action, App, Status};
use eframe::egui::{self, *};
use motion_amp::{Backend, Mode};
use std::sync::atomic::Ordering;

const BG: Color32 = Color32::from_rgb(16, 20, 27);
const PANEL: Color32 = Color32::from_rgb(23, 28, 37);
const EDGE: Color32 = Color32::from_rgb(51, 60, 74);
const FIELD: Color32 = Color32::from_rgb(29, 36, 47);
const FG: Color32 = Color32::from_rgb(236, 241, 248);
const MUTED: Color32 = Color32::from_rgb(164, 177, 195);
const ACCENT: Color32 = Color32::from_rgb(85, 226, 200);
const TINT: Color32 = Color32::from_rgb(24, 58, 60);
const WARN: Color32 = Color32::from_rgb(255, 164, 136);
const HEADER: f32 = 68.;
const FOOTER: f32 = 86.;
const BODY: f32 = 508.;

pub fn configure(ctx: &Context) {
    let mut style = Style {
        visuals: Visuals::dark(),
        ..Default::default()
    };
    style.visuals.override_text_color = Some(FG);
    style.visuals.selection.bg_fill = Color32::from_rgb(30, 132, 119);
    style.visuals.selection.stroke = Stroke::new(1.0, ACCENT);
    style.visuals.widgets.inactive.weak_bg_fill = FIELD;
    style.visuals.widgets.inactive.bg_fill = FIELD;
    style.visuals.widgets.inactive.bg_stroke = Stroke::new(1., EDGE);
    style.visuals.widgets.inactive.fg_stroke = Stroke::new(1., FG);
    style.visuals.widgets.hovered.bg_stroke = Stroke::new(1., ACCENT);
    style.visuals.widgets.active.bg_stroke = Stroke::new(1., ACCENT);
    style.visuals.extreme_bg_color = BG;
    style.visuals.slider_trailing_fill = true;
    style
        .text_styles
        .insert(TextStyle::Button, FontId::proportional(15.));
    style
        .text_styles
        .insert(TextStyle::Monospace, FontId::monospace(15.));
    ctx.set_style(style);

    let icon = app_icon();
    let image =
        ColorImage::from_rgba_unmultiplied([icon.width as usize, icon.height as usize], &icon.rgba);
    let texture = ctx.load_texture("Motion Amplification icon", image, TextureOptions::LINEAR);
    ctx.data_mut(|data| data.insert_temp(Id::new("app-icon"), texture));
}

pub fn app_icon() -> IconData {
    let image = image::load_from_memory(include_bytes!("../../assets/motion-amp.ico"))
        .expect("built-in application icon")
        .into_rgba8();
    IconData {
        width: image.width(),
        height: image.height(),
        rgba: image.into_raw(),
    }
}

fn rect(x: f32, y: f32, w: f32, h: f32) -> Rect {
    Rect::from_min_size(pos2(x, y), vec2(w, h))
}
fn text(p: &Painter, at: Pos2, label: impl ToString, size: f32, color: Color32) {
    p.text(
        at,
        Align2::LEFT_CENTER,
        label.to_string(),
        FontId::proportional(size),
        color,
    );
}
fn centered(p: &Painter, at: Pos2, label: &str, size: f32, color: Color32) {
    p.text(
        at,
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(size),
        color,
    );
}
fn truncated(ui: &mut Ui, area: Rect, label: &str, size: f32, color: Color32) -> Response {
    let mut child = ui.new_child(
        UiBuilder::new()
            .max_rect(area)
            .layout(Layout::left_to_right(Align::Center)),
    );
    child.add(Label::new(RichText::new(label).size(size).color(color)).truncate())
}

fn stroke_line(p: &Painter, pts: &[Pos2], width: f32, color: Color32) {
    p.line(pts.to_vec(), Stroke::new(width, color));
}

fn mark(p: &Painter, c: Pos2, scale: f32, color: Color32) {
    for (i, h) in [3., 6., 10., 5., 2.5].into_iter().enumerate() {
        let q = c + vec2((i as f32 - 2.) * 4.5 * scale, 0.);
        let dy = vec2(0., h * scale);
        p.line_segment([q - dy, q + dy], Stroke::new(2.4 * scale, color));
    }
}

fn mode_icon(p: &Painter, c: Pos2, mode: Mode, color: Color32) {
    let s = Stroke::new(1.6, color);
    match mode {
        Mode::Phase => mark(p, c, 0.84, color),
        Mode::Color => {
            for (offset, col) in [
                (vec2(0., -3.5), Color32::from_rgb(255, 134, 148)),
                (vec2(-4., 3.), ACCENT),
                (vec2(4., 3.), Color32::from_rgb(116, 164, 255)),
            ] {
                p.circle_stroke(c + offset, 5.2, Stroke::new(1.5, col));
            }
        }
        Mode::Eulerian => {
            for d in [0., 5., 10.] {
                stroke_line(
                    p,
                    &[
                        c + vec2(d - 8., -6.),
                        c + vec2(d - 3., 0.),
                        c + vec2(d - 8., 6.),
                    ],
                    1.6,
                    color,
                );
            }
        }
        Mode::ZeroPhase => {
            for d in [-1., 1.] {
                stroke_line(
                    p,
                    &[
                        c + vec2(d * 4., -6.),
                        c + vec2(d * 9., 0.),
                        c + vec2(d * 4., 6.),
                    ],
                    1.6,
                    color,
                );
            }
            p.line_segment([c - vec2(0., 7.), c + vec2(0., 7.)], s);
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Normal,
    Primary,
    Selected,
    Quiet,
}

fn button(ui: &mut Ui, r: Rect, name: &str, kind: Kind, enabled: bool) -> bool {
    let response = ui.interact(
        r,
        ui.make_persistent_id(name),
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    let hot = enabled && (response.hovered() || response.has_focus());
    let (mut fill, mut edge, mut fg) = match kind {
        Kind::Primary => (ACCENT, ACCENT, BG),
        Kind::Selected => (TINT, ACCENT, ACCENT),
        Kind::Normal => (FIELD, EDGE, FG),
        Kind::Quiet => (Color32::TRANSPARENT, Color32::TRANSPARENT, MUTED),
    };
    if hot {
        edge = ACCENT;
        fill = if kind == Kind::Primary {
            Color32::from_rgb(124, 239, 216)
        } else {
            TINT
        };
        if kind == Kind::Quiet {
            fg = ACCENT;
        }
    } else if !enabled {
        if kind == Kind::Primary {
            fill = Color32::from_rgb(39, 81, 79);
            edge = fill;
            fg = Color32::from_rgb(145, 188, 181);
        } else {
            fg = fg.gamma_multiply(0.55);
        }
    }
    let p = ui.painter();
    p.rect(r, 7, fill, Stroke::new(1., edge), StrokeKind::Inside);
    centered(
        p,
        r.center(),
        name,
        if kind == Kind::Primary { 16. } else { 14.5 },
        fg,
    );
    enabled && response.on_hover_cursor(CursorIcon::PointingHand).clicked()
}

fn mode_button(ui: &mut Ui, r: Rect, mode: Mode, label: &str, selected: bool) -> bool {
    let response = ui
        .interact(r, ui.make_persistent_id(label), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    let p = ui.painter();
    let hot = response.hovered() || response.has_focus();
    p.rect(
        r,
        7,
        if selected { TINT } else { FIELD },
        Stroke::new(1., if selected || hot { ACCENT } else { EDGE }),
        StrokeKind::Inside,
    );
    mode_icon(
        p,
        pos2(r.left() + 23., r.center().y),
        mode,
        if selected { ACCENT } else { MUTED },
    );
    text(
        p,
        pos2(r.left() + 43., r.center().y),
        label,
        15.,
        if selected { ACCENT } else { FG },
    );
    response.clicked()
}

fn settings(app: &mut App, ui: &mut Ui, area: Rect) {
    let x = area.left() + 25.;
    let y = area.top();
    let w = area.width() - 50.;
    let half = (w - 10.) * 0.5;
    let label = |ui: &Ui, dy: f32, name: &str| text(ui.painter(), pos2(x, y + dy), name, 15.5, FG);
    label(ui, 32., "Amplification mode");
    let modes = [
        (Mode::Phase, "Phase"),
        (Mode::Color, "Color phase"),
        (Mode::Eulerian, "Eulerian"),
        (Mode::ZeroPhase, "Zero phase"),
    ];
    for (i, (mode, name)) in modes.into_iter().enumerate() {
        let r = rect(
            x + (i % 2) as f32 * (half + 10.),
            y + 54. + (i / 2) as f32 * 52.,
            half,
            43.,
        );
        if mode_button(ui, r, mode, name, app.args.mode == mode) {
            app.args.mode = mode;
        }
    }
    let desc = match app.args.mode {
        Mode::Phase => "Magnify motion in grayscale.",
        Mode::Color => "Magnify motion in each color channel.",
        Mode::Eulerian => "Boost color and motion changes as they occur.",
        Mode::ZeroPhase => "Filter color changes forward and backward.",
    };
    text(ui.painter(), pos2(x, y + 170.), desc, 13.4, MUTED);
    ui.painter()
        .hline(x..=x + w, y + 193., Stroke::new(1., EDGE));
    label(ui, 225., "Amplification gain");
    ui.place(
        rect(x + w - 86., y + 208., 86., 34.),
        DragValue::new(&mut app.args.gain)
            .range(0.0..=f32::MAX)
            .speed(0.5)
            .max_decimals(2)
            .suffix("×"),
    )
    .on_hover_text("Click to type a value or drag to adjust.");
    ui.spacing_mut().slider_width = w;
    ui.place(
        rect(x, y + 247., w, 24.),
        Slider::new(&mut app.args.gain, 0.0..=100.0)
            .clamping(egui::SliderClamping::Edits)
            .show_value(false)
            .step_by(0.5)
            .trailing_fill(true),
    );
    label(ui, 296., "Low cutoff");
    text(
        ui.painter(),
        pos2(x + half + 10., y + 296.),
        "High cutoff",
        15.5,
        FG,
    );
    for (left, field) in [(x, &mut app.args.low), (x + half + 10., &mut app.args.high)] {
        ui.place(
            rect(left, y + 314., half, 38.),
            DragValue::new(field)
                .speed(0.01)
                .range(0.0..=f64::MAX)
                .min_decimals(1)
                .max_decimals(4)
                .suffix(" Hz"),
        )
        .on_hover_text("Click to enter a frequency in Hz or drag to adjust.");
    }
    label(ui, 392., "Pyramid levels");
    let l = x + w - 145.;
    if button(
        ui,
        rect(l, y + 374., 36., 36.),
        "−",
        Kind::Normal,
        app.args.levels > 1,
    ) {
        app.args.levels -= 1;
    }
    ui.place(
        rect(l + 41., y + 374., 63., 36.),
        DragValue::new(&mut app.args.levels).range(1..=8),
    );
    if button(
        ui,
        rect(l + 109., y + 374., 36., 36.),
        "+",
        Kind::Normal,
        app.args.levels < 8,
    ) {
        app.args.levels += 1;
    }
    ui.painter()
        .hline(x..=x + w, y + 429., Stroke::new(1., EDGE));
    label(ui, 466., "Device");
    let phase = matches!(app.args.mode, Mode::Phase | Mode::Color);
    let current = if phase {
        app.args.backend
    } else {
        Backend::Cpu
    };
    for (i, (device, name)) in [
        (Backend::Auto, "Auto"),
        (Backend::Gpu, "GPU"),
        (Backend::Cpu, "CPU"),
    ]
    .into_iter()
    .enumerate()
    {
        let r = rect(x + w - 214. + i as f32 * 73., y + 448., 68., 36.);
        if button(
            ui,
            r,
            name,
            if device == current {
                Kind::Selected
            } else {
                Kind::Normal
            },
            phase || device == Backend::Cpu,
        ) && phase
        {
            app.args.backend = device;
        }
    }
}

// Subtle stacked curves echo the app's waveform without implying any source data.
fn empty_preview(p: &Painter, r: Rect) {
    let center = r.center();
    for row in 0..21 {
        let t = row as f32 / 20.;
        let points = (0..=160)
            .map(|i| {
                let u = i as f32 / 160.;
                let a = (u * 9.5 + 2.6 * t).sin();
                let b = (u * 4.5 - 2. * t).cos();
                pos2(
                    r.left() + r.width() * u,
                    r.bottom() - r.height() * (0.15 + 0.07 * a + 0.055 * b + 0.05 * t),
                )
            })
            .collect();
        p.line(
            points,
            Stroke::new(
                0.9,
                Color32::from_rgba_unmultiplied(51, 214, 199, (22. + t * 53.) as u8),
            ),
        );
    }
    centered(p, center - vec2(0., 21.), "Drop a video here", 20., FG);
    centered(
        p,
        center + vec2(0., 5.),
        "MP4, MOV, AVI, MKV and more",
        13.5,
        MUTED,
    );
    if r.height() < 200. {
        return;
    }
    let top = center - vec2(0., 70.);
    p.circle_filled(top, 25., TINT);
    for a in [-1., 1.] {
        stroke_line(
            p,
            &[
                top + vec2(a * 7., -3.),
                top + vec2(0., -10.),
                top + vec2(0., 4.),
            ],
            2.,
            ACCENT,
        );
    }
    stroke_line(
        p,
        &[
            top + vec2(-10., 3.),
            top + vec2(-10., 9.),
            top + vec2(10., 9.),
            top + vec2(10., 3.),
        ],
        2.,
        ACCENT,
    );
}

fn timestamp(index: usize, fps: f64) -> String {
    let ticks = (index as f64 * 100. / fps).round() as u64;
    format!(
        "{}:{:02}.{:02}",
        ticks / 6000,
        ticks / 100 % 60,
        ticks % 100
    )
}

fn transport(ui: &mut Ui, area: Rect, player: &mut crate::player::Player) {
    let p = ui.painter().clone();
    let x = area.left();
    let y = area.center().y;
    let end = player.frames.map(|n| n.saturating_sub(1));
    for (i, step) in [-1, 0, 1].into_iter().enumerate() {
        let enabled = match step {
            -1 => player.position > 0,
            1 => end.is_none_or(|last| player.position < last),
            _ => true,
        };
        let r = rect(x + 35. * i as f32, y - 15., 31., 30.);
        let response = ui.interact(
            r,
            ui.make_persistent_id(("transport", i)),
            if enabled {
                Sense::click()
            } else {
                Sense::hover()
            },
        );
        let hot = enabled && (response.hovered() || response.has_focus());
        let c = r.center();
        let col = if step == 0 {
            BG
        } else if hot {
            ACCENT
        } else if enabled {
            FG
        } else {
            EDGE
        };
        if step == 0 || hot {
            p.rect_filled(
                r,
                6,
                if step == 0 {
                    if hot {
                        Color32::from_rgb(124, 239, 216)
                    } else {
                        ACCENT
                    }
                } else {
                    TINT
                },
            );
        }
        let line = |dx| p.line_segment([c + vec2(dx, -6.), c + vec2(dx, 6.)], Stroke::new(2., col));
        if step == 0 && player.playing {
            line(-2.5);
            line(2.5);
        } else {
            let d = if step < 0 { -1. } else { 1. };
            if step != 0 {
                line(6.5 * d);
            }
            let offset = if step == 0 { 1. } else { -1. };
            p.add(Shape::convex_polygon(
                vec![
                    c + vec2((offset - 5.) * d, -6.),
                    c + vec2((offset + 5.) * d, 0.),
                    c + vec2((offset - 5.) * d, 6.),
                ],
                col,
                Stroke::NONE,
            ));
        }
        let tooltip = match step {
            -1 => "Previous frame",
            1 => "Next frame",
            _ if player.playing => "Pause",
            _ if end == Some(player.position) => "Replay",
            _ => "Play",
        };
        if enabled
            && response
                .on_hover_cursor(CursorIcon::PointingHand)
                .on_hover_text(tooltip)
                .clicked()
        {
            if step == 0 {
                player.toggle();
            } else {
                player.pause();
                player.seek(player.position.saturating_add_signed(step), false);
            }
            ui.ctx().request_repaint();
        }
    }

    let total = player
        .frames
        .map(|n| timestamp(n, player.fps()))
        .unwrap_or_else(|| "–:––".into());
    let time = format!("{} / {}", timestamp(player.position, player.fps()), total);
    let bounds = p.text(
        pos2(area.right(), y),
        Align2::RIGHT_CENTER,
        time,
        FontId::monospace(12.5),
        FG,
    );
    let track = Rect::from_min_max(pos2(x + 116., y - 14.), pos2(bounds.left() - 18., y + 14.));
    let live = end.is_some_and(|last| last > 0);
    let seek = ui.interact(
        track.expand2(vec2(7., 0.)),
        ui.make_persistent_id("playhead"),
        if live {
            Sense::click_and_drag()
        } else {
            Sense::hover()
        },
    );
    let last = end.unwrap_or(0).max(1);
    if live
        && let Some(pos) = seek.interact_pointer_pos()
        && (seek.clicked() || seek.dragged() || seek.drag_stopped())
    {
        let fraction = ((pos.x - track.left()) / track.width()).clamp(0., 1.);
        player.seek((fraction * last as f32).round() as usize, seek.dragged());
        ui.ctx().request_repaint();
    }
    let fraction = (player.position as f32 / last as f32).clamp(0., 1.);
    let head = track.left() + track.width() * fraction;
    p.rect_filled(rect(track.left(), y - 2., track.width(), 4.), 2, EDGE);
    p.rect_filled(
        rect(track.left(), y - 2., head - track.left(), 4.),
        2,
        ACCENT,
    );
    p.circle_filled(
        pos2(head, y),
        if seek.hovered() || seek.dragged() {
            7.
        } else {
            5.5
        },
        if live { ACCENT } else { MUTED },
    );
    if live {
        seek.on_hover_cursor(CursorIcon::PointingHand)
            .on_hover_text(format!(
                "Frame {} of {}  •  Drag to seek",
                player.position + 1,
                last + 1
            ));
    }
}

pub struct PreviewZoom {
    scale: f32,
    // Position in a single video frame, independent of panel and texture size.
    center: Vec2,
}

impl Default for PreviewZoom {
    fn default() -> Self {
        Self {
            scale: 1.,
            center: Vec2::splat(0.5),
        }
    }
}

impl PreviewZoom {
    fn target(&self, panel: Rect, fitted: Vec2) -> Rect {
        let size = fitted * self.scale;
        Rect::from_min_size(panel.center() - self.center * size, size)
    }

    fn set_center(&mut self, center: Vec2) {
        let margin = Vec2::splat(0.5 / self.scale);
        self.center = center.clamp(margin, Vec2::splat(1.) - margin);
    }

    fn scroll(&mut self, ui: &Ui, panels: &[Rect], fitted: Vec2) {
        let (pointer, delta) = ui.input(|i| (i.pointer.hover_pos(), i.raw_scroll_delta.y));
        if !ui.is_enabled() || delta == 0. {
            return;
        }
        let Some(pos) = pointer else { return };
        let Some(&panel) = panels.iter().find(|r| r.contains(pos)) else {
            return;
        };
        let image = self.target(panel, fitted);
        if !image.contains(pos) {
            return;
        }

        // Keep the point under the wheel fixed, including when switching panels.
        let next = (self.scale * (delta / 200.).exp()).clamp(1., 16.);
        if next == self.scale {
            return;
        }
        if next < 1.00001 {
            // Avoid leaving a tiny crop after equal wheel steps in and out.
            *self = Self::default();
            return;
        }
        let anchor = (pos - image.min) / image.size();
        self.scale = next;
        self.set_center(anchor - (pos - panel.center()) / (fitted * self.scale));
    }

    fn pan(&mut self, ui: &Ui, panels: &[Rect], fitted: Vec2) {
        if self.scale <= 1. || !ui.is_enabled() {
            return;
        }
        for (index, &panel) in panels.iter().enumerate() {
            let image = self.target(panel, fitted);
            let drag = ui
                .interact(
                    panel.intersect(image),
                    ui.make_persistent_id(("preview-pan", index)),
                    Sense::drag(),
                )
                .on_hover_cursor(CursorIcon::Grab);
            if drag.dragged_by(PointerButton::Primary) {
                ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
            } else if !drag.drag_stopped_by(PointerButton::Primary) {
                continue;
            }
            // Exclude any motion before the press on the first frame.
            let delta = if drag.drag_started() {
                drag.total_drag_delta().unwrap_or_default()
            } else {
                ui.input(|i| i.pointer.delta())
            };
            self.set_center(self.center - delta / image.size());
        }
    }
}

fn video_panels(ui: &Ui, area: Rect, player: &crate::player::Player, zoom: &mut PreviewZoom) {
    let pair;
    let panels = if player.output().is_some() {
        let height = ((area.height() - 8.) / 2.).floor();
        let top = rect(area.left(), area.top(), area.width(), height);
        pair = [top, top.translate(vec2(0., height + 8.))];
        pair.as_slice()
    } else {
        std::slice::from_ref(&area)
    };
    let h = 1. / panels.len() as f32;
    let frame = player.texture.as_ref().map(|texture| {
        let size = texture.size_vec2() * vec2(1., h);
        let fitted = size * (panels[0].size() / size).min_elem();
        // Handle either panel's input before painting the first one.
        zoom.scroll(ui, panels, fitted);
        zoom.pan(ui, panels, fitted);
        (texture.id(), fitted)
    });
    let p = ui.painter();
    for (i, &r) in panels.iter().enumerate() {
        p.rect_filled(r, 7, Color32::from_rgb(7, 11, 16));
        if let Some((id, fitted)) = frame {
            let uv = rect(0., i as f32 * h, 1., h);
            p.with_clip_rect(r)
                .image(id, zoom.target(r, fitted), uv, Color32::WHITE);
        } else if player.error.is_none() {
            centered(p, r.center(), "Loading preview…", 14., MUTED);
        }
        video_label(p, r, i == 1, zoom.scale);
        p.rect_stroke(r, 7, Stroke::new(1., EDGE), StrokeKind::Inside);
    }
}

fn video_label(p: &Painter, r: Rect, processed: bool, scale: f32) {
    let label = if processed { "Processed" } else { "Original" };
    let width = if processed { 70. } else { 58. };
    let tag = rect(r.left() + 5., r.top() + 7., width, 23.);
    p.rect_filled(tag, 5, Color32::from_rgba_unmultiplied(10, 17, 24, 226));
    centered(
        p,
        tag.center(),
        label,
        13.,
        if processed { ACCENT } else { FG },
    );
    if scale > 1. {
        let badge = rect(r.right() - 62., tag.top(), 57., tag.height());
        p.rect_filled(badge, 5, Color32::from_rgba_unmultiplied(10, 17, 24, 226));
        centered(p, badge.center(), &format!("{scale:.2}×"), 13., FG);
    }
}

fn source(app: &mut App, ui: &mut Ui, area: Rect) -> Option<Action> {
    let mut action = None;
    let x = area.left() + 28.;
    let y = area.top();
    let w = area.width() - 56.;
    let p = ui.painter().clone();
    let base = area.bottom() - 152.;
    if let (Some(info), Some(player)) = (&app.info, &mut app.player) {
        let filename = app
            .args
            .input
            .file_name()
            .unwrap_or_default()
            .to_string_lossy();
        truncated(ui, rect(x, y + 8., w - 130., 24.), &filename, 16., FG)
            .on_hover_text(app.args.input.display().to_string());
        let count = match player.frames {
            Some(n) if player.output().is_none() && info.frames.is_none() => {
                format!("   •   ~{n} frames")
            }
            Some(n) => format!("   •   {n} frames"),
            None => String::new(),
        };
        let metadata = format!(
            "{} × {}   •   {:.2} fps{count}",
            info.width, info.height, info.fps
        );
        truncated(ui, rect(x, y + 30., w - 130., 20.), &metadata, 13., MUTED);
        if button(
            ui,
            rect(x + w - 118., y + 15., 118., 33.),
            "Change video",
            Kind::Normal,
            true,
        ) {
            action = Some(Action::Browse);
        }
        let picture = rect(x, y + 56., w, area.height() - 184.);
        video_panels(ui, picture, player, &mut app.zoom);
        if let Some(err) = &player.error {
            let error = rect(x, picture.center().y - 16., w, 32.);
            p.rect_filled(error, 4, BG);
            truncated(ui, error.shrink(5.), err, 13., WARN).on_hover_text(err);
        }
        transport(ui, rect(x, base + 29., w, 34.), player);
    } else {
        let picture = rect(x, y + 54., w, area.height() - 206.);
        text(&p, pos2(x, y + 32.), "Source video", 17., FG);
        p.rect_filled(picture, 9, Color32::from_rgb(10, 15, 21));
        if matches!(app.status, Status::Loading) {
            centered(&p, picture.center(), "Reading video…", 17., MUTED);
        } else {
            empty_preview(&p, picture);
            if button(
                ui,
                Rect::from_center_size(picture.center() + vec2(0., 48.), vec2(154., 40.)),
                "Select video",
                Kind::Primary,
                true,
            ) {
                action = Some(Action::Browse);
            }
        }
        let hovering = ui.input(|i| !i.raw.hovered_files.is_empty());
        p.rect_stroke(
            picture,
            9,
            Stroke::new(1., if hovering { ACCENT } else { EDGE }),
            StrokeKind::Inside,
        );
        text(&p, pos2(x, base + 27.), "No video selected", 14., MUTED);
    }
    p.hline(x..=x + w, base + 65., Stroke::new(1., EDGE));
    let saved = app.saved_path();
    let (label, detail) = match saved {
        Some(path) => (
            "Saved copy",
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
        ),
        None if app.preview.is_some() => (
            "Temporary preview",
            "Use Save as to keep this video.".into(),
        ),
        None => ("Video export", "Amplify a video to enable saving.".into()),
    };
    text(&p, pos2(x, base + 90.), label, 15.5, FG);
    let field = rect(x, base + 107., w - 104., 36.);
    let detail = truncated(
        ui,
        field,
        &detail,
        13.4,
        if saved.is_some() { FG } else { MUTED },
    );
    if let Some(path) = saved {
        detail.on_hover_text(path.display().to_string());
    }
    if button(
        ui,
        rect(x + w - 96., base + 107., 96., 36.),
        "Save as…",
        Kind::Normal,
        app.preview.is_some() && !app.busy(),
    ) {
        action = Some(Action::SaveAs);
    }
    action
}

fn footer(app: &App, ui: &mut Ui, r: Rect) -> Option<Action> {
    let p = ui.painter().clone();
    let x = r.left() + 28.;
    let y = r.center().y;
    let button_rect = rect(r.right() - 226., y - 23., 200., 46.);
    p.rect_filled(r, 0, BG);
    p.hline(r.x_range(), r.top(), Stroke::new(1., EDGE));
    let validation = if app.info.is_some() {
        app.check().err().map(|e| e.to_string())
    } else {
        None
    };
    if let Status::Running {
        started,
        count,
        total,
        cancel,
    } = &app.status
    {
        let stopping = cancel.load(Ordering::Relaxed);
        let elapsed = started.elapsed().as_secs_f32();
        let label = if stopping {
            "Cancelling…"
        } else if *count == 0 {
            "Starting…"
        } else if Some(*count) == *total {
            "Finishing video…"
        } else {
            "Amplifying…"
        };
        let frames = match total {
            Some(n) => format!("{count} / {n}"),
            None => count.to_string(),
        };
        text(
            &p,
            pos2(x, y - 11.),
            format!("{label}    {frames} frames    {elapsed:.1} s"),
            15.,
            FG,
        );
        let bar = rect(x, y + 12., button_rect.left() - x - 34., 6.);
        p.rect_filled(bar, 3, EDGE);
        if let Some(n) = total.filter(|n| *n > 0) {
            let ratio = (*count as f32 / n as f32).min(1.);
            p.rect_filled(
                Rect::from_min_size(bar.min, vec2(bar.width() * ratio, 6.)),
                3,
                ACCENT,
            );
        } else {
            let frac = (elapsed * 0.65).fract();
            p.rect_filled(
                rect(
                    x + bar.width() * 0.8 * frac,
                    bar.top(),
                    bar.width() * 0.2,
                    6.,
                ),
                3,
                ACCENT,
            );
        }
        return button(ui, button_rect, "Cancel", Kind::Normal, !stopping)
            .then_some(Action::Cancel);
    }
    let mut space = button_rect.left() - x - 22.;
    let mut action = None;
    let (label, col) = match (&app.status, &validation, &app.preview) {
        (Status::Saving, _, _) => ("Saving MP4…".to_owned(), MUTED),
        (Status::Error(error), _, _) => (error.clone(), WARN),
        (Status::Loading, _, _) => ("Reading video…".to_owned(), MUTED),
        (Status::Cancelled, _, _) => ("Processing cancelled".to_owned(), MUTED),
        (_, Some(error), _) => (error.clone(), WARN),
        (_, _, Some(preview)) if preview.saved.is_some() => {
            space -= 129.;
            if button(
                ui,
                rect(button_rect.left() - 138., y - 21., 124., 42.),
                "Open video",
                Kind::Normal,
                true,
            ) {
                action = Some(Action::Play);
            }
            ("Video saved".to_owned(), ACCENT)
        }
        (_, _, Some(preview)) => (format!("Preview ready in {:.1} s", preview.seconds), ACCENT),
        _ if app.info.is_some() => ("Ready to amplify".to_owned(), ACCENT),
        _ => ("Select a video to begin".to_owned(), MUTED),
    };
    p.circle_filled(pos2(x + 4., y), 4., col);
    truncated(
        ui,
        rect(x + 17., y - 15., space - 17., 30.),
        &label,
        14.5,
        col,
    )
    .on_hover_text(label);
    if button(
        ui,
        button_rect,
        "Amplify video",
        Kind::Primary,
        app.info.is_some() && validation.is_none() && !app.busy(),
    ) {
        action = Some(Action::Start);
    }
    action
}

pub fn draw(app: &mut App, ctx: &Context) -> Option<Action> {
    let mut action = None;
    if !app.busy()
        && let Some(path) = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .find_map(|file| file.path.clone())
        })
    {
        app.load(path);
    }
    let mut body = |ui: &mut Ui| {
        let r = ui.max_rect();
        let header = rect(r.left(), r.top(), r.width(), HEADER);
        let p = ui.painter().clone();
        let logo = pos2(header.left() + 45., header.center().y);
        if let Some(icon) = ctx.data(|data| data.get_temp::<TextureHandle>(Id::new("app-icon"))) {
            p.image(
                icon.id(),
                Rect::from_center_size(logo, vec2(36., 36.)),
                rect(0., 0., 1., 1.),
                Color32::WHITE,
            );
        }
        text(&p, logo + vec2(31., 0.), "Motion Amplification", 21., FG);
        if button(
            ui,
            rect(header.right() - 153., logo.y - 18., 128., 36.),
            "Reset settings",
            Kind::Quiet,
            !app.busy(),
        ) {
            app.reset();
        }
        p.hline(
            header.x_range(),
            header.bottom() - 1.,
            Stroke::new(1., EDGE),
        );
        let content = rect(
            r.left(),
            header.bottom(),
            r.width(),
            r.height() - HEADER - FOOTER,
        );
        // Keep both previews and the timeline in view on short windows.
        let sw = (content.width() * 0.395).clamp(362., 456.);
        let left = Rect::from_min_max(content.min, content.max - vec2(sw, 0.));
        let right = Rect::from_min_max(content.min + vec2(left.width(), 0.), content.max);
        p.rect_filled(right, 0, PANEL);
        p.vline(right.left(), right.y_range(), Stroke::new(1., EDGE));
        let mut content_ui = ui.new_child(UiBuilder::new().max_rect(right));
        ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(&mut content_ui, |ui| {
                let size = vec2(ui.available_width(), content.height().max(BODY));
                let (panel, _) = ui.allocate_exact_size(size, Sense::hover());
                let mut controls = ui.new_child(UiBuilder::new().max_rect(panel));
                if app.busy() {
                    controls.disable();
                }
                settings(app, &mut controls, panel);
            });
        let mut preview = ui.new_child(UiBuilder::new().max_rect(left));
        if app.busy() {
            preview.disable();
        }
        action = source(app, &mut preview, left);
        let bottom = rect(r.left(), r.bottom() - FOOTER, r.width(), FOOTER);
        action = footer(app, ui, bottom).or(action);
    };
    CentralPanel::default()
        .frame(Frame::NONE.fill(BG))
        .show(ctx, &mut body);
    action
}
