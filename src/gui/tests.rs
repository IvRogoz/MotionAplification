//! These tests only drive an in-memory egui Context. They never create a
//! window, send events to the OS, or invoke the native dialogs.
use super::{
    app::{Action, App, Status},
    render_test::Renderer,
    view,
};
use eframe::egui::*;
use motion_amp::{Backend, Mode, media};
use std::time::{Duration, Instant};

fn render(
    ctx: &Context,
    app: &mut App,
    size: Vec2,
    events: Vec<Event>,
    drop: Option<std::path::PathBuf>,
) -> (FullOutput, Option<Action>) {
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
        events,
        dropped_files: drop
            .map(|path| {
                vec![DroppedFile {
                    path: Some(path),
                    ..Default::default()
                }]
            })
            .unwrap_or_default(),
        ..Default::default()
    };
    let mut action = None;
    let out = ctx.run(input, |ctx| {
        action = view::draw(app, ctx);
    });
    (out, action)
}

const SIZE: Vec2 = vec2(1016., 676.);
const SMALL: Vec2 = vec2(820., 510.);

fn click(ctx: &Context, app: &mut App, x: f32, y: f32) -> Option<Action> {
    click_at_size(ctx, app, SIZE, x, y)
}

fn click_at_size(ctx: &Context, app: &mut App, size: Vec2, x: f32, y: f32) -> Option<Action> {
    let pos = pos2(x, y);
    let press = |pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    render(
        ctx,
        app,
        size,
        vec![Event::PointerMoved(pos), press(true)],
        None,
    );
    render(ctx, app, size, vec![press(false)], None).1
}

#[test]
fn controls_and_settings() {
    let ctx = Context::default();
    view::configure(&ctx);
    let mut app = App::default();
    render(&ctx, &mut app, SIZE, vec![], None);
    assert_eq!(click(&ctx, &mut app, 306., 327.), Some(Action::Browse));
    assert_eq!(click(&ctx, &mut app, 875., 630.), None);
    for (x, y, mode) in [
        (900., 142., Mode::Color),
        (711., 195., Mode::Eulerian),
        (900., 195., Mode::ZeroPhase),
        (711., 142., Mode::Phase),
    ] {
        click(&ctx, &mut app, x, y);
        assert_eq!(app.args.mode, mode);
    }
    click(&ctx, &mut app, 883., 534.);
    assert_eq!(app.effective_args().backend, Backend::Gpu);
    click(&ctx, &mut app, 711., 195.);
    assert_eq!(app.effective_args().backend, Backend::Cpu);
    click(&ctx, &mut app, 971., 460.);
    assert_eq!(app.args.levels, 5);
    click(&ctx, &mut app, 809., 327.);
    assert!(app.args.gain > 40. && app.args.gain < 60.);
    for (x, value) in [(721., "0.85"), (904., "4.25")] {
        click(&ctx, &mut app, x, 401.);
        render(
            &ctx,
            &mut app,
            SIZE,
            vec![
                Event::Text(value.into()),
                Event::Key {
                    key: Key::Enter,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                },
            ],
            None,
        );
    }
    assert_eq!((app.args.low, app.args.high), (0.85, 4.25));
    click(&ctx, &mut app, 921., 34.);
    assert_eq!(app.args.mode, Mode::Phase);
    assert_eq!(app.args.backend, Backend::Auto);
    assert_eq!(
        (app.args.low, app.args.high, app.args.gain, app.args.levels),
        (0.4, 3., 20., 4)
    );
}

fn wait(app: &mut App, ctx: &Context) {
    wait_until_idle(app, ctx);
    if let Status::Error(msg) = &app.status {
        panic!("{msg}");
    }
    if let Some(msg) = app.player.as_ref().and_then(|p| p.error.as_ref()) {
        panic!("{msg}");
    }
}

fn wait_until_idle(app: &mut App, ctx: &Context) {
    let start = Instant::now();
    while app.busy() || app.player.as_ref().is_some_and(|p| p.loading()) {
        app.poll(ctx);
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "timed out waiting for worker"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn temporary_videos() -> Vec<std::path::PathBuf> {
    let prefix = format!("motion-amp-preview-{}-", std::process::id());
    std::fs::read_dir(std::env::temp_dir())
        .unwrap()
        .filter_map(|entry| {
            let entry = entry.ok()?;
            entry
                .file_name()
                .to_string_lossy()
                .starts_with(&prefix)
                .then(|| entry.path())
        })
        .collect()
}

fn drag_playhead(ctx: &Context, app: &mut App, from: f32, to: f32) {
    let press = |x, pressed| Event::PointerButton {
        pos: pos2(x, 484.),
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    for events in [
        vec![Event::PointerMoved(pos2(from, 484.)), press(from, true)],
        vec![Event::PointerMoved(pos2(to, 484.))],
        vec![press(to, false)],
    ] {
        render(ctx, app, SIZE, events, None);
    }
}

fn wheel(ctx: &Context, app: &mut App, pos: Pos2, lines: f32) -> Vec<Rect> {
    let events = vec![
        Event::PointerMoved(pos),
        Event::MouseWheel {
            unit: MouseWheelUnit::Line,
            delta: vec2(0., lines),
            modifiers: Modifiers::NONE,
        },
    ];
    video_rects(ctx, app, events)
}

fn drag_video(
    ctx: &Context,
    app: &mut App,
    button: PointerButton,
    from: Pos2,
    offset: Vec2,
) -> Vec<Rect> {
    let press = |pos, pressed| Event::PointerButton {
        pos,
        button,
        pressed,
        modifiers: Modifiers::NONE,
    };
    video_rects(ctx, app, vec![Event::PointerMoved(from), press(from, true)]);
    for fraction in [0.25, 0.75] {
        video_rects(
            ctx,
            app,
            vec![Event::PointerMoved(from + offset * fraction)],
        );
    }
    let to = from + offset;
    video_rects(ctx, app, vec![Event::PointerMoved(to), press(to, false)])
}

// Inspect the actual video quads on the event's own frame, before repaint.
fn video_rects(ctx: &Context, app: &mut App, events: Vec<Event>) -> Vec<Rect> {
    let player = app.player.as_ref().unwrap();
    let id = player.texture.as_ref().unwrap().id();
    let count = if player.output().is_some() { 2 } else { 1 };
    let (out, action) = render(ctx, app, SIZE, events, None);
    assert!(action.is_none());
    let mut images = Vec::new();
    for shape in out.shapes {
        if let Shape::Mesh(mesh) = shape.shape
            && mesh.texture_id == id
        {
            let i = images.len() as f32;
            let h = 1. / count as f32;
            assert_eq!(mesh.vertices[0].uv, pos2(0., i * h));
            assert_eq!(mesh.vertices[3].uv, pos2(1., (i + 1.) * h));
            let image = mesh.calc_bounds();
            if count == 2 {
                assert!(shape.clip_rect.height() <= 165.);
            }
            images.push(image);
        }
    }
    assert_eq!(images.len(), count);
    if count == 2 {
        let expected = images[0].translate(vec2(0., 173.));
        assert!(images[1].min.distance(expected.min) < 0.001);
        assert!(images[1].max.distance(expected.max) < 0.001);
    }
    images
}

#[test]
#[ignore = "requires local FFmpeg, ffprobe and a Vulkan adapter"]
fn video_workflow_offscreen() {
    let dir = std::path::Path::new("target").join(format!("gui-test-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let dir = std::path::absolute(dir).unwrap();
    eprintln!("Offscreen test directory {}", dir.display());
    let src = dir.join("Moving test chart.mp4");
    let status = std::process::Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=480x270:rate=30",
            "-frames:v",
            "75",
            "-c:v",
            "libx264",
        ])
        .arg(&src)
        .status()
        .unwrap();
    assert!(status.success());
    let mut renderer = Renderer::new();
    let ctx = Context::default();
    view::configure(&ctx);
    let mut app = App::default();
    let mut save = |app: &mut App, name: &str, size, drop| {
        let (out, _) = render(&ctx, app, size, vec![], drop);
        renderer.save(&ctx, out, &dir.join(name));
    };
    save(&mut app, "empty.png", SIZE, None);
    save(&mut app, "loading.png", SIZE, Some(src.clone()));
    wait(&mut app, &ctx);
    assert_eq!(
        app.player
            .as_ref()
            .unwrap()
            .texture
            .as_ref()
            .unwrap()
            .size(),
        [480, 270]
    );
    assert_eq!(app.args.input, src);
    save(&mut app, "loaded.png", SIZE, None);
    save(&mut app, "small.png", SMALL, None);
    save(&mut app, "loaded.png", SIZE, None);
    let center = pos2(307., 293.);
    let fit = wheel(&ctx, &mut app, center, 0.)[0];
    assert!(wheel(&ctx, &mut app, center, 1.)[0].width() > fit.width());
    assert_eq!(wheel(&ctx, &mut app, center, -1.)[0], fit);
    assert_eq!(click(&ctx, &mut app, 530., 100.), Some(Action::Browse));
    assert_eq!(click(&ctx, &mut app, 540., 560.), None);
    assert!(
        app.save_as(|_| panic!("No preview should be savable"))
            .is_err()
    );
    click(&ctx, &mut app, 294., 484.);
    wait(&mut app, &ctx);
    let middle = app.player.as_ref().unwrap().position;
    assert!((34..=40).contains(&middle), "frame {middle}");
    save(&mut app, "source-seek.png", SIZE, None);
    let out = dir.join("Amplified chart.mp4");
    let expected = motion_amp::output_path(&src, Mode::Color);
    let original = std::fs::read(&src).unwrap();
    app.args.high = 15.;
    assert!(app.check().is_err());
    assert_eq!(click(&ctx, &mut app, 891., 631.), None);
    app.args.high = 2.5;
    app.args.low = 0.6;
    app.args.gain = 10.;
    app.args.levels = 3;
    click(&ctx, &mut app, 901., 144.);
    assert_eq!(app.args.mode, Mode::Color);
    assert_eq!(click(&ctx, &mut app, 891., 631.), Some(Action::Start));
    app.start().unwrap();
    save(&mut app, "processing.png", SIZE, None);
    wait(&mut app, &ctx);
    assert!(app.saved_path().is_none());
    let temp = app.player.as_ref().unwrap().output().unwrap().to_owned();
    assert_eq!(temp.parent(), Some(std::env::temp_dir().as_path()));
    assert_eq!(temporary_videos(), std::slice::from_ref(&temp));
    assert!(!expected.exists() && !out.exists());
    let count_videos = || {
        std::fs::read_dir(&dir)
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .path()
                    .extension()
                    .is_some_and(|ext| ext == "mp4")
            })
            .count()
    };
    assert_eq!(count_videos(), 1);
    let info = media::probe(&temp).unwrap();
    assert_eq!((info.width, info.height, info.frames), (480, 270, Some(75)));
    assert_eq!(info.fps, 30.);
    let player = app.player.as_ref().unwrap();
    assert_eq!(player.frames, Some(75));
    assert_eq!(player.position, middle);
    assert_eq!(player.texture.as_ref().unwrap().size(), [480, 540]);
    save(&mut app, "comparison.png", vec2(1016., 800.), None);
    save(&mut app, "comparison-small.png", SMALL, None);
    save(&mut app, "preview.png", SIZE, None);
    let full = wheel(&ctx, &mut app, pos2(90., 200.), 0.);
    let shift = vec2(36., -24.);
    let primary = PointerButton::Primary;
    assert_eq!(
        drag_video(&ctx, &mut app, primary, full[0].center(), shift),
        full
    );
    for outside in [pos2(90., 200.), pos2(300., 293.), pos2(700., 300.)] {
        assert_eq!(wheel(&ctx, &mut app, outside, 2.), full);
    }
    let anchor = vec2(0.7, 0.65);
    let lower = full[1].lerp_inside(anchor);
    let zoomed = wheel(&ctx, &mut app, lower, 4.);
    assert!(zoomed[1].width() > full[1].width() * 2.);
    assert!(lower.distance(zoomed[1].lerp_inside(anchor)) < 0.001);
    save(&mut app, "zoom-processed.png", SIZE, None);
    let upper = full[0].center();
    let point = (upper - zoomed[0].min) / zoomed[0].size();
    let closer = wheel(&ctx, &mut app, upper, 1.);
    assert!(closer[0].width() > zoomed[0].width());
    assert!(upper.distance(closer[0].lerp_inside(point)) < 0.001);
    save(&mut app, "zoom-original.png", SIZE, None);
    save(&mut app, "zoom-small.png", SMALL, None);
    assert_eq!(wheel(&ctx, &mut app, upper, 0.), closer);
    assert_eq!(
        drag_video(&ctx, &mut app, PointerButton::Secondary, lower, shift),
        closer
    );
    let panned = drag_video(&ctx, &mut app, primary, lower, shift);
    for (before, after) in closer.iter().zip(&panned) {
        assert!(after.min.distance(before.min + shift) < 0.001);
        assert!(after.max.distance(before.max + shift) < 0.001);
    }
    save(&mut app, "pan-processed.png", SIZE, None);
    let back = drag_video(&ctx, &mut app, primary, upper, -shift);
    assert!(back[0].min.distance(closer[0].min) < 0.001);
    assert_eq!(
        video_rects(&ctx, &mut app, vec![Event::PointerMoved(lower)]),
        back
    );
    let edge = drag_video(&ctx, &mut app, primary, upper, Vec2::splat(900.));
    assert!(edge[0].min.distance(full[0].min) < 0.001);
    let limit = wheel(&ctx, &mut app, upper, 100.);
    assert!((limit[0].width() / full[0].width() - 16.).abs() < 0.001);
    assert_eq!(wheel(&ctx, &mut app, lower, -100.), full);
    assert_eq!(app.player.as_ref().unwrap().position, middle);
    assert_eq!(click(&ctx, &mut app, 718., 632.), None);
    assert_eq!(click(&ctx, &mut app, 540., 560.), Some(Action::SaveAs));
    app.save_as(|suggested| {
        assert_eq!(suggested, expected);
        Ok(None)
    })
    .unwrap();
    assert!(!app.busy() && app.saved_path().is_none());
    assert_eq!(count_videos(), 1);
    // Saving must use the current preview even if settings have since changed.
    let bytes = std::fs::read(&temp).unwrap();
    app.args.mode = Mode::Eulerian;
    assert_eq!(click(&ctx, &mut app, 540., 560.), Some(Action::SaveAs));
    app.save_as(|suggested| {
        assert_eq!(suggested, expected);
        Ok(Some(out.clone()))
    })
    .unwrap();
    assert!(matches!(app.status, Status::Saving));
    assert_eq!(click(&ctx, &mut app, 540., 560.), None);
    wait(&mut app, &ctx);
    assert_eq!(app.saved_path(), Some(out.as_path()));
    assert!(std::fs::read(&out).unwrap() == bytes);
    assert_eq!(count_videos(), 2);
    assert_eq!(app.player.as_ref().unwrap().output(), Some(temp.as_path()));
    assert_eq!(app.player.as_ref().unwrap().position, middle);
    app.args.mode = Mode::Color;
    save(&mut app, "saved.png", SIZE, None);
    assert_eq!(click(&ctx, &mut app, 718., 632.), Some(Action::Play));
    for (x, expected) in [(43., middle - 1), (113., middle)] {
        click(&ctx, &mut app, x, 484.);
        wait(&mut app, &ctx);
        assert_eq!(app.player.as_ref().unwrap().position, expected);
    }
    click(&ctx, &mut app, 78., 484.);
    let start = Instant::now();
    while app.player.as_ref().unwrap().position < middle + 3 {
        app.poll(&ctx);
        assert!(app.player.as_ref().unwrap().playing);
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(5));
    }
    save(&mut app, "playing.png", SIZE, None);
    let playing_zoom = wheel(&ctx, &mut app, lower, 3.);
    assert!(app.player.as_ref().unwrap().playing);
    assert!(playing_zoom[0].width() > full[0].width());
    click(&ctx, &mut app, 78., 484.);
    let paused = app.player.as_ref().unwrap().position;
    assert!(!app.player.as_ref().unwrap().playing);
    std::thread::sleep(Duration::from_millis(120));
    app.poll(&ctx);
    assert_eq!(app.player.as_ref().unwrap().position, paused);
    drag_playhead(&ctx, &mut app, 300., 208.);
    wait(&mut app, &ctx);
    let sought = app.player.as_ref().unwrap().position;
    assert!((14..=18).contains(&sought), "dragged to {sought}");
    assert!(!app.player.as_ref().unwrap().playing);
    save(&mut app, "scrubbed.png", SIZE, None);
    assert_eq!(wheel(&ctx, &mut app, upper, 0.), playing_zoom);
    click(&ctx, &mut app, 78., 484.);
    wait(&mut app, &ctx);
    drag_playhead(&ctx, &mut app, 208., 427.);
    wait(&mut app, &ctx);
    assert!(app.player.as_ref().unwrap().playing);
    assert!(app.player.as_ref().unwrap().position >= 66);
    let start = Instant::now();
    while app.player.as_ref().unwrap().playing {
        app.poll(&ctx);
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(app.player.as_ref().unwrap().position, 74);
    save(&mut app, "end.png", SIZE, None);
    click(&ctx, &mut app, 78., 484.);
    wait(&mut app, &ctx);
    assert_eq!(app.player.as_ref().unwrap().position, 0);
    assert!(app.player.as_ref().unwrap().playing);
    for rejected in [out.clone(), src.clone(), dir.join("wrong.avi")] {
        app.save_as(|_| Ok(Some(rejected))).unwrap();
        wait_until_idle(&mut app, &ctx);
        assert!(matches!(app.status, Status::Error(_)));
    }
    assert!(!dir.join("wrong.avi").exists());
    assert!(std::fs::read(&src).unwrap() == original);
    assert!(std::fs::read(&out).unwrap() == bytes);
    assert!(temp.is_file());
    app.player.as_mut().unwrap().toggle();
    app.args.backend = Backend::Cpu;
    app.start().unwrap();
    assert!(!app.player.as_ref().unwrap().playing);
    // Register the Cancel button in the current layout before targeting it.
    render(&ctx, &mut app, SIZE, vec![], None);
    let start = Instant::now();
    while matches!(app.status, Status::Running { count: 0, .. }) {
        app.poll(&ctx);
        assert!(start.elapsed() < Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(click(&ctx, &mut app, 891., 631.), Some(Action::Cancel));
    app.cancel();
    wait(&mut app, &ctx);
    assert!(matches!(app.status, Status::Cancelled));
    assert_eq!(temporary_videos(), std::slice::from_ref(&temp));
    assert_eq!(app.player.as_ref().unwrap().output(), Some(temp.as_path()));
    render(&ctx, &mut app, SMALL, vec![], None);
    click_at_size(&ctx, &mut app, SMALL, 213., 318.);
    wait(&mut app, &ctx);
    assert!((36..=38).contains(&app.player.as_ref().unwrap().position));
    app.args.backend = Backend::Auto;
    app.start().unwrap();
    wait(&mut app, &ctx);
    let second = app.player.as_ref().unwrap().output().unwrap().to_owned();
    assert_eq!(wheel(&ctx, &mut app, upper, 0.), playing_zoom);
    assert!(!temp.exists());
    assert_eq!(temporary_videos(), std::slice::from_ref(&second));
    assert!(app.saved_path().is_none());
    assert_eq!(count_videos(), 2);
    app.player.as_mut().unwrap().toggle();
    wait(&mut app, &ctx);
    app.load(out.clone());
    wait(&mut app, &ctx);
    assert!(app.player.as_ref().unwrap().output().is_none());
    assert_eq!(wheel(&ctx, &mut app, center, 0.)[0], fit);
    assert!(!second.exists());
    app.start().unwrap();
    wait(&mut app, &ctx);
    assert_eq!(temporary_videos().len(), 1);
    app.player.as_mut().unwrap().toggle();
    wait(&mut app, &ctx);
    drop(app);
    assert!(temporary_videos().is_empty());
    assert_eq!(count_videos(), 2);
    assert!(std::fs::read(&src).unwrap() == original);
    assert!(std::fs::read(&out).unwrap() == bytes);
}
