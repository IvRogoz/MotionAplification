use crate::{dialog, player::Player, view};
use anyhow::{Context, Result, ensure};
use eframe::egui;
use motion_amp::{Args, Backend, Mode, media, output_path, process, validate};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    Browse,
    SaveAs,
    Play,
    Start,
    Cancel,
}

pub enum Status {
    Idle,
    Loading,
    Running {
        started: Instant,
        count: usize,
        total: Option<usize>,
        cancel: Arc<AtomicBool>,
    },
    Saving,
    Cancelled,
    Error(String),
}

enum Event {
    Loaded(media::Info),
    Progress(usize, Option<usize>),
    Preview(Preview, usize),
    Saved(PathBuf),
    Cancelled,
    Error(String),
}

// Only a successfully encoded temporary file ever acquires this owner.
// The encoder already cleans up its own partial files on cancellation.
pub struct Preview {
    path: PathBuf,
    mode: Mode,
    pub seconds: f32,
    pub saved: Option<PathBuf>,
}

impl Drop for Preview {
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_file(&self.path)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!(
                "Could not remove temporary preview {}: {error}",
                self.path.display()
            );
        }
    }
}

pub struct App {
    pub args: Args,
    pub info: Option<media::Info>,
    pub player: Option<Player>,
    pub zoom: view::PreviewZoom,
    // Drop the player and its FFmpeg reader before the temporary file.
    pub preview: Option<Preview>,
    pub status: Status,
    events: Option<mpsc::Receiver<Event>>,
    closing: bool,
}

impl Default for App {
    fn default() -> Self {
        Self {
            args: Args {
                input: PathBuf::new(),
                output: None,
                mode: Mode::Phase,
                backend: Backend::Auto,
                gain: 20.,
                levels: 4,
                low: 0.4,
                high: 3.,
            },
            info: None,
            player: None,
            zoom: view::PreviewZoom::default(),
            preview: None,
            status: Status::Idle,
            events: None,
            closing: false,
        }
    }
}

impl App {
    pub fn busy(&self) -> bool {
        matches!(
            self.status,
            Status::Loading | Status::Running { .. } | Status::Saving
        )
    }

    pub fn saved_path(&self) -> Option<&Path> {
        self.preview.as_ref()?.saved.as_deref()
    }

    pub fn reset(&mut self) {
        if self.busy() {
            return;
        }
        self.args = Args {
            input: self.args.input.clone(),
            ..Self::default().args
        };
    }

    pub fn effective_args(&self) -> Args {
        let mut args = self.args.clone();
        if matches!(args.mode, Mode::Eulerian | Mode::ZeroPhase) {
            args.backend = Backend::Cpu;
        }
        args
    }

    pub fn check(&self) -> Result<()> {
        let Some(info) = self.info.as_ref() else {
            anyhow::bail!("Choose a video to start.")
        };
        validate(&self.effective_args(), info)
    }

    pub fn load(&mut self, path: PathBuf) {
        if self.busy() {
            return;
        }
        self.args.input = path.clone();
        self.args.output = None;
        self.info = None;
        self.player = None;
        self.zoom = view::PreviewZoom::default();
        self.preview = None;
        self.status = Status::Loading;
        let (tx, rx) = mpsc::channel();
        self.events = Some(rx);
        std::thread::spawn(move || {
            let event = match media::probe(&path) {
                Ok(info) => Event::Loaded(info),
                Err(err) => Event::Error(format!("{err:#}")),
            };
            let _ = tx.send(event);
        });
    }

    pub fn save_as(&mut self, pick: impl FnOnce(&Path) -> Result<Option<PathBuf>>) -> Result<()> {
        ensure!(!self.busy(), "A video operation is already in progress.");
        let preview = self
            .preview
            .as_ref()
            .context("Amplify a video before saving.")?;
        let suggested = output_path(&self.args.input, preview.mode);
        let Some(path) = pick(&suggested)? else {
            return Ok(());
        };
        let source = preview.path.clone();
        if let Some(player) = &mut self.player {
            player.pause();
        }
        self.status = Status::Saving;
        let (tx, rx) = mpsc::channel();
        self.events = Some(rx);
        std::thread::spawn(move || {
            let event = match media::save_preview(&source, &path) {
                Ok(()) => Event::Saved(path),
                Err(error) => Event::Error(format!("{error:#}")),
            };
            let _ = tx.send(event);
        });
        Ok(())
    }

    pub fn start(&mut self) -> Result<()> {
        ensure!(!self.busy(), "Already processing a video.");
        self.check()?;
        if let Some(player) = &mut self.player {
            player.pause();
        }
        let mut args = self.effective_args();
        // process() reserves this new path exclusively, including on collision.
        let id = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        args.output = Some(std::env::temp_dir().join(format!(
            "motion-amp-preview-{}-{id}.mp4",
            std::process::id()
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let started = Instant::now();
        self.status = Status::Running {
            started,
            count: 0,
            total: self.info.as_ref().and_then(|i| i.frames),
            cancel: cancel.clone(),
        };
        let (tx, rx) = mpsc::channel();
        self.events = Some(rx);
        std::thread::spawn(move || {
            let mut last = Instant::now();
            let mut frames = 0;
            let result = process(&args, |count, total| {
                frames = count;
                if cancel.load(Ordering::Relaxed) {
                    return false;
                }
                if count == 1
                    || Some(count) == total
                    || last.elapsed() >= Duration::from_millis(100)
                {
                    last = Instant::now();
                    return tx.send(Event::Progress(count, total)).is_ok();
                }
                true
            });
            let event = match result {
                Ok(path) => Event::Preview(
                    Preview {
                        path,
                        mode: args.mode,
                        seconds: started.elapsed().as_secs_f32(),
                        saved: None,
                    },
                    frames,
                ),
                Err(_) if cancel.load(Ordering::Relaxed) => Event::Cancelled,
                Err(err) => Event::Error(format!("{err:#}")),
            };
            let _ = tx.send(event);
        });
        Ok(())
    }

    pub fn cancel(&self) {
        if let Status::Running { cancel, .. } = &self.status {
            cancel.store(true, Ordering::Relaxed);
        }
    }

    pub fn poll(&mut self, ctx: &egui::Context) {
        while let Some(rx) = &self.events {
            let event = match rx.try_recv() {
                Ok(event) => event,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    Event::Error("The processing worker stopped unexpectedly.".into())
                }
            };
            match event {
                Event::Progress(n, total_frames) => {
                    if let Status::Running { count, total, .. } = &mut self.status {
                        *count = n;
                        *total = total_frames;
                    }
                    continue;
                }
                Event::Loaded(info) => {
                    self.player = Some(Player::new(self.args.input.clone(), &info));
                    self.info = Some(info);
                    self.status = Status::Idle;
                }
                Event::Preview(preview, frames) => {
                    if matches!(&self.status, Status::Running {cancel, ..} if cancel.load(Ordering::Relaxed))
                    {
                        self.status = Status::Cancelled;
                    } else {
                        if let Some(player) = &mut self.player {
                            player.compare(preview.path.clone(), frames);
                        }
                        self.preview = Some(preview);
                        self.status = Status::Idle;
                    }
                }
                Event::Saved(path) => {
                    if let Some(preview) = &mut self.preview {
                        preview.saved = Some(path);
                    }
                    self.status = Status::Idle;
                }
                Event::Cancelled => self.status = Status::Cancelled,
                Event::Error(err) => self.status = Status::Error(err),
            }
            self.events = None;
        }
        if let Some(player) = &mut self.player {
            player.poll(ctx);
        }
    }

    fn perform(&mut self, action: Action, frame: &eframe::Frame) -> Result<()> {
        match action {
            Action::Browse => {
                if let Some(path) = dialog::pick(frame, None)? {
                    self.load(path);
                }
            }
            Action::SaveAs => self.save_as(|suggested| dialog::pick(frame, Some(suggested)))?,
            Action::Start => self.start()?,
            Action::Cancel => self.cancel(),
            Action::Play => {
                if let Some(path) = self.saved_path() {
                    dialog::play(frame, path)?;
                }
            }
        }
        Ok(())
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.poll(ctx);
        // Cancel amplification, but let a requested file copy finish on close.
        if ctx.input(|i| i.viewport().close_requested())
            && matches!(self.status, Status::Running { .. } | Status::Saving)
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.closing = true;
            self.cancel();
        }
        if self.closing && !self.busy() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if let Some(action) = view::draw(self, ctx) {
            if let Err(err) = self.perform(action, frame) {
                self.status = Status::Error(format!("{err:#}"));
            }
            ctx.request_repaint();
        }
        if self.busy() {
            ctx.request_repaint_after(Duration::from_millis(60));
        }
    }
}
