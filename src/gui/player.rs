//! Silent, frame-indexed playback. Source and result share a decoded image,
//! a clock and a playhead, so neither view can advance without the other.
use anyhow::{Context, Result, ensure};
use eframe::egui::{ColorImage, Context as EguiContext, TextureHandle, TextureOptions};
use motion_amp::media::Info;
use std::io::Read;
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, Weak, mpsc};
use std::time::{Duration, Instant};

#[derive(Clone)]
struct Clip {
    input: PathBuf,
    output: Option<PathBuf>,
    fps: f64,
    seek_by_time: bool,
    size: [usize; 2],
}

struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Decoder {
    frames: mpsc::Receiver<Result<ColorImage>>,
    // The worker has only a weak reference. Dropping this decoder interrupts
    // even a long seek, and its queued images cannot enter the new timeline.
    _process: Arc<Mutex<Option<Running>>>,
    // Rust drops fields in order. Disconnect the queue and stop FFmpeg before
    // joining, so a temporary preview can safely be deleted on Windows.
    _worker: Worker,
    next: usize,
}

struct Worker(Option<std::thread::JoinHandle<()>>);

impl Drop for Worker {
    fn drop(&mut self) {
        if let Some(worker) = self.0.take() {
            let _ = worker.join();
        }
    }
}

impl Decoder {
    fn start(clip: Clip, start: usize, play: bool) -> Self {
        let (tx, frames) = mpsc::sync_channel(3);
        let process = Arc::new(Mutex::new(None));
        let handle = Arc::downgrade(&process);
        let worker = std::thread::spawn(move || {
            if let Err(error) = decode(clip, start, play, handle, &tx) {
                let _ = tx.send(Err(error));
            }
        });
        Self {
            frames,
            _process: process,
            _worker: Worker(Some(worker)),
            next: start,
        }
    }
}

fn decode(
    clip: Clip,
    start: usize,
    play: bool,
    handle: Weak<Mutex<Option<Running>>>,
    tx: &mpsc::SyncSender<Result<ColorImage>>,
) -> Result<()> {
    let [width, height] = clip.size;
    let paired = clip.output.is_some();
    let mut ffmpeg = Command::new("ffmpeg");
    ffmpeg.creation_flags(0x0800_0000).args([
        "-nostdin",
        "-v",
        "error",
        "-filter_complex_threads",
        "2",
    ]);
    let mut graph = String::new();
    for (i, path) in std::iter::once(&clip.input)
        .chain(clip.output.iter())
        .enumerate()
    {
        // The output encoder consumes one frame per decoded source frame.
        // For variable-rate sources trim by index, not by average timestamp.
        let fast_seek = clip.seek_by_time || i == 1;
        if fast_seek && start > 0 {
            ffmpeg
                .arg("-ss")
                .arg(format!("{:.9}", (start as f64 - 0.25) / clip.fps));
        }
        ffmpeg
            .args(["-threads", "2", "-protocol_whitelist", "file", "-i"])
            .arg(std::path::absolute(path)?);
        let skip = if fast_seek { 0 } else { start };
        let name = if paired {
            format!("v{i}")
        } else {
            "preview".into()
        };
        // Identical timestamps based on ordinal keep vstack's frame synchronizer
        // from repeating pictures when the original's timestamps are irregular.
        graph.push_str(&format!("[{i}:v:0]trim=start_frame={skip},scale={width}:{height}:flags=bilinear,setsar=1,format=rgb24,settb=AVTB,setpts=N*1000000/{}[{name}];",clip.fps));
    }
    if paired {
        graph.push_str("[v0][v1]vstack=shortest=1[preview]");
    } else {
        graph.pop();
    }
    ffmpeg.arg("-filter_complex").arg(graph).args([
        "-map",
        "[preview]",
        "-fps_mode",
        "passthrough",
    ]);
    if !play {
        ffmpeg.args(["-frames:v", "1"]);
    }
    let mut process = Running(
        ffmpeg
            .args([
                "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("Could not start FFmpeg for preview")?,
    );
    let mut pipe = process
        .0
        .stdout
        .take()
        .context("Missing FFmpeg preview pipe")?;
    if let Some(owner) = handle.upgrade() {
        *owner.lock().unwrap() = Some(process);
    } else {
        return Ok(());
    }
    let size = [width, height * if paired { 2 } else { 1 }];
    let mut rgb = vec![0u8; size[0] * size[1] * 3];
    let mut any = false;
    loop {
        let read = pipe.read(&mut rgb)?;
        if read == 0 {
            break;
        }
        pipe.read_exact(&mut rgb[read..])
            .context("Incomplete video preview")?;
        any = true;
        if tx.send(Ok(ColorImage::from_rgb(size, &rgb))).is_err() {
            return Ok(());
        }
    }
    if let Some(owner) = handle.upgrade()
        && let Some(mut child) = owner.lock().unwrap().take()
    {
        let status = child.0.wait()?;
        ensure!(
            status.success() && any,
            "Could not decode the preview at frame {}",
            start + 1
        );
    }
    Ok(())
}

pub struct Player {
    clip: Clip,
    pub texture: Option<TextureHandle>,
    pub position: usize,
    pub frames: Option<usize>,
    pub playing: bool,
    pub error: Option<String>,
    decoder: Option<Decoder>,
    clock: Option<(Instant, usize)>,
    resume_on_release: bool,
    last_seek: Option<(usize, Instant)>,
}

impl Player {
    pub fn new(input: PathBuf, info: &Info) -> Self {
        let scale = (960.0 / info.width as f64)
            .min(540.0 / info.height as f64)
            .min(1.0);
        let size = [info.width, info.height].map(|n| ((n as f64 * scale).round() as usize).max(1));
        let clip = Clip {
            input,
            output: None,
            fps: info.fps,
            seek_by_time: info.seek_by_time,
            size,
        };
        let frames = info.frames.or_else(|| {
            info.duration
                .map(|d| ((d * info.fps).round() as usize).max(1))
        });
        let mut player = Self {
            clip,
            texture: None,
            position: 0,
            frames,
            playing: false,
            error: None,
            decoder: None,
            clock: None,
            resume_on_release: false,
            last_seek: None,
        };
        player.request(0, false);
        player
    }

    pub fn compare(&mut self, path: PathBuf, frames: usize) {
        self.last_seek = None;
        self.resume_on_release = false;
        self.clip.output = Some(path);
        self.frames = Some(frames);
        // The source-only texture has different UVs. Never show it split in two.
        self.texture = None;
        self.request(self.position.min(frames.saturating_sub(1)), false);
    }

    pub fn output(&self) -> Option<&std::path::Path> {
        self.clip.output.as_deref()
    }
    pub fn fps(&self) -> f64 {
        self.clip.fps
    }
    pub fn loading(&self) -> bool {
        self.decoder.is_some() && self.clock.is_none()
    }

    fn request(&mut self, position: usize, play: bool) {
        self.decoder = None;
        self.position = position;
        self.error = None;
        self.playing = play;
        self.clock = None;
        self.decoder = Some(Decoder::start(self.clip.clone(), position, play));
    }

    pub fn pause(&mut self) {
        if self.playing {
            // If playback was only just requested, keep the pending first
            // frame so that a quick pause still shows the requested position.
            if self.clock.is_some() {
                self.decoder = None;
            }
            self.clock = None;
            self.playing = false;
        }
        self.resume_on_release = false;
    }

    pub fn toggle(&mut self) {
        if self.playing {
            self.pause();
            return;
        }
        let end = self.frames.is_some_and(|n| self.position + 1 >= n);
        self.request(if end { 0 } else { self.position }, true);
    }

    pub fn seek(&mut self, index: usize, dragging: bool) {
        let index = self
            .frames
            .map_or(index, |n| index.min(n.saturating_sub(1)));
        if self.playing {
            self.pause();
            self.resume_on_release = true;
        }
        self.position = index;
        if dragging {
            // Coalesce pointer events while still showing frames during a drag.
            if self.last_seek.is_none()
                || (!self.loading()
                    && self.last_seek.is_some_and(|(last, t)| {
                        last != index && t.elapsed() >= Duration::from_millis(100)
                    }))
            {
                self.request(index, false);
                self.last_seek = Some((index, Instant::now()));
            }
        } else {
            let requested = self.last_seek.take().is_some_and(|(last, _)| last == index);
            let resume = std::mem::take(&mut self.resume_on_release);
            if !requested || resume || self.error.is_some() {
                self.request(index, resume);
            }
        }
    }

    pub fn poll(&mut self, ctx: &EguiContext) {
        let Some(decoder) = &mut self.decoder else {
            return;
        };
        let now = Instant::now();
        let due = self.clock.map_or(decoder.next, |(t, n)| {
            n + (t.elapsed().as_secs_f64() * self.clip.fps) as usize
        });
        let mut image = None;
        let mut finished = false;
        // Bound each update even when the window was inactive. When late,
        // upload the newest eligible pair rather than every intermediate frame.
        for _ in 0..4 {
            if decoder.next > due {
                break;
            }
            match decoder.frames.try_recv() {
                Ok(Ok(frame)) => {
                    if self.last_seek.is_none() {
                        self.position = decoder.next;
                    }
                    image = Some(frame);
                    self.clock.get_or_insert((now, decoder.next));
                    decoder.next += 1;
                    if !self.playing {
                        finished = true;
                        break;
                    }
                }
                Ok(Err(err)) => {
                    self.error = Some(format!("{err:#}"));
                    finished = true;
                    break;
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    if self.playing && self.clock.is_some() {
                        self.frames = Some(decoder.next);
                    }
                    finished = true;
                    break;
                }
            }
        }
        if let Some(image) = image {
            if let Some(texture) = &mut self.texture {
                texture.set(image, TextureOptions::LINEAR);
            } else {
                self.texture =
                    Some(ctx.load_texture("video preview", image, TextureOptions::LINEAR));
            }
        }
        if finished {
            self.decoder = None;
            self.playing = false;
            self.clock = None;
        } else {
            let delay = self.clock.map_or(0.008, |(t, n)| {
                (decoder.next - n) as f64 / self.clip.fps - t.elapsed().as_secs_f64()
            });
            ctx.request_repaint_after(Duration::from_secs_f64(delay.clamp(0.002, 0.04)));
        }
    }
}

#[cfg(test)]
#[path = "player_tests.rs"]
mod tests;
