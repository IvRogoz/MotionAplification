mod eulerian;
mod gpu;
pub mod media;
mod phase;

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, ValueEnum};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
pub enum Mode {
    /// Grayscale Riesz phase magnification (amp2.py).
    Phase,
    /// Independent Riesz phase magnification of each color channel (ampPhase.py).
    Color,
    /// Color Eulerian magnification with a causal, streaming filter (ampLFilter.py).
    Eulerian,
    /// Color Eulerian magnification with forward/backward filtering (ampEul.py).
    ZeroPhase,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
pub enum Backend {
    Auto,
    Gpu,
    Cpu,
}

#[derive(Parser, Clone, Debug)]
#[command(
    version,
    about = "Amplify small motions in a local video. Requires ffmpeg and ffprobe on PATH."
)]
pub struct Args {
    /// Source video.
    pub input: PathBuf,
    /// New MP4 file. Defaults to a numbered filename beside the input.
    pub output: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = Mode::Phase)]
    pub mode: Mode,
    /// Auto uses Vulkan for phase modes when available. Eulerian modes use the CPU.
    #[arg(long, value_enum, default_value_t = Backend::Auto)]
    pub backend: Backend,
    /// Magnification factor.
    #[arg(long, default_value_t = 20.0)]
    pub gain: f32,
    /// Lower frequency in Hz.
    #[arg(long, default_value_t = 0.4)]
    pub low: f64,
    /// Upper frequency in Hz, below half the frame rate.
    #[arg(long, default_value_t = 3.0)]
    pub high: f64,
    /// Number of Laplacian detail levels (1 to 8).
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(1..=8))]
    pub levels: u8,
}

#[derive(Debug, Copy, Clone)]
struct Filter {
    b0: f32,
    a1: f32,
    a2: f32,
}

impl Filter {
    // Prewarp both edges and bilinearly transform the order-one Butterworth
    // bandpass. The remaining numerator coefficients are 0 and -b0.
    fn new(fps: f64, low: f64, high: f64) -> Self {
        let w = std::f64::consts::PI / fps;
        let (lo, hi) = ((w * low).tan(), (w * high).tan());
        let d = 1.0 + hi - lo + lo * hi;
        Self {
            b0: ((hi - lo) / d) as f32,
            a1: (2.0 * (lo * hi - 1.0) / d) as f32,
            a2: ((1.0 - hi + lo + lo * hi) / d) as f32,
        }
    }
}

#[derive(Debug, Copy, Clone)]
struct Settings {
    levels: usize,
    gain: f32,
    filter: Filter,
}

enum Processor {
    Gpu(gpu::Gpu),
    Cpu(Vec<phase::Phase>),
    Eulerian(eulerian::Eulerian),
}

impl Processor {
    fn new(args: &Args, info: &media::Info, settings: Settings, planes: usize) -> Result<Self> {
        let (w, h) = (info.width, info.height);
        if matches!(args.mode, Mode::Eulerian | Mode::ZeroPhase) {
            ensure!(
                args.backend != Backend::Gpu,
                "GPU processing is available for phase and color modes"
            );
            eprintln!("CPU Eulerian");
            return Ok(Self::Eulerian(eulerian::Eulerian::new(
                w,
                h,
                settings,
                args.mode == Mode::ZeroPhase,
            )));
        }
        if args.backend != Backend::Cpu {
            match gpu::Gpu::new(w, h, planes, settings) {
                Ok(gpu) => return Ok(Self::Gpu(gpu)),
                Err(err) if args.backend == Backend::Auto => {
                    eprintln!("GPU initialization failed ({err:#}). Falling back to CPU.")
                }
                Err(err) => return Err(err),
            }
        }
        eprintln!("CPU Riesz");
        Ok(Self::Cpu(
            (0..planes)
                .map(|_| phase::Phase::new(w, h, settings))
                .collect(),
        ))
    }

    fn run(
        &mut self,
        input: &mut dyn Read,
        output: &mut (impl Write + Send),
        info: &media::Info,
        planes: usize,
        progress: &mut impl FnMut(usize, Option<usize>) -> bool,
    ) -> Result<usize> {
        let size = info.width * info.height;
        let mut frame = vec![0; planes * size];
        let mut result = vec![0; frame.len()];
        let mut n = 0usize;
        // A bounded queue overlaps encoding with the next frame and reuses the
        // buffers. Filter state is always advanced in presentation order.
        std::thread::scope(|scope| {
            let (send, ready) = mpsc::sync_channel::<Vec<u8>>(2);
            let (recycle, free) = mpsc::channel();
            let writer = scope.spawn(move || -> io::Result<()> {
                for buf in ready {
                    output.write_all(&buf)?;
                    let _ = recycle.send(buf);
                }
                Ok(())
            });
            let work = (|| -> Result<()> {
                let mut emit = |pixels: &[u8]| -> io::Result<()> {
                    let mut buf = free.try_recv().unwrap_or_default();
                    buf.clear();
                    buf.extend_from_slice(pixels);
                    send.send(buf).map_err(|_| io::ErrorKind::BrokenPipe.into())
                };
                loop {
                    let len = input.read(&mut frame)?;
                    if len == 0 {
                        break;
                    }
                    input
                        .read_exact(&mut frame[len..])
                        .context("incomplete decoded frame")?;
                    match self {
                        Self::Eulerian(e) => e.push(&frame, &mut emit)?,
                        Self::Gpu(gpu) => {
                            gpu.process(&frame, &mut result)?;
                            emit(&result)?;
                        }
                        Self::Cpu(cpu) => {
                            for ((p, src), dst) in cpu
                                .iter_mut()
                                .zip(frame.chunks_exact(size))
                                .zip(result.chunks_exact_mut(size))
                            {
                                p.process(src, dst);
                            }
                            emit(&result)?;
                        }
                    }
                    n += 1;
                    ensure!(progress(n, info.frames), "processing cancelled");
                }
                ensure!(n > 0, "input contained no decodable video frames");
                if let Self::Eulerian(e) = self {
                    e.finish(&mut |pixels| {
                        if !progress(n, info.frames) {
                            return Err(io::Error::other("processing cancelled"));
                        }
                        emit(pixels)
                    })?;
                }
                Ok(())
            })();
            drop(send);
            writer
                .join()
                .expect("encoder writer panicked")
                .context("writing to FFmpeg")?;
            work
        })?;
        Ok(n)
    }
}

pub fn output_path(input: &Path, mode: Mode) -> PathBuf {
    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
    let tail = stem.split_once("full").map_or(&*stem, |(_, rest)| rest);
    let prefix = if matches!(mode, Mode::Eulerian | Mode::ZeroPhase) {
        "ampEul"
    } else {
        "amp"
    };
    for n in 0u64.. {
        let path = input.with_file_name(format!("{prefix}_{tail}_{n}.mp4"));
        if !path.exists() {
            return path;
        }
    }
    unreachable!()
}

pub fn validate(args: &Args, info: &media::Info) -> Result<()> {
    ensure!(
        args.gain.is_finite() && args.gain >= 0.0,
        "gain must be finite and nonnegative"
    );
    ensure!(
        info.width <= 32768 && info.height <= 32768 && info.width * info.height <= 134_217_728,
        "input dimensions exceed supported buffer sizes"
    );
    ensure!(
        0.0 < args.low && args.low < args.high && args.high < info.fps / 2.0,
        "expected 0 < low < high < {:.4} Hz for this video",
        info.fps / 2.0
    );
    ensure!(
        (1..=8).contains(&args.levels),
        "levels must be between 1 and 8"
    );
    ensure!(
        !(matches!(args.mode, Mode::Eulerian | Mode::ZeroPhase) && args.backend == Backend::Gpu),
        "GPU processing is available for phase and color modes"
    );
    let filter = Filter::new(info.fps, args.low, args.high);
    ensure!(
        filter.b0 > 0.0 && filter.a2.abs() < 1.0 && filter.a1.abs() < 1.0 + filter.a2,
        "frequency range too narrow for this frame rate"
    );
    if let Some(path) = &args.output
        && !path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
    {
        bail!("output must have an .mp4 extension");
    }
    Ok(())
}

pub fn process(
    args: &Args,
    mut progress: impl FnMut(usize, Option<usize>) -> bool,
) -> Result<PathBuf> {
    let info = media::probe(&args.input)?;
    validate(args, &info)?;
    let settings = Settings {
        levels: args.levels.into(),
        gain: args.gain,
        filter: Filter::new(info.fps, args.low, args.high),
    };
    let path = args
        .output
        .clone()
        .unwrap_or_else(|| output_path(&args.input, args.mode));
    let (format, planes) = match args.mode {
        Mode::Phase => (media::Format::Gray, 1),
        Mode::Color => (media::Format::Planar, 3),
        _ => (media::Format::Rgb, 3),
    };
    eprintln!(
        "{}x{}  {:.3} fps  {:?}  {}x  {}–{} Hz  {} levels",
        info.width, info.height, info.fps, args.mode, args.gain, args.low, args.high, args.levels
    );
    let mut processor = Processor::new(args, &info, settings, planes)?;
    media::transcode(&args.input, &path, &info, format, |input, output| {
        processor.run(input, output, &info, planes, &mut progress)?;
        Ok(())
    })?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn filter_matches_scipy_butter() {
        let f = Filter::new(30., 0.4, 3.);
        assert!((f.b0 - 0.21826448).abs() < 1e-7);
        assert!((f.a1 + 1.52146).abs() < 1e-6);
        assert!((f.a2 - 0.563471).abs() < 1e-7);
    }
}
