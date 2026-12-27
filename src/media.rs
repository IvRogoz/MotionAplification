use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    fs::{self, File, OpenOptions},
    io::Read,
    path::Path,
    process::{Child, ChildStdin, Command, Stdio},
};

#[derive(Clone, Copy, Debug)]
pub enum Format {
    Gray,
    Planar,
    Rgb,
}

#[derive(Clone, Debug)]
pub struct Info {
    pub width: usize,
    pub height: usize,
    pub fps: f64,
    pub frames: Option<usize>,
    /// Best available length before decoding formats that omit nb_frames.
    pub duration: Option<f64>,
    /// Whether timestamps are consistent enough for fast preview seeking.
    pub seek_by_time: bool,
    pub fps_ratio: String,
}

fn command(program: &str) -> Command {
    let mut command = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    command
}

pub fn probe(input: &Path) -> Result<Info> {
    ensure!(input.is_file(), "No input file at {}", input.display());
    let result = command("ffprobe")
        .args(["-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0"])
        .args(["-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration:format=duration:stream_side_data=rotation:stream_tags=rotate",
            "-of", "json", "-i"])
        .arg(std::path::absolute(input)?)
        .output()
        .context("Could not start ffprobe")?;
    ensure!(
        result.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&result.stderr).trim()
    );
    let metadata: Value = serde_json::from_slice(&result.stdout)?;
    let stream = &metadata["streams"][0];
    let mut width = stream["width"].as_u64().context("No video width")? as usize;
    let mut height = stream["height"].as_u64().context("No video height")? as usize;
    ensure!(width > 0 && height > 0, "Invalid video dimensions");

    // FFmpeg autorotates the decoded pixels before writing the raw stream.
    let rotation = stream["side_data_list"]
        .as_array()
        .and_then(|items| items.iter().find_map(|s| s["rotation"].as_i64()))
        .or_else(|| stream["tags"]["rotate"].as_str()?.parse().ok())
        .unwrap_or(0);
    if rotation.rem_euclid(180) == 90 {
        std::mem::swap(&mut width, &mut height);
    }

    let (fps_ratio, fps) = ["avg_frame_rate", "r_frame_rate"]
        .iter()
        .find_map(|key| {
            let rate = stream[*key].as_str()?;
            let (num, den) = rate.split_once('/')?;
            let fps = num.parse::<u32>().ok()? as f64 / den.parse::<u32>().ok()? as f64;
            (fps.is_finite() && fps > 0.0).then(|| (rate.to_owned(), fps))
        })
        .context("No valid video frame rate")?;
    let frames = stream["nb_frames"]
        .as_str()
        .and_then(|n| n.parse().ok())
        .filter(|&n| n > 0);
    let duration = [&stream["duration"], &metadata["format"]["duration"]]
        .into_iter()
        .find_map(|s| {
            s.as_str()?
                .parse::<f64>()
                .ok()
                .filter(|n| n.is_finite() && *n > 0.0)
        });
    // Some containers repeat the nominal rate even for variable-frame-rate
    // video. Require an independent frame count that agrees with the length.
    let seek_by_time = stream["avg_frame_rate"] == stream["r_frame_rate"]
        && stream["avg_frame_rate"].as_str() == Some(fps_ratio.as_str())
        && frames
            .zip(duration)
            .is_some_and(|(n, d)| (d * fps - n as f64).abs() < 0.25);
    Ok(Info {
        width,
        height,
        fps,
        frames,
        duration,
        seek_by_time,
        fps_ratio,
    })
}

// Dropping Child alone leaves FFmpeg running if the other process or the callback fails.
struct Process(Child);

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Output<'a>(&'a Path, Option<File>);

impl Drop for Output<'_> {
    fn drop(&mut self) {
        if let Some(file) = self.1.take() {
            drop(file);
            let _ = fs::remove_file(self.0);
        }
    }
}

// Both the encoder and Save as reserve a new local file. Dropping the
// reservation before committing removes only that incomplete file.
fn reserve(output: &Path) -> Result<Output<'_>> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use std::path::{Component, Prefix};
        ensure!(
            matches!(output.components().next(), Some(Component::Prefix(p))
            if matches!(p.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_))),
            "Expected a local output file"
        );
        options.share_mode(3); // Allow reads and writes but prevent replacement.
    }
    let file = options.open(output).with_context(|| {
        format!(
            "Cannot create {} (existing files are protected)",
            output.display()
        )
    })?;
    Ok(Output(output, Some(file)))
}

pub fn save_preview(source: &Path, destination: &Path) -> Result<()> {
    ensure!(
        destination
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4")),
        "Choose a filename ending in .mp4."
    );
    let mut input = File::open(source).context("Could not read the temporary preview")?;
    let path = std::path::absolute(destination)?;
    let mut pending = reserve(&path)?;
    let file = pending.1.as_mut().unwrap();
    std::io::copy(&mut input, file).context("Could not copy the preview")?;
    file.sync_all()
        .context("Could not finish saving the video")?;
    pending.1.take();
    Ok(())
}

pub fn transcode(
    input: &Path,
    output: &Path,
    info: &Info,
    format: Format,
    run: impl FnOnce(&mut dyn Read, &mut ChildStdin) -> Result<()>,
) -> Result<()> {
    let pixel_format = match format {
        Format::Gray => "gray",
        Format::Planar => "gbrp",
        Format::Rgb => "rgb24",
    };
    let subsampling = if info.width.is_multiple_of(2) && info.height.is_multiple_of(2) {
        "yuv420p"
    } else {
        "yuv444p"
    };

    let output = std::path::absolute(output)?;
    let mut pending = reserve(&output)?;

    let mut decoder = Process(
        command("ffmpeg")
            .args(["-nostdin", "-v", "error", "-xerror"])
            .args(["-protocol_whitelist", "file", "-i"])
            .arg(std::path::absolute(input)?)
            .args(["-map", "0:v:0", "-fps_mode", "passthrough"])
            .args(["-pix_fmt", pixel_format, "-f", "rawvideo", "pipe:1"])
            .stdout(Stdio::piped())
            .spawn()
            .context("Could not start FFmpeg decoder")?,
    );
    let mut encoder = Process(
        command("ffmpeg")
            .args(["-nostdin", "-v", "error", "-xerror", "-f", "rawvideo"])
            .args(["-pixel_format", pixel_format, "-video_size"])
            .arg(format!("{}x{}", info.width, info.height))
            .args(["-framerate", &info.fps_ratio, "-i", "pipe:0", "-an"])
            .args(["-c:v", "libx264", "-preset", "veryfast", "-crf", "16"])
            .args(["-pix_fmt", subsampling, "-f", "mp4", "-y"])
            .arg(&output)
            .stdin(Stdio::piped())
            .spawn()
            .context("Could not start FFmpeg encoder")?,
    );

    let mut reader = decoder.0.stdout.take().context("Missing decoder pipe")?;
    let mut writer = encoder.0.stdin.take().context("Missing encoder pipe")?;
    if let Err(error) = run(&mut reader, &mut writer) {
        // On cancellation stop both processes before dropping the pipes. This
        // avoids a misleading decoder write error while unwinding the job.
        drop(decoder);
        drop(encoder);
        return Err(error);
    }
    drop(writer);
    drop(reader);
    let decoded = decoder.0.wait()?;
    ensure!(decoded.success(), "FFmpeg decoder exited with {decoded}");
    let encoded = encoder.0.wait()?;
    ensure!(encoded.success(), "FFmpeg encoder exited with {encoded}");
    pending.1.take();
    Ok(())
}
