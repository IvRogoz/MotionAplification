use super::*;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

const WIDTH: usize = 32;
const HEIGHT: usize = 24;
const COUNT: usize = 12;
static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

struct Fixtures(PathBuf);

impl Fixtures {
    fn new() -> Self {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!(
                "player-test-{}-{}",
                std::process::id(),
                NEXT_DIR.fetch_add(1, Ordering::Relaxed)
            ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn make(&self, name: &str, filter: &str, vfr: bool) -> PathBuf {
        let path = self.0.join(name);
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-nostdin", "-v", "error", "-n", "-f", "lavfi", "-i", filter]);
        if vfr {
            cmd.args([
                "-vf",
                "setpts=(N+floor(N/3))*1001/(30000*TB)",
                "-fps_mode",
                "vfr",
            ]);
        }
        let status = cmd
            .args([
                "-frames:v",
                &COUNT.to_string(),
                "-c:v",
                "libx264",
                "-g",
                "6",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&path)
            .status()
            .expect("ffmpeg is required");
        assert!(status.success(), "fixture creation failed");
        path
    }
}

impl Drop for Fixtures {
    fn drop(&mut self) {
        for name in ["source.mp4", "source-vfr.mkv", "output.mp4"] {
            let _ = std::fs::remove_file(self.0.join(name));
        }
        let _ = std::fs::remove_dir(&self.0);
    }
}

// Decode each input independently and sequentially, without seeking or stacking.
fn reference(path: &Path) -> Vec<Vec<u8>> {
    let output = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-threads", "2", "-i"])
        .arg(path)
        .args([
            "-vf",
            "scale=32:24:flags=bilinear,setsar=1,format=rgb24",
            "-fps_mode",
            "passthrough",
            "-threads",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ])
        .output()
        .expect("ffmpeg is required");
    assert!(
        output.status.success(),
        "reference decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let size = WIDTH * HEIGHT * 3;
    assert_eq!(output.stdout.len() % size, 0);
    output
        .stdout
        .chunks_exact(size)
        .map(|frame| frame.to_vec())
        .collect()
}

fn assert_pair(image: &ColorImage, first: &[u8], second: &[u8]) {
    assert_eq!(image.size, [WIDTH, HEIGHT * 2]);
    let actual: Vec<u8> = image
        .pixels
        .iter()
        .flat_map(|pixel| [pixel.r(), pixel.g(), pixel.b()])
        .collect();
    assert_eq!(&actual[..first.len()], first, "source half differs");
    assert_eq!(&actual[first.len()..], second, "output half differs");
}

fn check(clip: Clip) {
    let source = reference(&clip.input);
    let output = reference(clip.output.as_ref().unwrap());
    assert_eq!(source.len(), COUNT);
    assert_eq!(output.len(), COUNT);
    for start in [0, 1, 4, 8, COUNT - 1] {
        for play in [false, true] {
            let decoder = Decoder::start(clip.clone(), start, play);
            let end = if play { COUNT } else { start + 1 };
            for index in start..end {
                let image = decoder
                    .frames
                    .recv_timeout(Duration::from_secs(30))
                    .expect("decoder timed out or disconnected")
                    .expect("decode failed");
                assert_pair(&image, &source[index], &output[index]);
            }
            assert!(
                matches!(
                    decoder.frames.recv_timeout(Duration::from_secs(30)),
                    Err(mpsc::RecvTimeoutError::Disconnected)
                ),
                "decoder emitted extra frames or timed out"
            );
        }
    }
}

#[test]
#[ignore = "requires ffmpeg with lavfi and libx264, and ffprobe"]
fn paired_cfr_seeks_by_frame_at_fractional_rate() {
    let fixtures = Fixtures::new();
    let source = fixtures.make("source.mp4", "testsrc2=size=32x24:rate=30000/1001", false);
    let output = fixtures.make("output.mp4", "testsrc=size=32x24:rate=30000/1001", false);
    let info = motion_amp::media::probe(&source).unwrap();
    assert!(
        info.seek_by_time,
        "unexpectedly slow seek path for CFR: {info:?}"
    );
    check(Clip {
        input: source,
        output: Some(output),
        fps: info.fps,
        seek_by_time: info.seek_by_time,
        size: [WIDTH, HEIGHT],
    });
}

#[test]
#[ignore = "requires ffmpeg with lavfi and libx264, and ffprobe"]
fn paired_vfr_source_seeks_by_ordinal() {
    let fixtures = Fixtures::new();
    let source = fixtures.make(
        "source-vfr.mkv",
        "testsrc2=size=32x24:rate=30000/1001",
        true,
    );
    let output = fixtures.make("output.mp4", "testsrc=size=32x24:rate=30000/1001", false);
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
        ])
        .arg(&source)
        .output()
        .expect("ffprobe is required");
    assert!(probe.status.success());
    let data: serde_json::Value = serde_json::from_slice(&probe.stdout).unwrap();
    let timestamps: Vec<f64> = data["frames"]
        .as_array()
        .unwrap()
        .iter()
        .map(|frame| {
            frame["best_effort_timestamp_time"]
                .as_str()
                .unwrap()
                .parse()
                .unwrap()
        })
        .collect();
    assert_eq!(timestamps.len(), COUNT);
    let intervals: Vec<f64> = timestamps.windows(2).map(|w| w[1] - w[0]).collect();
    assert!(
        intervals.iter().copied().fold(0.0_f64, f64::max)
            > intervals.iter().copied().fold(f64::INFINITY, f64::min) * 1.5,
        "fixture must have variable frame intervals"
    );
    let info = motion_amp::media::probe(&source).unwrap();
    assert!(
        !info.seek_by_time,
        "VFR source misidentified as CFR: {info:?}"
    );
    check(Clip {
        input: source,
        output: Some(output),
        fps: info.fps,
        seek_by_time: info.seek_by_time,
        size: [WIDTH, HEIGHT],
    });
}
