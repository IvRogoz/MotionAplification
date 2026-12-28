# Motion Amplification

Make small, repetitive movements easier to see. Use the **Windows app** to compare a recording with its amplified preview, the **command line** to process files in batches, or the **Python desktop app** for a live camera.

[Download the Windows app](https://github.com/IvRogoz/MotionAplification/releases/latest/download/motion-amp-gui.exe) · [Download the CLI](https://github.com/IvRogoz/MotionAplification/releases/latest/download/motion-amp.exe) · [Release notes](CHANGELOG.md)

## Get started on Windows

1. Download `motion-amp-gui.exe` for 64-bit Windows. Install [FFmpeg](https://ffmpeg.org/download.html) with the `libx264` encoder. Make sure both `ffmpeg.exe` and `ffprobe.exe` are on your `PATH`. The two Rust programs use these tools for video I/O.
2. Open the app and drop a recording into the window, or click **Select video**. For a first test, use a stationary camera and a subject with a distinct moving edge.
3. Start with **Phase**, gain **20×**, **4** pyramid levels and a **0.4–3 Hz** band. Choose **Color phase** to preserve color. A low and high cutoff around the movement's frequency helps isolate it.
4. Click **Amplify video**. The original stays on top and the processed video appears below it. Play, pause or step one frame at a time to compare the same instant in both views.
5. To inspect a detail, point at it in either video and **scroll up** to zoom in. **Hold the left mouse button and drag** to move both views together. Scroll down to return to the full frame.
6. Click **Save as** to keep a copy of the current preview. Choose a new MP4 filename. **Open video** opens that saved copy in your default player.

**The preview is temporary.** The app removes it when you replace it, load a different video or close the app. Cancelling a new run keeps the previous preview. Saving copies the MP4 without processing it again. If you change settings, click **Amplify video** again to see their effect before saving.

## Compare a detail in both videos

For example, point at a motor mount in **Original** and zoom in. **Processed** shows the same area at the same scale. You can also start in the lower video or zoom in before processing.

| Control | Effect |
| --- | --- |
| Scroll over either image | Zoom around the pointer from 1× to 16×. Both views show the zoom level when magnified. |
| Left-drag either zoomed image | Pan both views together without changing the frame. |
| Drag the playhead | Seek both videos while keeping the same area in view. |
| Scroll down to 1× | Fit the entire frame in each view. |

Playback and reprocessing keep your view. Opening a different video resets it. **Save as** always exports the full processed frame, even when you’re zoomed in.

![The Windows app showing an original and processed test chart at the same frame, with a shared playhead and Save as button](docs/preview.png)

## Choose a mode

| Windows app | CLI value | Processing | Device |
| --- | --- | --- | --- |
| Phase | `phase` | Grayscale Riesz phase amplification | Vulkan GPU or CPU |
| Color phase | `color` | Phase amplification on each color channel | Vulkan GPU or CPU |
| Eulerian | `eulerian` | Streaming RGB bandpass | CPU |
| Zero phase | `zero-phase` | Forward and backward RGB filtering in 60-frame windows with 30-frame overlap | CPU |

**Auto** tries a hardware Vulkan adapter for the phase modes and falls back to the CPU if GPU initialization fails. GPU processing needs a compatible driver. Zero phase keeps a window of frames in memory and needs more RAM than streaming Eulerian. The Rust programs run without Python, CUDA or CuPy.

- Cutoffs are in Hz and must satisfy `0 < low < high < fps / 2`. For example, a 30 fps recording needs a high cutoff below 15 Hz.
- Gain controls the filtered signal. Reduce it if edges break up or noise becomes distracting. Pyramid levels range from 1 to 8.
- Output is a **silent H.264 MP4**. Variable-rate footage is encoded at the reported average frame rate. The preview pairs frames by their order in the video.

## Command line

Run these examples from the folder containing `motion-amp.exe`.

```powershell
.\motion-amp.exe "D:\video\clip.mp4"
.\motion-amp.exe "D:\video\clip.mp4" "D:\video\amplified.mp4" --mode color --gain 10 --levels 4 --low 0.4 --high 3
.\motion-amp.exe --help
```

The CLI writes an MP4 immediately. Omit the output path to create a numbered `amp_` or `ampEul_` file beside the input. Existing files are protected. Use `--backend cpu` to force CPU processing or `--backend gpu` to require a Vulkan GPU for a phase mode.

## Performance improvements

The Rust engine reuses frame buffers and feeds the encoder through a bounded queue so encoding can overlap the next frame. The GPU keeps the image pyramid, filter history and working buffers on the device. The CPU implementation splits rows across Rayon workers. Both phase components share a smoothing pass, and the windowed Eulerian mode decodes overlapping frames once.

In a Windows x64 test of v0.1.0, both runs processed all 180 frames of a six-second, 1920 × 1080 clip at 30 fps. On that clip, the GPU processed the video in about a third of the CPU time.

| Phase backend | Wall time | Output |
| --- | ---: | --- |
| NVIDIA GeForce RTX 3090, Vulkan | 1.84 s | 180 frames, H.264 |
| AMD Ryzen 5 5600, CPU | 5.84 s | 180 frames, H.264 |

These are single, sequential runs on one machine. Timing includes startup, decoding, amplification and encoding. The source was FFmpeg's `testsrc2` chart encoded with libx264 at CRF 16 using the `veryfast` preset. Both runs used gain 20, four levels and a 0.4–3 Hz passband. Results depend on the input, hardware and settings.

## Live camera and Python tools

The Python/Tkinter application remains available for camera capture, recording and file processing. Use Python 3.10 or later with Tkinter and an OpenCV-compatible camera or video codec. From a checkout of [this repository](https://github.com/IvRogoz/MotionAplification), run

```sh
python -m pip install -r requirements.txt
python ui_app.py
```

- **Live Camera** — choose a camera under **Camera Device**. Click **Probe Modes**, pick a resolution and frame rate, then **Use Selected Mode**. Set the capture and save resolutions. To record, enable recording and choose a destination. Click **Start Live Camera** and press `q` in the OpenCV window to stop. A camera driver may fall back to another capture mode.
- **Video Processing** — choose the input and output paths, set the filter parameters, then click **Process Video**. Keep `chunk_size` greater than `overlap` and `high_cutoff` greater than `low_cutoff`.

The Python file and camera pipelines are in `ampEul.py` and `ampLive.py`. The phase implementations are in `ampPhase.py` and `ampPhaseSingleChannel.py`.

## Build and test

Use Rust 1.88 or later. For the Windows desktop build, use the MSVC toolchain and the Windows SDK, including `rc.exe` for the application icon.

```powershell
cargo build --release --locked --bins
cargo test --release --locked
cargo test --release --locked -- --ignored
```

The Windows binaries are in `target\release`. The additional tests use FFmpeg, ffprobe and a Vulkan adapter. They compare GPU and CPU results, check frame alignment for constant and variable frame rates, and exercise playback, synchronized zoom and panning offscreen with a generated video.

## Background

- [Motion magnification article](https://warped3.substack.com/p/motion-magnification)
- [Riesz pyramids for fast phase-based video magnification](https://people.csail.mit.edu/nwadhwa/riesz-pyramid/)
- [OpenCV separable filtering](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html)
