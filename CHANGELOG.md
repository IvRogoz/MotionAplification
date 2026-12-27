# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

## [0.1.0](https://github.com/IvRogoz/MotionAplification/releases/tag/v0.1.0) - 2026-12-27

### Added

- Windows desktop app and command-line tool for recorded video, both built in Rust.
- Grayscale phase, color phase, streaming Eulerian and zero-phase modes with gain, frequency and pyramid controls.
- Vulkan acceleration for both phase modes, automatic CPU fallback and an explicit device selector.
- Synchronized original and processed previews with play, pause, replay, frame stepping and a draggable playhead.
- Temporary MP4 previews in the Windows app. Only **Save as** creates a permanent copy. Cancelling a run preserves the previous preview.
- A multi-resolution Windows icon and offscreen tests for playback, saving and temporary file cleanup.

### Performance

- Reuse buffers, parallelize CPU filtering and overlap video encoding with processing.
- Keep intermediate phase data on the GPU between frames and decode overlapping Eulerian windows once.

### Compatibility

- The CLI writes a silent H.264 MP4 directly. Both Rust programs require FFmpeg with libx264 and ffprobe.
- The Python desktop app and its live camera and recording tools remain available.

## [2026-03-06]
### Added
- Desktop UI (`ui_app.py`) for video processing and live camera workflows.
- `requirements.txt` for dependency setup.
- Live recording toggle and output path selection in the UI.
- Camera device dropdown with refresh.
- Camera mode probing and one-click mode apply.
- Capture and save resolution controls in live mode.

### Changed
- `ampLive.py` now supports optional recording output path/codec.
- `ampLive.py` now supports configurable capture/save resolution settings.
- README expanded with setup and workflow documentation.
