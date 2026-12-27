use anyhow::{Result, bail, ensure};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use std::ffi::OsString;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::UI::{
    Controls::Dialogs::*, Shell::ShellExecuteW, WindowsAndMessaging::SW_SHOWNORMAL,
};

fn owner(frame: &eframe::Frame) -> HWND {
    match frame.window_handle().map(|h| h.as_raw()) {
        Ok(RawWindowHandle::Win32(h)) => h.hwnd.get() as HWND,
        _ => std::ptr::null_mut(),
    }
}

pub(super) fn pick(frame: &eframe::Frame, save: Option<&Path>) -> Result<Option<PathBuf>> {
    let (title, filter) = if save.is_some() {
        ("Save amplified video as", "MP4 video\0*.mp4\0\0")
    } else {
        (
            "Choose a video",
            "Video files\0*.mp4;*.mov;*.avi;*.mkv;*.webm;*.m4v;*.mpg;*.mpeg;*.mts;*.m2ts;*.wmv;*.flv;*.3gp\0All files\0*.*\0\0",
        )
    };
    let title: Vec<_> = title.encode_utf16().chain([0]).collect();
    let filter: Vec<_> = filter.encode_utf16().collect();
    let mut buffer = vec![0u16; 32768];
    if let Some(path) = save {
        let path: Vec<_> = path.as_os_str().encode_wide().collect();
        ensure!(
            path.len() < buffer.len(),
            "The path is too long for the file picker."
        );
        buffer[..path.len()].copy_from_slice(&path);
    }
    let mut request = OPENFILENAMEW {
        lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
        hwndOwner: owner(frame),
        lpstrTitle: title.as_ptr(),
        lpstrFilter: filter.as_ptr(),
        nFilterIndex: 1,
        lpstrFile: buffer.as_mut_ptr(),
        nMaxFile: buffer.len() as u32,
        Flags: OFN_EXPLORER | OFN_NOCHANGEDIR | OFN_HIDEREADONLY | OFN_PATHMUSTEXIST,
        ..Default::default()
    };
    // These are synchronous calls. All UTF-16 strings and the writable output
    // buffer are kept alive until the dialog returns to its owner.
    let ok = unsafe {
        if save.is_some() {
            request.lpstrDefExt = windows_sys::core::w!("mp4");
            GetSaveFileNameW(&mut request)
        } else {
            request.Flags |= OFN_FILEMUSTEXIST;
            GetOpenFileNameW(&mut request)
        }
    };
    if ok == 0 {
        // SAFETY: queried immediately after a failed common dialog call.
        let error = unsafe { CommDlgExtendedError() };
        if error == 0 {
            return Ok(None);
        }
        bail!("Windows could not open the file picker (error {error}).");
    }
    let end = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
    Ok(Some(PathBuf::from(OsString::from_wide(&buffer[..end]))))
}

pub(super) fn play(frame: &eframe::Frame, path: &Path) -> Result<()> {
    ensure!(path.is_file(), "The output file has moved or been deleted.");
    let path: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: pass the validated local MP4 path as a single, terminated filename.
    let status = unsafe {
        ShellExecuteW(
            owner(frame),
            windows_sys::core::w!("open"),
            path.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            SW_SHOWNORMAL,
        )
    };
    ensure!(
        status as isize > 32,
        "Windows could not open the MP4 in a video player."
    );
    Ok(())
}
