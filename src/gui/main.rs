#![cfg_attr(windows, windows_subsystem = "windows")]

#[cfg(windows)]
mod app;
#[cfg(windows)]
mod dialog;
#[cfg(windows)]
mod player;
#[cfg(all(test, windows))]
mod render_test;
#[cfg(all(test, windows))]
mod tests;
#[cfg(windows)]
mod view;

#[cfg(windows)]
fn main() -> eframe::Result {
    use eframe::egui;
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1016., 800.])
            .with_min_inner_size([820., 510.])
            .with_drag_and_drop(true)
            .with_icon(view::app_icon()),
        ..Default::default()
    };
    eframe::run_native(
        "Motion Amplification",
        options,
        Box::new(|cc| {
            view::configure(&cc.egui_ctx);
            Ok(Box::new(app::App::default()))
        }),
    )
}

#[cfg(not(windows))]
fn main() {
    eprintln!("This GUI requires Windows. Use motion-amp for command-line processing.");
}
