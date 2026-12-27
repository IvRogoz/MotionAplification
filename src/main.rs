use anyhow::Result;
use clap::Parser;
use motion_amp::{Args, process};
use std::time::{Duration, Instant};

fn main() -> Result<()> {
    let args = Args::parse();
    let start = Instant::now();
    let mut last = start;
    let mut frames = 0;
    let path = process(&args, |n, total| {
        frames = n;
        if last.elapsed() >= Duration::from_secs(1) {
            let total = total.map(|v| format!("/{v}")).unwrap_or_default();
            eprint!(
                "\r{n}{total} frames   {:.1} fps   ",
                n as f64 / start.elapsed().as_secs_f64()
            );
            last = Instant::now();
        }
        true
    })?;
    let elapsed = start.elapsed().as_secs_f64();
    eprintln!(
        "\r{frames} frames in {elapsed:.3}s ({:.1} fps)   {}",
        frames as f64 / elapsed,
        path.display()
    );
    Ok(())
}
