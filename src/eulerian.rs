//! RGB Eulerian magnification with either a continuous causal filter or
//! overlapping, forward/backward filtered windows.

use crate::{Filter, Settings};
use rayon::prelude::*;
use std::io;

const WINDOW: usize = 60;
const OVERLAP: usize = 30;
const ATTENUATION: f32 = 0.1;

pub struct Eulerian {
    settings: Settings,
    spatial: Pyramid,
    output: Vec<u8>,
    temporal: Temporal,
}

enum Temporal {
    Causal {
        z1: Vec<f32>,
        z2: Vec<f32>,
        first: bool,
    },
    ZeroPhase {
        frames: Vec<Frame>,
        emitted: usize,
        rows: Vec<u8>,
    },
}

struct Frame {
    rgb: Vec<u8>,
    base: Vec<f32>,
}

impl Eulerian {
    pub fn new(width: usize, height: usize, mut settings: Settings, zero_phase: bool) -> Self {
        let len = width * height * 3;
        if settings.levels == 1 {
            settings.gain *= ATTENUATION;
        }
        let spatial = Pyramid::new(width, height, settings.levels);
        let temporal = if zero_phase {
            Temporal::ZeroPhase {
                frames: Vec::with_capacity(WINDOW),
                emitted: 0,
                rows: Vec::new(),
            }
        } else {
            Temporal::Causal {
                z1: vec![0.0; len],
                z2: vec![0.0; len],
                first: true,
            }
        };
        Self {
            settings,
            spatial,
            output: vec![0; len],
            temporal,
        }
    }

    pub fn push(
        &mut self,
        input: &[u8],
        emit: &mut impl FnMut(&[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        if input.len() != self.output.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "incorrect RGB frame size",
            ));
        }
        if self.settings.gain == 0.0 || self.settings.levels == 0 {
            return emit(input);
        }
        let spatial = &self.spatial;
        let base = spatial.base(input);
        match &mut self.temporal {
            Temporal::Causal { z1, z2, first } => {
                let stride = spatial.stride;
                let init = *first;
                self.output
                    .par_chunks_mut(stride)
                    .zip(z1.par_chunks_mut(stride))
                    .zip(z2.par_chunks_mut(stride))
                    .enumerate()
                    .for_each_init(
                        || vec![0.0; stride * 2],
                        |work, (y, ((out, z1), z2))| {
                            let (row, tmp) = work.split_at_mut(stride);
                            let rgb = &input[y * stride..][..stride];
                            spatial.detail(&base, y, rgb, row, tmp);
                            filter(row, z1, z2, self.settings.filter, init);
                            mix(out, rgb, row, self.settings.gain);
                        },
                    );
                *first = false;
                emit(&self.output)
            }
            Temporal::ZeroPhase { frames, .. } => {
                frames.push(Frame {
                    rgb: input.to_vec(),
                    base,
                });
                if frames.len() == WINDOW {
                    self.flush(emit)?;
                }
                Ok(())
            }
        }
    }

    pub fn finish(&mut self, emit: &mut impl FnMut(&[u8]) -> io::Result<()>) -> io::Result<()> {
        self.flush(emit)
    }

    fn flush(&mut self, emit: &mut impl FnMut(&[u8]) -> io::Result<()>) -> io::Result<()> {
        let Temporal::ZeroPhase {
            frames,
            emitted,
            rows,
        } = &mut self.temporal
        else {
            return Ok(());
        };
        let skip = *emitted;
        let count = frames.len() - skip;
        if count == 0 {
            return Ok(());
        }
        let stride = self.spatial.stride;
        // Keep float histories local to one scanline per worker. Only RGB bytes
        // and the small Gaussian bases need to survive across the whole window.
        rows.resize(count * self.output.len(), 0);
        rows.par_chunks_mut(count * stride)
            .enumerate()
            .for_each_init(
                || vec![0.0; (frames.len() + 3) * stride],
                |work, (y, out)| {
                    let (z1, work) = work.split_at_mut(stride);
                    let (z2, work) = work.split_at_mut(stride);
                    let (tmp, history) = work.split_at_mut(stride);
                    for (i, (frame, row)) in
                        frames.iter().zip(history.chunks_mut(stride)).enumerate()
                    {
                        let rgb = &frame.rgb[y * stride..][..stride];
                        self.spatial.detail(&frame.base, y, rgb, row, tmp);
                        filter(row, z1, z2, self.settings.filter, i == 0);
                    }
                    // filtfilt(padlen=0) initializes each pass at its own endpoint.
                    // The first 30 results of later windows have already been sent.
                    for i in (skip..frames.len()).rev() {
                        let row = &mut history[i * stride..][..stride];
                        filter(row, z1, z2, self.settings.filter, i + 1 == frames.len());
                        let rgb = &frames[i].rgb[y * stride..][..stride];
                        mix(
                            &mut out[(i - skip) * stride..][..stride],
                            rgb,
                            row,
                            self.settings.gain,
                        );
                    }
                },
            );
        for i in 0..count {
            for (dest, row) in self
                .output
                .chunks_mut(stride)
                .zip(rows.chunks(count * stride))
            {
                dest.copy_from_slice(&row[i * stride..][..stride]);
            }
            emit(&self.output)?;
        }
        let retain = frames.len().min(OVERLAP);
        frames.drain(..frames.len() - retain);
        *emitted = retain;
        Ok(())
    }
}

// Transposed direct form II for b = [b0, 0, -b0]. Both delay registers
// start at -b0*x[0], the steady state for constant input. This also avoids
// the startup flash from ampLFilter.py's zero histories on static scenes.
fn filter(row: &mut [f32], z1: &mut [f32], z2: &mut [f32], f: Filter, init: bool) {
    if init {
        for ((x, a), b) in row.iter_mut().zip(z1).zip(z2) {
            *a = -f.b0 * *x;
            *b = *a;
            *x = 0.0;
        }
    } else {
        for ((x, a), b) in row.iter_mut().zip(z1).zip(z2) {
            let bx = f.b0 * *x;
            let y = bx + *a;
            *a = *b - f.a1 * y;
            *b = -bx - f.a2 * y;
            *x = y;
        }
    }
}

fn mix(out: &mut [u8], input: &[u8], row: &[f32], gain: f32) {
    for ((dest, &byte), &delta) in out.iter_mut().zip(input).zip(row) {
        *dest = (byte as f32 + gain * delta) as u8;
    }
}

// With Gaussian levels G and expansion U, equally weighted Laplacian
// bands telescope. The weighted detail is G0 - U^(L-1) B, where
// B = 0.9 G_(L-1) + 0.1 U G_L. All operations commute with the linear
// time filter. For L=1 we store G1 directly and scale the gain instead.
struct Pyramid {
    stride: usize,
    shapes: Vec<(usize, usize)>,
    expansion: Expansion,
    last: Option<Expansion>,
}

impl Pyramid {
    fn new(width: usize, height: usize, levels: usize) -> Self {
        let mut shapes = vec![(width, height)];
        for _ in 0..levels {
            let (w, h) = *shapes.last().unwrap();
            shapes.push((w.div_ceil(2), h.div_ceil(2)));
        }
        let last = (levels > 1).then(|| Expansion::new(&shapes[levels - 1..]));
        if last.is_some() {
            shapes.pop();
        }
        let expansion = Expansion::new(&shapes);
        Self {
            stride: width * 3,
            shapes,
            expansion,
            last,
        }
    }

    fn base(&self, rgb: &[u8]) -> Vec<f32> {
        let mut current = down(rgb, self.shapes[0]);
        for &shape in &self.shapes[1..self.shapes.len() - 1] {
            current = down(&current, shape);
        }
        if let Some(last) = &self.last {
            let shape = *self.shapes.last().unwrap();
            let small = down(&current, shape);
            let stride = shape.0 * 3;
            current.par_chunks_mut(stride).enumerate().for_each_init(
                || vec![0.0; stride * 2],
                |work, (y, row)| {
                    let (up, tmp) = work.split_at_mut(stride);
                    last.expand(&small, y, up, tmp);
                    for (g, &u) in row.iter_mut().zip(up.iter()) {
                        *g += ATTENUATION * (u - *g);
                    }
                },
            );
        }
        current
    }

    fn detail(&self, base: &[f32], y: usize, rgb: &[u8], row: &mut [f32], tmp: &mut [f32]) {
        self.expansion.expand(base, y, row, tmp);
        for (x, &byte) in row.iter_mut().zip(rgb) {
            *x = byte as f32 - *x;
        }
    }
}

// Separable pyrDown, binomial [1,4,6,4,1] / 16 with REFLECT_101 edges.
fn down<T: Copy + Into<f32> + Sync>(src: &[T], (w, h): (usize, usize)) -> Vec<f32> {
    let stride = w * 3;
    let out_stride = w.div_ceil(2) * 3;
    let mut dst = vec![0.0; out_stride * h.div_ceil(2)];
    dst.par_chunks_mut(out_stride).enumerate().for_each_init(
        || vec![0.0; stride],
        |tmp, (y, row)| {
            let [a, b, c, d, e] = taps(y * 2, h).map(|i| &src[i * stride..][..stride]);
            for i in 0..stride {
                tmp[i] = (a[i].into()
                    + e[i].into()
                    + 4.0 * (b[i].into() + d[i].into())
                    + 6.0 * c[i].into())
                    * (1.0 / 16.0);
            }
            for (x, pixel) in row.chunks_exact_mut(3).enumerate() {
                let [a, b, c, d, e] = taps(x * 2, w).map(|i| i * 3);
                for k in 0..3 {
                    pixel[k] = (tmp[a + k]
                        + tmp[e + k]
                        + 4.0 * (tmp[b + k] + tmp[d + k])
                        + 6.0 * tmp[c + k])
                        * (1.0 / 16.0);
                }
            }
        },
    );
    dst
}

fn taps(i: usize, len: usize) -> [usize; 5] {
    if len == 1 {
        return [0; 5];
    }
    let last = len - 1;
    [
        last - last.abs_diff(i.abs_diff(2)),
        i.abs_diff(1),
        i,
        last - last.abs_diff(i + 1),
        last - last.abs_diff(i + 2),
    ]
}

// Collapsing the vertical passes into sparse weights lets a worker expand a
// single row without materializing any full-resolution float video frames.
struct Expansion {
    widths: Vec<usize>,
    rows: Vec<Vec<(usize, f32)>>,
}

impl Expansion {
    fn new(shapes: &[(usize, usize)]) -> Self {
        let widths = shapes.iter().rev().map(|&(w, _)| w).collect();
        let &(w, h) = shapes.last().unwrap();
        let mut rows: Vec<_> = (0..h).map(|y| vec![(y * w * 3, 1.0)]).collect();
        for &(_, height) in shapes.iter().rev().skip(1) {
            rows = (0..height)
                .map(|y| {
                    let i = y / 2;
                    let prev = i.abs_diff(1).min(rows.len() - 1);
                    let next = (i + 1).min(rows.len() - 1);
                    let weights = if y % 2 == 0 {
                        [0.125, 0.75, 0.125]
                    } else {
                        [0.0, 0.5, 0.5]
                    };
                    let mut taps: Vec<(usize, f32)> = Vec::with_capacity(4);
                    for (r, coef) in [prev, i, next].into_iter().zip(weights) {
                        if coef == 0.0 {
                            continue;
                        }
                        for &(offset, value) in &rows[r] {
                            if let Some(tap) = taps.iter_mut().find(|t| t.0 == offset) {
                                tap.1 += value * coef;
                            } else {
                                taps.push((offset, value * coef));
                            }
                        }
                    }
                    taps
                })
                .collect();
        }
        Self { widths, rows }
    }

    fn expand(&self, base: &[f32], y: usize, row: &mut [f32], tmp: &mut [f32]) {
        let (mut src, mut dst) = if self.widths.len().is_multiple_of(2) {
            (tmp, row)
        } else {
            (row, tmp)
        };
        let stride = 3 * self.widths[0];
        src[..stride].fill(0.0);
        for &(offset, weight) in &self.rows[y] {
            for (out, &v) in src[..stride].iter_mut().zip(&base[offset..][..stride]) {
                *out += weight * v;
            }
        }
        for w in self.widths.windows(2) {
            let last = w[0] - 1;
            for (x, pair) in dst[..3 * w[1]].chunks_mut(6).enumerate() {
                let l = x.abs_diff(1).min(last) * 3;
                let r = (x + 1).min(last) * 3;
                for k in 0..3 {
                    let mid = src[x * 3 + k];
                    pair[k] = (src[l + k] + 6.0 * mid + src[r + k]) * 0.125;
                    if pair.len() == 6 {
                        pair[k + 3] = (mid + src[r + k]) * 0.5;
                    }
                }
            }
            std::mem::swap(&mut src, &mut dst);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(levels: usize) -> Settings {
        Settings {
            levels,
            gain: 2.0,
            filter: Filter::new(30.0, 0.4, 3.0),
        }
    }

    #[test]
    fn static_detail_is_unchanged_in_both_modes() {
        let frame = [7, 45, 99, 215, 0, 255];
        for zero_phase in [false, true] {
            for levels in [1, 4] {
                let mut processor = Eulerian::new(2, 1, settings(levels), zero_phase);
                let mut count = 0;
                let mut emit = |rgb: &[u8]| {
                    assert_eq!(rgb, frame);
                    count += 1;
                    Ok(())
                };
                for _ in 0..5 {
                    processor.push(&frame, &mut emit).unwrap();
                }
                processor.finish(&mut emit).unwrap();
                assert_eq!(count, 5);
            }
        }
    }

    #[test]
    fn sole_band_has_one_tenth_gain_and_keeps_channels_separate() {
        let mut cfg = settings(1);
        cfg.gain = 10.0;
        let mut processor = Eulerian::new(2, 1, cfg, false);
        let mut frames = Vec::new();
        let mut emit = |rgb: &[u8]| {
            frames.push(rgb.to_vec());
            Ok(())
        };
        processor.push(&[100; 6], &mut emit).unwrap();
        processor
            .push(&[150, 100, 100, 50, 100, 100], &mut emit)
            .unwrap();
        assert_eq!(frames, [[100; 6], [160, 100, 100, 39, 100, 100]]);
    }

    #[test]
    fn exact_window_ends_do_not_emit_overlap_twice() {
        let mut processor = Eulerian::new(1, 1, settings(4), true);
        let mut frames = Vec::new();
        let mut emit = |rgb: &[u8]| {
            frames.push(rgb[0]);
            Ok(())
        };
        for value in 0..90 {
            processor.push(&[value; 3], &mut emit).unwrap();
        }
        processor.finish(&mut emit).unwrap();
        assert_eq!(frames, (0..90).collect::<Vec<_>>());
    }

    #[test]
    fn odd_dimensions_match_per_band_opencv_and_scipy() {
        // RGB samples from separate 3-level cv2 pyramids filtered with
        // scipy.signal.lfilter (steady state) or filtfilt(padlen=0).
        let checkpoints = [1, 16, 59, 60, 72, 73];
        let causal = [
            [69, 134, 200, 90, 156, 74, 113, 180, 96],
            [218, 30, 103, 242, 0, 226, 255, 43, 255],
            [98, 129, 255, 0, 195, 0, 23, 255, 0],
            [0, 130, 255, 0, 192, 0, 32, 248, 0],
            [101, 255, 23, 183, 189, 138, 231, 0, 198],
            [123, 255, 49, 198, 34, 156, 243, 0, 212],
        ];
        let zero = [
            [24, 133, 211, 54, 176, 32, 84, 240, 60],
            [180, 3, 93, 251, 0, 207, 255, 42, 255],
            [61, 128, 195, 82, 150, 66, 104, 172, 88],
            [0, 67, 255, 0, 167, 0, 10, 255, 0],
            [108, 177, 91, 131, 202, 114, 154, 68, 137],
            [123, 190, 106, 145, 61, 129, 167, 83, 151],
        ];
        for (zero_phase, expected) in [(false, causal), (true, zero)] {
            let mut processor = Eulerian::new(13, 9, settings(3), zero_phase);
            let mut count = 0;
            let mut emit = |rgb: &[u8]| {
                if let Some(i) = checkpoints.iter().position(|&n| n == count) {
                    for (&j, &reference) in [0, 1, 2, 174, 175, 176, 348, 349, 350]
                        .iter()
                        .zip(&expected[i])
                    {
                        assert!(
                            rgb[j].abs_diff(reference) <= 1,
                            "zero_phase={zero_phase} frame {count} channel {j}: {} vs {reference}",
                            rgb[j]
                        );
                    }
                }
                count += 1;
                Ok(())
            };
            for t in 0..74 {
                let mut frame = Vec::new();
                for y in 0..9 {
                    for x in 0..13 {
                        for c in 0..3 {
                            frame.push(
                                ((83 * x + 31 * y + c * 67 + t * (5 + x % 2) + 8 * (t % 3)) % 150
                                    + 50) as u8,
                            );
                        }
                    }
                }
                processor.push(&frame, &mut emit).unwrap();
            }
            processor.finish(&mut emit).unwrap();
            assert_eq!(count, 74);
        }
    }
}
