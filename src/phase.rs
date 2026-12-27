use crate::{Filter, Settings};
use rayon::prelude::*;

const EPS: f32 = 1e-8;
// Center and positive half of cv2.getGaussianKernel(13, 2).
const BLUR: [f32; 7] = [
    0.19967563,
    0.17621312,
    0.12110939,
    0.064825185,
    0.027023157,
    0.008773135,
    0.002218196,
];

#[derive(Clone, Copy, Default)]
struct History {
    previous: [f32; 3],
    r0: [f32; 2],
    r1: [f32; 2],
}

impl History {
    fn update(&mut self, current: [f32; 3], filter: Filter) -> [f32; 3] {
        let [a, x, y] = current;
        let [b, u, v] = self.previous;
        self.previous = current;
        let real = a * b + x * u + y * v;
        let dx = b * x - a * u;
        let dy = b * y - a * v;
        let norm2 = dx * dx + dy * dy;
        let magnitude = (real * real + norm2).sqrt() + EPS;
        let amplitude = magnitude.sqrt();
        let phase = (real / magnitude).clamp(-1.0, 1.0).acos() / (norm2.sqrt() + EPS);

        // The accumulated phase and the bandpass numerator cancel one pole:
        // b0 * (1 - z^-2) / (1 - z^-1) = b0 * (1 + z^-1).
        let mut weighted = [0.0, 0.0, amplitude];
        for (i, d) in [dx, dy].into_iter().enumerate() {
            let input = filter.b0 * (d * phase);
            let value = input + self.r0[i];
            self.r0[i] = input + self.r1[i] - filter.a1 * value;
            self.r1[i] = -filter.a2 * value;
            weighted[i] = value * amplitude;
        }
        weighted
    }

    fn shift(&self, [x, y, weight]: [f32; 3], gain: f32) -> f32 {
        let scale = gain / (weight + EPS);
        let (x, y) = (scale * x, scale * y);
        let angle = (x * x + y * y).sqrt();
        let [real, rx, ry] = self.previous;
        if angle == 0.0 {
            return real;
        }
        let (sin, cos) = angle.sin_cos();
        real * cos - (x * rx + y * ry) * (sin / angle)
    }
}

struct Level {
    width: usize,
    image: Vec<f32>,
    history: Vec<History>,
}

pub struct Phase {
    settings: Settings,
    pyramid: Vec<Level>,
    weighted: Vec<[f32; 3]>,
    horizontal: Vec<[f32; 3]>,
    first: bool,
}

impl Phase {
    pub fn new(width: usize, height: usize, settings: Settings) -> Self {
        let mut pyramid = Vec::with_capacity(settings.levels + 1);
        let (mut w, mut h) = (width, height);
        for i in 0..=settings.levels {
            pyramid.push(Level {
                width: w,
                image: vec![0.0; w * h],
                history: vec![History::default(); if i < settings.levels { w * h } else { 0 }],
            });
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
        Self {
            settings,
            pyramid,
            weighted: vec![[0.0; 3]; (width + 12) * height],
            horizontal: vec![[0.0; 3]; width * height],
            first: true,
        }
    }

    pub fn process(&mut self, input: &[u8], output: &mut [u8]) {
        let image = &mut self.pyramid[0].image;
        assert_eq!(input.len(), image.len());
        assert_eq!(output.len(), image.len());
        for (pixel, &byte) in image.iter_mut().zip(input) {
            *pixel = f32::from(byte) / 255.0;
        }
        for i in 0..self.settings.levels {
            let (fine, coarse) = self.pyramid.split_at_mut(i + 1);
            let (level, next) = (&mut fine[i], &mut coarse[0]);
            let scratch = self.weighted.as_flattened_mut();
            downsample(level, next, scratch);
            expand_add(level, next, scratch, -1.0);
            level.amplify(
                self.settings,
                self.first,
                &mut self.weighted,
                &mut self.horizontal,
            );
        }
        if self.first {
            self.first = false;
            output.copy_from_slice(input);
            return;
        }
        for i in (0..self.settings.levels).rev() {
            let (fine, coarse) = self.pyramid.split_at_mut(i + 1);
            expand_add(
                &mut fine[i],
                &coarse[0],
                self.weighted.as_flattened_mut(),
                1.0,
            );
        }
        for (byte, &pixel) in output.iter_mut().zip(&self.pyramid[0].image) {
            *byte = (pixel * 255.0 + 0.5) as u8;
        }
    }
}

// Keep small pyramid levels on one worker.
fn rows_per_job(width: usize) -> usize {
    8192_usize.div_ceil(width)
}

// OpenCV's BORDER_REFLECT repeats edge pixels. BORDER_REFLECT_101 skips them.
fn reflect(i: isize, n: usize, repeat: bool) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - usize::from(!repeat));
    let j = i.rem_euclid(period as isize) as usize;
    j.min(period - usize::from(repeat) - j)
}

fn reduce(i: usize, n: usize, get: impl Fn(usize) -> f32) -> f32 {
    let center = 2 * i;
    let tap = |d: isize| {
        let j = center as isize + d;
        get(if (j as usize) < n {
            j as usize
        } else {
            reflect(j, n, false)
        })
    };
    (tap(-2) + tap(2) + 4.0 * (tap(-1) + tap(1)) + 6.0 * get(center)) * (1.0 / 16.0)
}

fn downsample(fine: &Level, coarse: &mut Level, scratch: &mut [f32]) {
    let (w, cw) = (fine.width, coarse.width);
    let h = fine.image.len() / w;
    let tmp = &mut scratch[..cw * h];
    tmp.par_chunks_mut(cw)
        .zip(fine.image.par_chunks(w))
        .with_min_len(rows_per_job(w))
        .for_each(|(out, row)| {
            for (x, v) in out.iter_mut().enumerate() {
                *v = reduce(x, w, |i| row[i]);
            }
        });
    coarse
        .image
        .par_chunks_mut(cw)
        .enumerate()
        .with_min_len(rows_per_job(cw))
        .for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                *v = reduce(y, h, |i| tmp[i * cw + x]);
            }
        });
}

// cv2.pyrUp produces 2*n samples. For an odd target, amp2.py then resizes
// that result with linear interpolation at half-pixel centers.
fn expand(i: usize, target: usize, get: impl Fn(usize) -> f32) -> f32 {
    let last = (target - 1) / 2;
    let j = i / 2;
    let current = get(j);
    let right = get((j + 1).min(last));
    let odd = (current + right) * 0.5;
    let even = |k: usize| {
        let left = if k == 0 { 1.min(last) } else { k - 1 };
        (get(left) + 6.0 * get(k) + get((k + 1).min(last))) * 0.125
    };
    let v = if i.is_multiple_of(2) { even(j) } else { odd };
    if target.is_multiple_of(2) {
        return v;
    }
    let next = if i.is_multiple_of(2) {
        odd
    } else {
        even(j + 1)
    };
    v + (next - v) * ((i as f32 + 0.5) / target as f32)
}

fn expand_add(fine: &mut Level, coarse: &Level, scratch: &mut [f32], sign: f32) {
    let (w, cw) = (fine.width, coarse.width);
    let h = fine.image.len() / w;
    let tmp = &mut scratch[..w * h.div_ceil(2)];
    tmp.par_chunks_mut(w)
        .zip(coarse.image.par_chunks(cw))
        .with_min_len(rows_per_job(w))
        .for_each(|(out, row)| {
            for (x, v) in out.iter_mut().enumerate() {
                *v = expand(x, w, |i| row[i]);
            }
        });
    fine.image
        .par_chunks_mut(w)
        .enumerate()
        .with_min_len(rows_per_job(w))
        .for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                *v += sign * expand(y, h, |i| tmp[i * w + x]);
            }
        });
}

fn blur(get: impl Fn(usize) -> [f32; 3]) -> [f32; 3] {
    let mut sum = get(6).map(|v| v * BLUR[0]);
    for (d, &weight) in BLUR.iter().enumerate().skip(1) {
        let (a, b) = (get(6 - d), get(6 + d));
        for c in 0..3 {
            sum[c] += (a[c] + b[c]) * weight;
        }
    }
    sum
}

impl Level {
    fn amplify(
        &mut self,
        settings: Settings,
        first: bool,
        weighted: &mut [[f32; 3]],
        horizontal: &mut [[f32; 3]],
    ) {
        let w = self.width;
        let h = self.image.len() / w;
        let horizontal = &mut horizontal[..self.image.len()];
        let weighted = &mut weighted[..(w + 12) * h];
        let image = &self.image;
        self.history
            .par_chunks_mut(w)
            .zip(weighted.par_chunks_mut(w + 12))
            .zip(horizontal.par_chunks_mut(w))
            .enumerate()
            .with_min_len(rows_per_job(w))
            .for_each(|(y, ((history, row), out))| {
                let center = &image[y * w..][..w];
                let top = &image[y.saturating_sub(1) * w..][..w];
                let bottom = &image[(y + 1).min(h - 1) * w..][..w];
                for (x, state) in history.iter_mut().enumerate() {
                    let rx = (center[x.saturating_sub(1)] - center[(x + 1).min(w - 1)]) * 0.5;
                    let ry = (top[x] - bottom[x]) * 0.5;
                    let current = [center[x], rx, ry];
                    if first {
                        state.previous = current;
                    } else {
                        row[x + 6] = state.update(current, settings.filter);
                    }
                }
                if first {
                    return;
                }
                for d in 0..6 {
                    row[d] = row[6 + reflect(d as isize - 6, w, true)];
                    row[w + 6 + d] = row[6 + reflect((w + d) as isize, w, true)];
                }
                // Filter both weighted phase components and their shared denominator together.
                for (v, taps) in out.iter_mut().zip(row.windows(13)) {
                    *v = blur(|i| taps[i]);
                }
            });
        if first {
            return;
        }
        self.image
            .par_chunks_mut(w)
            .zip(self.history.par_chunks(w))
            .enumerate()
            .with_min_len(rows_per_job(w))
            .for_each(|(y, (row, history))| {
                let offsets: [usize; 13] =
                    std::array::from_fn(|i| reflect((y + i) as isize - 6, h, true) * w);
                for (x, v) in row.iter_mut().enumerate() {
                    let smoothed = blur(|i| horizontal[offsets[i] + x]);
                    *v = history[x].shift(smoothed, settings.gain);
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(gain: f32) -> Settings {
        Settings {
            levels: 4,
            gain,
            filter: Filter::new(30.0, 0.4, 3.0),
        }
    }

    #[test]
    fn preserves_first_and_static_frames() {
        for (w, h) in [(1, 1), (2, 7), (31, 21), (64, 32)] {
            let mut phase = Phase::new(w, h, settings(20.0));
            let input: Vec<u8> = (0..w * h).map(|i| (i * 47) as u8).collect();
            let mut output = vec![0; input.len()];
            for _ in 0..3 {
                phase.process(&input, &mut output);
                assert_eq!(output, input);
            }
        }
    }

    #[test]
    fn matches_amp2_on_odd_sized_moving_frames() {
        // amp2.py's process_pyramid_level and CollapseLaplacianPyramid, rounded to bytes.
        let samples = [0, 7, 30, 31, 104, 181, 212, 345, 397, 471, 570, 620, 650];
        let reference: [[u8; 13]; 4] = [
            [30, 40, 162, 48, 72, 160, 161, 170, 29, 99, 179, 89, 134],
            [61, 99, 83, 82, 128, 108, 175, 146, 110, 122, 163, 80, 140],
            [97, 169, 31, 117, 165, 37, 146, 0, 177, 153, 106, 184, 123],
            [130, 163, 100, 145, 177, 4, 68, 25, 171, 136, 48, 217, 103],
        ];
        let mut phase = Phase::new(31, 21, settings(6.0));
        let mut output = vec![0; 31 * 21];
        for t in 0..=4 {
            let input: Vec<u8> = (0..31 * 21)
                .map(|i| {
                    let (x, y) = (i % 31, i / 31);
                    ((x * 31 + y * 17 + (x * y) % 73 + t * 7) % 197 + 16) as u8
                })
                .collect();
            phase.process(&input, &mut output);
            if t > 0 {
                for (i, expected) in samples.into_iter().zip(reference[t - 1]) {
                    assert!(
                        output[i].abs_diff(expected) <= 1,
                        "frame {t}, pixel {i}: {} vs {expected}",
                        output[i]
                    );
                }
            }
        }
    }
}
