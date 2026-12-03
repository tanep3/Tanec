use std::{
    collections::{HashMap, HashSet},
    f64::consts::TAU,
    fmt,
    ops::Range,
};

use crate::{
    cells::{pattern_to_rank, SIDE},
    codec::{decode_payload, BLACK_COUNT},
    img::{self, Img, Point},
    interleave,
    syncband::{self, COLS},
};

pub const BLOCK_COLS: usize = COLS / SIDE;
pub const MIN_MARGIN: f32 = 0.10;
pub const FRAME_INSET: f64 = 4.0 / 3.0 + 0.5;
pub const PITCH: usize = 5;
pub const PAD: usize = 100;
const STEPS: [isize; 5] = [-2, -1, 0, 1, 2];

#[derive(Debug, Clone, Copy)]
pub struct GrayView<'a> {
    pub width: usize,
    pub height: usize,
    pub data: &'a [u8],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadReport {
    pub payload: Vec<u8>,
    pub bands_found: usize,
    pub band_numbers_ok: bool,
    pub erasures: usize,
    pub total_slots: usize,
    pub k: usize,
    pub quarter_turns: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadError {
    pub reason: String,
    pub stage: String,
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.stage, self.reason)
    }
}

impl std::error::Error for ReadError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    Deskew,
    Lattice,
    Sample,
    Bands,
    Decode,
}

impl Stage {
    fn name(self) -> &'static str {
        match self {
            Self::Deskew => "deskew",
            Self::Lattice => "lattice",
            Self::Sample => "sample",
            Self::Bands => "bands",
            Self::Decode => "decode",
        }
    }
}

type AlignmentError = (Stage, &'static str);

fn sync_slots(k: usize, total_slots: usize) -> Vec<usize> {
    (k + 1..total_slots - 1).step_by(k + 1).collect()
}

fn order_corners(corners: &[Point; 4]) -> [Point; 4] {
    let sum = |p: Point| p[0] + p[1];
    let diff = |p: Point| p[1] - p[0];
    let extreme = |score: fn(Point) -> f64, sign: f64| {
        let mut best = corners[0];
        for &corner in &corners[1..] {
            if sign * score(corner) < sign * score(best) {
                best = corner;
            }
        }
        best
    };
    [
        extreme(sum, 1.0),
        extreme(diff, 1.0),
        extreme(sum, -1.0),
        extreme(diff, -1.0),
    ]
}

fn digital_sheet_quad(gray: &Img) -> Option<[Point; 4]> {
    // Canvas-filling digital sheets can lack a joined ink-density blob.
    // Require a dark frame on all four sides near the image edges.
    let has_line = |length: usize, depth: usize, at: &dyn Fn(usize, usize) -> f32| {
        (0..depth.min(length / 2)).any(|offset| {
            (0..length)
                .filter(|&along| at(along, offset) < 120.0)
                .count()
                * 10
                >= length * 9
        })
    };
    let horizontal = (gray.h / 30).max(3);
    let vertical = (gray.w / 30).max(3);
    let framed = has_line(gray.w, horizontal, &|x, y| gray.at(x, y))
        && has_line(gray.w, horizontal, &|x, y| gray.at(x, gray.h - 1 - y))
        && has_line(gray.h, vertical, &|y, x| gray.at(x, y))
        && has_line(gray.h, vertical, &|y, x| gray.at(gray.w - 1 - x, y));
    let (right, bottom) = (gray.w as f64 - 2.0, gray.h as f64 - 2.0);
    framed.then_some([[1.0, 1.0], [right, 1.0], [right, bottom], [1.0, bottom]])
}

fn ink_quad(gray: &Img, ink: &Img) -> Result<[Point; 4], AlignmentError> {
    let ink_unit = Img {
        w: ink.w,
        h: ink.h,
        px: ink.px.iter().map(|v| v / 255.0).collect(),
    };
    let mut mask = img::box_filter(&ink_unit, 24, 24);
    for value in &mut mask.px {
        *value = f32::from(*value > 0.18);
    }
    let mask = img::morph_close(&mask, 25);
    let contour = match img::largest_external_contour(&mask) {
        None => return digital_sheet_quad(gray).ok_or((Stage::Deskew, "ink_blob_not_found")),
        Some(contour) if img::contour_area(&contour) < 0.04 * gray.px.len() as f64 => {
            return digital_sheet_quad(gray).ok_or((Stage::Deskew, "ink_blob_too_small"));
        }
        Some(contour) => contour,
    };
    let polygon = img::approx_poly_dp(&contour, 0.009 * img::arc_length(&contour));
    let corners = polygon
        .try_into()
        .unwrap_or_else(|_| img::min_area_rect(&contour));
    let corners = order_corners(&corners);
    if !img::is_convex_quad(&corners) {
        return Err((Stage::Deskew, "invalid_ink_blob_corners"));
    }
    Ok(corners)
}

fn normalize(gray: &Img) -> Img {
    let low = img::gaussian_blur(&img::erode(gray, 9), 9.0, 9.0);
    let high = img::gaussian_blur(&img::dilate(gray, 9), 9.0, 9.0);
    let px = gray
        .px
        .iter()
        .zip(low.px)
        .zip(high.px)
        .map(|((&value, low), high)| {
            let low = low.min(high - 18.0);
            (255.0 * (value - low) / (high - low)).clamp(0.0, 255.0)
        })
        .collect();
    Img {
        w: gray.w,
        h: gray.h,
        px,
    }
}

fn deskew(
    gray: &Img,
    ink: &Img,
    corners: &[Point; 4],
    rows: usize,
) -> Result<(Img, usize, usize), AlignmentError> {
    let pitch = PITCH as f64;
    let width = ((COLS as f64 + 2.0 * FRAME_INSET) * pitch).round_ties_even() as usize;
    let height = ((rows as f64 + 2.0 * FRAME_INSET) * pitch).round_ties_even() as usize;
    let (w, h) = (width + 2 * PAD, height + 2 * PAD);
    let (pad, right, bottom) = (PAD as f64, (PAD + width) as f64, (PAD + height) as f64);
    let target = [[pad, pad], [right, pad], [right, bottom], [pad, bottom]];
    let transform = img::perspective_transform(corners, &target)
        .ok_or((Stage::Deskew, "invalid_ink_blob_corners"))?;
    let mut ink = img::warp_perspective(ink, transform, w, h);
    // The reference warps the thresholded mask and grayscale input as u8.
    for value in &mut ink.px {
        *value = value.round();
    }
    let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
    let (left, right) = (PAD + width / 4, PAD + 3 * width / 4);
    let mut best = (f64::NEG_INFINITY, [0.0; 6]);
    for step in 0..17 {
        let angle = -1.2 + step as f64 * 0.15;
        let matrix = img::rotation_matrix_2d(cx, cy, angle);
        let rotated = img::warp_affine(&ink, matrix, left..right, PAD..PAD + height);
        let profile: Vec<_> = (0..height)
            .map(|y| {
                rotated.row(y).iter().filter(|&&v| v >= 120.5).count() as f64
                    / (right - left) as f64
            })
            .collect();
        let differences: Vec<_> = profile.windows(2).map(|pair| pair[1] - pair[0]).collect();
        let differences: Vec<_> = differences
            .windows(2)
            .map(|pair| pair[1] - pair[0])
            .collect();
        let sharpness = differences
            .windows(2)
            .map(|pair| (pair[1] - pair[0]).powi(2))
            .sum::<f64>()
            / (height - 3) as f64;
        if sharpness > best.0 {
            best = (sharpness, matrix);
        }
    }
    let [a, b, c, d, e, f] = best.1;
    let rotate = [a, b, c, d, e, f, 0.0, 0.0, 1.0];
    let mut photo = img::warp_perspective(gray, img::multiply_3x3(rotate, transform), w, h);
    for value in &mut photo.px {
        *value = value.round();
    }
    Ok((normalize(&photo), width, height))
}

/// Find the best path through a row-major score grid.
fn continuous_path(score: &[f64], width: usize, steps: &[isize], penalty: f64) -> Vec<usize> {
    let height = score.len() / width;
    let mut cumulative = score[..width].to_vec();
    let mut next = vec![0.0; width];
    let mut back = vec![0; score.len()];
    let moves: Vec<_> = steps
        .iter()
        .map(|&step| (step, penalty * (step * step) as f64))
        .collect();
    for y in 1..height {
        for x in 0..width {
            let mut best = f64::NEG_INFINITY;
            for &(step, cost) in &moves {
                if let Some(prev) = x.checked_add_signed(step).filter(|&prev| prev < width) {
                    let candidate = cumulative[prev] - cost;
                    if candidate > best {
                        best = candidate;
                        back[y * width + x] = prev;
                    }
                }
            }
            next[x] = score[y * width + x] + best;
        }
        std::mem::swap(&mut cumulative, &mut next);
    }
    let mut path = vec![0; height];
    path[height - 1] = first_argmax(&cumulative);
    for y in (1..height).rev() {
        path[y - 1] = back[y * width + path[y]];
    }
    path
}

fn first_argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..values.len() {
        if values[i] > values[best] {
            best = i;
        }
    }
    best
}

struct Edge {
    positions: Vec<f64>,
    path: Vec<f64>,
}

impl Edge {
    fn at(&self, position: f64) -> f64 {
        img::interp(position, &self.positions, &self.path)
    }
}

fn track_edge(blur: &Img, along: usize, across: usize) -> Edge {
    let positions: Vec<_> = (PAD - 12..along + 13).step_by(3).collect();
    let search = across - 70..across + 71;
    let mut score = Vec::with_capacity(positions.len() * search.len());
    for &pos in &positions {
        for s in search.clone() {
            let contrast = blur.at(s - 5, pos).min(blur.at(s + 5, pos)) - blur.at(s, pos);
            score.push(f64::from(contrast) - 0.16 * s.abs_diff(across) as f64);
        }
    }
    let path: Vec<_> = continuous_path(&score, search.len(), &STEPS, 4.0)
        .iter()
        .map(|&i| (search.start + i) as f32)
        .collect();
    Edge {
        positions: positions.into_iter().map(|pos| pos as f64).collect(),
        path: img::gaussian_smooth_1d(&path, 3.0)
            .into_iter()
            .map(f64::from)
            .collect(),
    }
}

fn frame_grid(photo: &Img, width: usize, height: usize) -> Img {
    let blur = img::box_filter(photo, 3, 15);
    let left = track_edge(&blur, PAD + height, PAD);
    let right = track_edge(&blur, PAD + height, PAD + width);
    let blur = img::box_filter(&photo.transpose(), 3, 15);
    let top = track_edge(&blur, PAD + width, PAD);
    let bottom = track_edge(&blur, PAD + width, PAD + height);
    let [tl, tr, bl, br] = [
        (&left, &top, PAD, PAD),
        (&right, &top, PAD + width, PAD),
        (&left, &bottom, PAD, PAD + height),
        (&right, &bottom, PAD + width, PAD + height),
    ]
    .map(|(vertical, horizontal, x, y)| {
        let (mut x, mut y) = (x as f64, y as f64);
        for _ in 0..4 {
            x = vertical.at(y);
            y = horizontal.at(x);
        }
        [x, y]
    });
    let horizontal: Vec<_> = (0..=width)
        .map(|col| {
            let u = col as f64 / width as f64;
            (
                u,
                top.at(tl[0] + u * (tr[0] - tl[0])),
                bottom.at(bl[0] + u * (br[0] - bl[0])),
            )
        })
        .collect();
    let vertical: Vec<_> = (0..=height)
        .map(|row| {
            let v = row as f64 / height as f64;
            (
                v,
                left.at(tl[1] + v * (bl[1] - tl[1])),
                right.at(tr[1] + v * (br[1] - tr[1])),
            )
        })
        .collect();
    Img::from_fn(width + 1, height + 1, |col, row| {
        let (u, top, bottom) = horizontal[col];
        let (v, left, right) = vertical[row];
        img::sample(
            photo,
            ((1.0 - u) * left + u * right) as f32,
            ((1.0 - v) * top + v * bottom) as f32,
        )
    })
}

fn ink_profile(image: &Img, columns: Range<usize>) -> Vec<f64> {
    (0..image.h)
        .map(|y| {
            image.row(y)[columns.clone()]
                .iter()
                .filter(|&&v| v < 120.0)
                .count() as f64
                / columns.len() as f64
        })
        .collect()
}

fn sync_lattice(
    profile: &[f64],
    targets: &[f64],
    pitch: f64,
    hints: Option<&[f64]>,
) -> Result<Vec<f64>, AlignmentError> {
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    let length = (2.0 * pitch).round_ties_even() as usize;
    let smooth = img::convolve_same(profile, &vec![1.0 / length as f64; length]);
    let window = (7.0 * pitch).round_ties_even() as isize;
    let width = (1.5 * pitch).round_ties_even() as isize;
    let sample = |y: isize| smooth[y.clamp(0, smooth.len() as isize - 1) as usize];
    let mut candidates = Vec::with_capacity(targets.len());
    for &hint in hints.unwrap_or(targets) {
        let center = hint.round_ties_even() as isize;
        let mut dips = Vec::new();
        for y in center - window + 1..center + window {
            let (before, after) = (sample(y - 4 * width), sample(y + 4 * width));
            let segment = sample(y);
            let evidence = 0.75 * before.max(after) + 0.25 * before.min(after) - segment;
            if segment <= sample(y - 1)
                && segment <= sample(y + 1)
                && evidence > 0.12
                && segment < 0.41
            {
                dips.push((y, evidence));
            }
        }
        if dips.is_empty() {
            return Err((Stage::Lattice, "sync_dip_not_found"));
        }
        candidates.push(dips);
    }

    let mut paths: Vec<_> = candidates[0]
        .iter()
        .map(|&(y, strength)| (vec![y], strength))
        .collect();
    for (index, dips) in candidates.iter().enumerate().skip(1) {
        let gap = targets[index] - targets[index - 1];
        let mut next: Vec<(Vec<isize>, f64)> = Vec::new();
        // Keep the insertion order of pairs for NumPy's first-maximum rule.
        let mut pairs: HashMap<(isize, isize), usize> = HashMap::new();
        for (path, score) in &paths {
            let prev = path[index - 1];
            for &(y, strength) in dips {
                let spacing = y - prev;
                let change = if index < 2 {
                    0
                } else {
                    spacing - (prev - path[index - 2])
                };
                if (spacing as f64 - gap).abs() > 5.0 * pitch || change.abs() as f64 > 4.0 * pitch {
                    continue;
                }
                let value = score + strength
                    - 0.008 * ((spacing as f64 - gap) / pitch).powi(2)
                    - 0.025 * (change as f64 / pitch).powi(2);
                let pos = *pairs.entry((prev, y)).or_insert(next.len());
                if pos == next.len() {
                    next.push((path.iter().copied().chain([y]).collect(), value));
                } else if value > next[pos].1 {
                    next[pos] = (path.iter().copied().chain([y]).collect(), value);
                }
            }
        }
        if next.is_empty() {
            return Err((Stage::Lattice, "invalid_sync_lattice"));
        }
        paths = next;
    }
    let scores: Vec<_> = paths.iter().map(|(_, score)| *score).collect();
    Ok(paths[first_argmax(&scores)]
        .0
        .iter()
        .map(|&y| y as f64)
        .collect())
}

fn edge_phase(
    image: &Img,
    perpendicular_sigma: f64,
    region: Range<usize>,
    first_row: usize,
    row_stride: usize,
) -> Img {
    let omega = TAU / PITCH as f64;
    let waves: Vec<_> = (0..image.w).map(|x| (omega * x as f64).sin_cos()).collect();
    let energy = img::sobel_x_abs(image);
    let real = Img::from_fn(image.w, image.h, |x, y| {
        (f64::from(energy.at(x, y)) * waves[x].1) as f32
    });
    let imag = Img::from_fn(image.w, image.h, |x, y| {
        (f64::from(energy.at(x, y)) * waves[x].0) as f32
    });
    let real =
        img::gaussian_blur_sampled_rows(&real, 8.0, perpendicular_sigma, first_row, row_stride);
    let imag =
        img::gaussian_blur_sampled_rows(&imag, 8.0, perpendicular_sigma, first_row, row_stride);
    let mut px = Vec::with_capacity(region.len() * real.h);
    for y in 0..real.h {
        let mut angles: Vec<_> = region
            .clone()
            .map(|x| f64::from(imag.at(x, y).atan2(real.at(x, y))))
            .collect();
        img::unwrap(&mut angles);
        px.extend(angles.into_iter().map(|angle| (angle / omega) as f32));
    }
    Img {
        w: region.len(),
        h: real.h,
        px,
    }
}

fn invert_axis(index: &mut [f64], pixels: &[f64], cells: Range<usize>) -> Vec<f32> {
    for i in 1..index.len() {
        index[i] = index[i].max(index[i - 1]);
    }
    cells
        .map(|cell| img::interp(cell as f64 + 0.5, index, pixels) as f32)
        .collect()
}

fn column_centers(frame: &Img) -> Img {
    let pitch = PITCH as f64;
    let inset = (FRAME_INSET + 0.36) * pitch;
    let start = (inset + 4.0 * pitch).round_ties_even() as usize;
    let stop = frame.w - start;
    let pixels: Vec<_> = (start..stop).map(|x| x as f64).collect();
    let phase = edge_phase(frame, 36.0, start..stop, 0, 1);
    let mut px = Vec::with_capacity(COLS * frame.h);
    for y in 0..frame.h {
        let row = phase.row(y);
        let shift = PITCH as f32 * ((row[0] - inset as f32) / PITCH as f32).round_ties_even();
        let mut index: Vec<_> = pixels
            .iter()
            .zip(row)
            .map(|(&pixel, &phase)| (pixel - f64::from(phase - shift)) / pitch)
            .collect();
        let mut centers = invert_axis(&mut index, &pixels, 0..COLS);
        for i in 0..4 {
            centers[i] = centers[4] + (i as f32 - 4.0) * PITCH as f32;
            centers[COLS - 4 + i] = centers[COLS - 5] + (i + 1) as f32 * PITCH as f32;
        }
        px.extend(centers);
    }
    Img {
        w: COLS,
        h: frame.h,
        px,
    }
}

fn band_paths(strip: &Img, dips: &[f64]) -> Vec<Vec<f32>> {
    let patterns = [syncband::start_band()]
        .into_iter()
        .chain((0..dips.len()).map(syncband::sync_band))
        .chain([syncband::end_band()]);
    let inset = (FRAME_INSET + 4.0) * PITCH as f64;
    let targets = [inset]
        .into_iter()
        .chain(dips.iter().copied())
        .chain([strip.h as f64 - 1.0 - inset]);
    patterns
        .zip(targets)
        .map(|(pattern, target)| {
            let start = target.round_ties_even() as isize - 24;
            let score = Img::from_fn(COLS, 49, |col, row| {
                let pos = (start + row as isize) as f32;
                pattern
                    .iter()
                    .enumerate()
                    .map(|(r, expected)| {
                        let sample =
                            img::sample(strip, col as f32, pos + (r as f32 - 3.5) * PITCH as f32);
                        if expected[col] {
                            127.5 - sample
                        } else {
                            sample - 127.5
                        }
                    })
                    .sum()
            });
            let score: Vec<_> = img::gaussian_blur(&score, 5.0, 1.0)
                .transpose()
                .px
                .into_iter()
                .map(f64::from)
                .collect();
            let path: Vec<_> = continuous_path(&score, 49, &STEPS, 10.0)
                .into_iter()
                .map(|i| (start + i as isize) as f32)
                .collect();
            img::gaussian_smooth_1d(&path, 3.0)
        })
        .collect()
}

fn anchors(rows: usize, slots: &[usize]) -> impl Iterator<Item = usize> + '_ {
    [4].into_iter()
        .chain(slots.iter().map(|slot| slot * SIDE + 4))
        .chain([rows - 4])
}

fn interpolate_bands(rows: usize, slots: &[usize], paths: &[Vec<f32>]) -> Img {
    let anchors: Vec<_> = anchors(rows, slots).map(|a| a as f64).collect();
    let width = paths[0].len();
    let mut y = Img::from_fn(width, rows * PITCH + 1, |_, _| 0.0);
    for col in 0..width {
        let path: Vec<_> = paths.iter().map(|row| f64::from(row[col])).collect();
        for i in 0..y.h {
            let t = i as f64 / PITCH as f64;
            let value = if i < 4 * PITCH {
                path[0] + (t - 4.0) * PITCH as f64
            } else if i >= y.h - 4 * PITCH {
                path[path.len() - 1] + (t - rows as f64 + 4.0) * PITCH as f64
            } else {
                img::interp(t, &anchors, &path)
            };
            y.px[i * width + col] = value as f32;
        }
    }
    y
}

fn row_centers(strip: &Img, y: &Img, slots: &[usize]) -> Img {
    let rectified = Img::from_fn(COLS, y.h, |x, row| {
        img::sample(strip, x as f32, y.at(x, row))
    });
    let expanded = img::resize_linear(&rectified, COLS * PITCH, y.h).transpose();
    let phase = edge_phase(&expanded, 45.0, 0..expanded.w, PITCH / 2, PITCH);
    let rows = (y.h - 1) / PITCH;
    let anchors: Vec<_> = anchors(rows, slots).collect();
    let mut centers = Img::from_fn(rows, COLS, |_, _| 0.0);
    for (j, pair) in anchors.windows(2).enumerate() {
        let (lo, hi) = (pair[0], pair[1]);
        let first = if j == 0 { 0 } else { lo };
        let stop = if j == anchors.len() - 2 { rows } else { hi };
        let pixels: Vec<_> = (first * PITCH..=stop * PITCH).map(|x| x as f64).collect();
        let shoulders =
            ((lo + 3) * PITCH..(lo + 6) * PITCH).chain((hi - 6) * PITCH..(hi - 3) * PITCH);
        for col in 0..COLS {
            let phase = phase.row(col);
            let mut samples: Vec<_> = shoulders.clone().map(|i| phase[i]).collect();
            samples.sort_unstable_by(f32::total_cmp);
            let middle = samples.len() / 2;
            let reference = (samples[middle - 1] + samples[middle]) / 2.0;
            let shift = PITCH as f32 * (reference / PITCH as f32).round_ties_even();
            let mut index: Vec<_> = pixels
                .iter()
                .map(|&pixel| {
                    (pixel - f64::from(phase[pixel as usize]) + f64::from(shift)) / PITCH as f64
                })
                .collect();
            let interval = invert_axis(&mut index, &pixels, first..stop);
            centers.row_mut(col)[first..stop].copy_from_slice(&interval);
        }
    }
    Img::from_fn(COLS, rows, |col, row| {
        img::sample(y, col as f32, centers.at(row, col))
    })
}

fn targets(slots: &[usize], pad: usize) -> Vec<f64> {
    slots
        .iter()
        .map(|slot| pad as f64 + ((slot * SIDE + 4) as f64 + FRAME_INSET) * PITCH as f64)
        .collect()
}

struct Frame {
    frame: Img,
    x: Img,
    strip: Img,
    profile: Vec<f64>,
}

impl Frame {
    fn new(frame: Img) -> Self {
        let x = column_centers(&frame);
        let strip = Img::from_fn(COLS, frame.h, |col, row| {
            img::sample(&frame, x.at(col, row), row as f32)
        });
        let profile = ink_profile(&strip, COLS / 2..COLS * 7 / 8);
        Self {
            frame,
            x,
            strip,
            profile,
        }
    }
}

fn sample_grid(
    frame: &Frame,
    rows: usize,
    slots: &[usize],
    hints: Option<&[f64]>,
) -> Result<Img, AlignmentError> {
    let dips = sync_lattice(&frame.profile, &targets(slots, 0), PITCH as f64, hints)?;
    let paths = band_paths(&frame.strip, &dips);
    if paths.windows(2).any(|pair| {
        pair[0]
            .iter()
            .zip(&pair[1])
            .any(|(&a, &b)| b - a < (8 * PITCH) as f32)
    }) {
        return Err((Stage::Sample, "invalid_band_paths"));
    }
    let y = interpolate_bands(rows, slots, &paths);
    let source_y = row_centers(&frame.strip, &y, slots);
    let blurred = img::gaussian_blur(&frame.frame, 1.1, 1.1);
    let sharpened = Img::from_fn(frame.frame.w, frame.frame.h, |x, y| {
        let value = frame.frame.at(x, y);
        (value + 0.7 * (value - blurred.at(x, y))).clamp(0.0, 255.0)
    });
    Ok(Img::from_fn(COLS, rows, |col, row| {
        let anchored = row < SIDE || row >= rows - SIDE;
        let source_y = if anchored {
            y.at(col, row * PITCH + PITCH / 2)
        } else {
            source_y.at(col, row)
        };
        let source_x = img::sample(&frame.x, col as f32, source_y);
        let image = if anchored { &frame.frame } else { &sharpened };
        img::sample(image, source_x, source_y)
    }))
}

fn read_data(scores: &Img) -> (Vec<Option<u64>>, HashSet<usize>) {
    let block_rows = scores.h / SIDE;
    let physical: Vec<_> = (0..block_rows * BLOCK_COLS)
        .map(|pos| {
            let (top, left) = (pos / BLOCK_COLS * SIDE, pos % BLOCK_COLS * SIDE);
            let mut ordered: [(usize, f32); SIDE * SIDE] =
                std::array::from_fn(|i| (i, scores.at(left + i % SIDE, top + i / SIDE)));
            ordered.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            let margin = (ordered[BLACK_COUNT].1 - ordered[BLACK_COUNT - 1].1) / 255.0;
            if margin < MIN_MARGIN {
                return None;
            }
            let mut pattern = [[false; SIDE]; SIDE];
            for &(i, _) in &ordered[..BLACK_COUNT] {
                pattern[i / SIDE][i % SIDE] = true;
            }
            pattern_to_rank(&pattern).ok()
        })
        .collect();
    let physical_order = interleave::permutation(block_rows, BLOCK_COLS);
    let erasures = physical_order
        .iter()
        .zip(&physical)
        .filter_map(|(&index, rank)| rank.is_none().then_some(index))
        .collect();
    let logical = interleave::permute(&physical, &interleave::inverse_permutation(&physical_order));
    (logical, erasures)
}

fn assess_bands(scores: &Img, slots: &[usize]) -> bool {
    slots.iter().enumerate().all(|(number, &slot)| {
        let field = std::array::from_fn(|row| {
            std::array::from_fn(|col| scores.at(col, slot * SIDE + 2 + row) < 127.5)
        });
        syncband::read_number_field(&field) == Some(number)
    })
}

fn data_scores(mut scores: Img, slots: &[usize]) -> Img {
    let total_slots = scores.h / SIDE;
    let mut next = 0;
    for slot in 1..total_slots - 1 {
        if slots.binary_search(&slot).is_ok() {
            continue;
        }
        let start = slot * SIDE * COLS;
        scores.px.copy_within(start..start + SIDE * COLS, next);
        next += SIDE * COLS;
    }
    scores.px.truncate(next);
    scores.h = next / COLS;
    scores
}

fn rotate_gray(img: &GrayView<'_>, quarter_turns: usize) -> Img {
    let (w, h) = (img.width, img.height);
    let pixel = |x, y| f32::from(img.data[y * w + x]);
    match quarter_turns {
        0 => Img::from_fn(w, h, pixel),
        1 => Img::from_fn(h, w, |x, y| pixel(y, h - 1 - x)),
        2 => Img::from_fn(w, h, |x, y| pixel(w - 1 - x, h - 1 - y)),
        3 => Img::from_fn(h, w, |x, y| pixel(w - 1 - y, x)),
        _ => unreachable!(),
    }
}

/// Search-effort options for [`read_photo_with_options`].
///
/// The defaults reproduce [`read_photo`]'s full search: all four
/// orientations, slot counts within +/-4 of the aspect estimate, and
/// K tried in the order 8, 4, 16. The fast path (live camera frames,
/// which arrive upright at a known sheet size) narrows all three.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReadOptions {
    /// Only try the upright orientation (quarter_turns = 0).
    pub skip_rotation: bool,
    /// Preferred total slot count: tried first, and the candidate
    /// window narrows to hint +/- 1 (instead of estimate +/- 4).
    pub slots_hint: Option<usize>,
    /// Preferred sync-band spacing K: tried before the defaults.
    pub k_hint: Option<usize>,
}

fn k_order(options: &ReadOptions) -> Vec<usize> {
    let mut order: Vec<usize> = Vec::with_capacity(4);
    if let Some(k) = options.k_hint {
        if (1..=64).contains(&k) {
            order.push(k);
        }
    }
    for k in [8, 4, 16] {
        if !order.contains(&k) {
            order.push(k);
        }
    }
    order
}

/// Decode one photo with the full default search.
pub fn read_photo(img: &GrayView<'_>) -> Result<ReadReport, ReadError> {
    read_photo_with_options(img, &ReadOptions::default())
}

/// Decode one photo, with caller control over the search effort.
pub fn read_photo_with_options(
    img: &GrayView<'_>,
    options: &ReadOptions,
) -> Result<ReadReport, ReadError> {
    if img.width == 0
        || img.height == 0
        || img.width.checked_mul(img.height) != Some(img.data.len())
    {
        return Err(ReadError {
            stage: "input".into(),
            reason: "image_unreadable".into(),
        });
    }
    let mut failure: Option<AlignmentError> = None;
    let mut record_failure = |error: AlignmentError| {
        if failure.is_none_or(|previous| error.0 > previous.0) {
            failure = Some(error);
        }
    };
    let rotations: &[usize] = if options.skip_rotation { &[0] } else { &[0, 1, 2, 3] };
    for &quarter_turns in rotations {
        let gray = rotate_gray(img, quarter_turns);
        let ink = img::adaptive_threshold_inv(&gray, 31, 10.0);
        let corners = match ink_quad(&gray, &ink) {
            Ok(corners) => corners,
            Err(error) => {
                record_failure(error);
                continue;
            }
        };
        let [tl, tr, br, bl] = corners;
        let aspect = (img::distance(tl, bl) + img::distance(tr, br))
            / (img::distance(tl, tr) + img::distance(bl, br));
        let height_cells = aspect * (COLS as f64 + 2.0 * FRAME_INSET) - 2.0 * FRAME_INSET;
        let estimate = (height_cells / SIDE as f64).round_ties_even() as i64;
        let (center, radius) = match options.slots_hint {
            Some(hint) => (hint as i64, 1),
            None => (estimate, 4),
        };
        let low = center.saturating_sub(radius).max(8);
        let high = center.saturating_add(radius).min(160);
        let mut candidates: Vec<_> = (low..=high).collect();
        candidates.sort_by_key(|&slot| slot.abs_diff(center));
        for total_slots in candidates.into_iter().map(|slot| slot as usize) {
            let rows = total_slots * SIDE;
            let (photo, width, height) = match deskew(&gray, &ink, &corners, rows) {
                Ok(photo) => photo,
                Err(error) => {
                    record_failure(error);
                    continue;
                }
            };
            let profile = ink_profile(&photo, PAD + width / 2..PAD + width * 7 / 8);
            let frame = Frame::new(frame_grid(&photo, width, height));
            for k in k_order(options) {
                let slots = sync_slots(k, total_slots);
                let hints = sync_lattice(&profile, &targets(&slots, PAD), PITCH as f64, None)
                    .ok()
                    .map(|dips| {
                        dips.into_iter()
                            .map(|dip| dip - PAD as f64)
                            .collect::<Vec<_>>()
                    });
                let scores = match sample_grid(&frame, rows, &slots, hints.as_deref()) {
                    Ok(scores) => scores,
                    Err(error) => {
                        record_failure(error);
                        continue;
                    }
                };
                if !assess_bands(&scores, &slots) {
                    record_failure((Stage::Bands, "invalid_band_numbers"));
                    continue;
                }
                let (ranks, erasures) = read_data(&data_scores(scores, &slots));
                match decode_payload(&ranks, BLOCK_COLS, &erasures) {
                    Ok(payload) => {
                        return Ok(ReadReport {
                            payload,
                            bands_found: slots.len(),
                            band_numbers_ok: true,
                            erasures: erasures.len(),
                            total_slots,
                            k,
                            quarter_turns,
                        });
                    }
                    Err(error) => record_failure((Stage::Decode, error.reason)),
                }
            }
        }
    }
    let (stage, reason) = failure.unwrap_or((Stage::Deskew, "invalid_structure"));
    Err(ReadError {
        reason: reason.into(),
        stage: stage.name().into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_table() {
        assert_eq!(sync_slots(4, 41), [5, 10, 15, 20, 25, 30, 35]);
        assert_eq!(sync_slots(8, 37), [9, 18, 27]);
        assert_eq!(sync_slots(16, 35), [17]);
        assert_eq!(sync_slots(8, 44), [9, 18, 27, 36]);
    }

    #[test]
    fn continuous_path_follows_curved_edge() {
        let path = [2, 2, 3, 4, 4, 3, 2];
        let mut score = vec![0.0; path.len() * 12];
        for (y, &x) in path.iter().enumerate() {
            score[y * 12 + x] = 10.0;
        }
        score[3 * 12 + 10] = 25.0;
        assert_eq!(continuous_path(&score, 12, &[-1, 0, 1], 0.5), path);
    }

    #[test]
    fn sync_lattice_matches_planted_dips() {
        let targets = [160.0, 360.0, 560.0, 760.0];
        let centers = [156, 359, 564, 771];
        let mut profile = vec![0.52; 920];
        for center in centers {
            profile[center - 8..center + 9].fill(0.19);
        }
        profile[382..399].fill(0.04);
        let matched = sync_lattice(&profile, &targets, 5.0, None).unwrap();
        for (actual, expected) in matched.into_iter().zip(centers) {
            assert!((actual - expected as f64).abs() <= 4.0);
        }

        profile[750..800].fill(0.52);
        assert_eq!(
            sync_lattice(&profile, &targets, 5.0, None),
            Err((Stage::Lattice, "sync_dip_not_found"))
        );
    }

    #[test]
    fn invert_axis_interpolates_fractional_coordinates() {
        let pixels = [10.0, 14.0, 18.0];
        assert_eq!(
            invert_axis(&mut [0.0, 1.0, 2.0], &pixels, 0..2),
            [12.0, 16.0]
        );
        assert_eq!(
            invert_axis(&mut [0.25, 1.25, 2.25], &pixels, 0..2),
            [11.0, 15.0]
        );
    }

    #[test]
    fn interpolate_bands_uses_each_column_and_interval() {
        let paths = vec![vec![20.0, 22.0], vec![100.0, 106.0], vec![196.0, 205.0]];
        let y = interpolate_bands(40, &[2], &paths);
        for (row, path) in [4, 20, 36].into_iter().zip(paths) {
            assert_eq!(y.row(row * PITCH), path);
        }
        assert_eq!(y.row(12 * PITCH), [60.0, 64.0]);
        assert_eq!(y.row(28 * PITCH), [148.0, 155.5]);
        assert_eq!(y.row(0), [0.0, 2.0]);
        assert_eq!(y.row(y.h - 1), [216.0, 225.0]);
    }

    #[test]
    fn soft_read_deinterleaves_and_erases_low_margin() {
        let rows = 2;
        let logical: Vec<_> = (0..(rows * BLOCK_COLS) as u64).collect();
        let order = interleave::permutation(rows, BLOCK_COLS);
        let physical = interleave::permute(&logical, &order);
        let truth = crate::cells::ranks_to_cells(&physical, BLOCK_COLS).unwrap();
        let scores = Img::from_fn(COLS, rows * SIDE, |col, row| {
            let (black, white) = match (row / SIDE, col / SIDE) {
                (0, 0) => (100.0, 125.0),
                (0, 1) => (100.0, 125.5),
                _ => (5.0, 250.0),
            };
            if truth[row][col] {
                black
            } else {
                white
            }
        });
        let mut expected: Vec<_> = logical.into_iter().map(Some).collect();
        expected[order[0]] = None;
        let (ranks, erasures) = read_data(&scores);
        assert_eq!(ranks, expected);
        assert_eq!(erasures, HashSet::from([order[0]]));
    }

    #[test]
    fn assess_bands_checks_number_field_and_parity() {
        let slots = sync_slots(8, 37);
        let mut scores = Img::from_fn(COLS, 37 * SIDE, |_, _| 255.0);
        for (number, &slot) in slots.iter().enumerate() {
            for (r, row) in syncband::sync_band(number).iter().enumerate() {
                for (score, &black) in scores.row_mut(slot * SIDE + r).iter_mut().zip(row) {
                    *score = if black { 0.0 } else { 255.0 };
                }
            }
        }
        assert!(assess_bands(&scores, &slots));
        for row in 2..6 {
            scores.row_mut(slots[1] * SIDE + row)[COLS - BLOCK_COLS..].fill(255.0);
        }
        assert!(!assess_bands(&scores, &slots));
    }

    #[test]
    fn blank_image_returns_missing_ink_blob() {
        let gray = GrayView {
            width: 32,
            height: 32,
            data: &[255; 32 * 32],
        };
        let error = read_photo(&gray).unwrap_err();
        assert_eq!(error.stage, "deskew");
        assert_eq!(error.reason, "ink_blob_not_found");
    }
}
