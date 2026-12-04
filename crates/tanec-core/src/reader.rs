use std::{
    collections::{HashMap, HashSet},
    f64::consts::TAU,
    fmt,
    ops::Range,
};

use crate::{
    cells::{pattern_to_rank, SIDE},
    codec::{analyze_erasures, decode_payload_with_alternates, BLACK_COUNT, MAX_FREE_VARIABLES},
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

/// v0.3 pipeline caps. The entry stage rotates and caps the long edge
/// at 1920 px in one pass; sheet detection (binarize + ink quad) runs
/// on a further downscale (long edge 1440 px); only the deskew and
/// sampling stages work at the capped resolution.
pub const ENTRY_CAP: usize = 1920;
pub const DETECT_LONG_EDGE: usize = 1440;
/// Camera gate: the pre-flight check runs on a copy with this long
/// edge, at GATE_PITCH strip pitch.
pub const GATE_LONG_EDGE: usize = 1024;
const GATE_PITCH: f64 = 3.0;
/// Total sampling attempts allowed on the gated fast path.
const FAST_ATTEMPT_BUDGET: usize = 8;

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
    /// Frames averaged into the strip this report was decoded
    /// from (1 for the single-frame readers).
    pub frames_used: usize,
    /// Frames fed to the batch reader that produced no strip
    /// and were skipped (0 for the single-frame readers).
    pub frames_skipped: usize,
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
    // The illumination fields are smooth by construction (a morphology
    // opening/closing followed by a sigma-9 blur), so estimate them at
    // half resolution and upsample: materially the same fields for a
    // fraction of the blur cost, which dominated the deskew stage.
    let half = img::resize_linear(gray, (gray.w / 2).max(1), (gray.h / 2).max(1));
    let low = img::gaussian_blur(&img::erode(&half, 5), 4.5, 4.5);
    let high = img::gaussian_blur(&img::dilate(&half, 5), 4.5, 4.5);
    let low = img::resize_linear(&low, gray.w, gray.h);
    let high = img::resize_linear(&high, gray.w, gray.h);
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
    corners: &[Point; 4],
    ink: &Img,
    ink_corners: &[Point; 4],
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
    // Residual-rotation search on a half-size warp of the thresholded
    // ink (which itself may come from the downscaled detection copy):
    // the sharpness peak sits at the same angle, and the search warps
    // were a large share of the deskew cost at full size. Only the
    // winning angle is carried into the full-size rotation below.
    let half_target = target.map(|point| [point[0] / 2.0, point[1] / 2.0]);
    let ink_transform = img::perspective_transform(ink_corners, &half_target)
        .ok_or((Stage::Deskew, "invalid_ink_blob_corners"))?;
    let mut ink = img::warp_perspective(ink, ink_transform, w / 2, h / 2);
    // The reference warps the thresholded mask and grayscale input as u8.
    for value in &mut ink.px {
        *value = value.round();
    }
    let (cx, cy) = (w as f64 / 4.0, h as f64 / 4.0);
    let (left, right) = ((PAD + width / 4) / 2, (PAD + 3 * width / 4) / 2);
    let (top, search_height) = (PAD / 2, height / 2);
    let mut best = (f64::NEG_INFINITY, 0.0);
    for step in 0..17 {
        let angle = -1.2 + step as f64 * 0.15;
        let matrix = img::rotation_matrix_2d(cx, cy, angle);
        let rotated = img::warp_affine(&ink, matrix, left..right, top..top + search_height);
        let profile: Vec<_> = (0..search_height)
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
            / (search_height - 3) as f64;
        if sharpness > best.0 {
            best = (sharpness, angle);
        }
    }
    let [a, b, c, d, e, f] =
        img::rotation_matrix_2d(w as f64 / 2.0, h as f64 / 2.0, best.1);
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

/// Column sampling centers for one frame image. `anchor_delta`
/// shifts the integer anchor — the whole-cell shift that aligns
/// the measured left-edge phase onto the cell grid — by that many
/// cells from its nominal rounding. The nominal anchor rests on a
/// single phase measurement and sits on a rounding cliff: the
/// exp4 wave_x measurements showed a 1 px input shift flipping it
/// by a full cell, after which every sampled column is off by one
/// and the sheet is unreadable. Readers therefore treat the
/// anchor as a small candidate set {0, +1, -1} and let band
/// validation and the payload CRC judge between them.
fn column_centers(frame: &Img, anchor_delta: i32, frame_inset: f64) -> Img {
    let pitch = PITCH as f64;
    let inset = (frame_inset + 0.36) * pitch;
    let start = (inset + 4.0 * pitch).round_ties_even() as usize;
    let stop = frame.w - start;
    let pixels: Vec<_> = (start..stop).map(|x| x as f64).collect();
    let phase = edge_phase(frame, 36.0, start..stop, 0, 1);
    let mut px = Vec::with_capacity(COLS * frame.h);
    for y in 0..frame.h {
        let row = phase.row(y);
        let shift = PITCH as f32 * ((row[0] - inset as f32) / PITCH as f32).round_ties_even()
            + anchor_delta as f32 * PITCH as f32;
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

fn band_paths(strip: &Img, dips: &[f64], frame_inset: f64) -> Vec<Vec<f32>> {
    let patterns = [syncband::start_band()]
        .into_iter()
        .chain((0..dips.len()).map(syncband::sync_band))
        .chain([syncband::end_band()]);
    let inset = (frame_inset + 4.0) * PITCH as f64;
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
    targets_with_inset(slots, pad, FRAME_INSET)
}

fn targets_with_inset(slots: &[usize], pad: usize, inset: f64) -> Vec<f64> {
    slots
        .iter()
        .map(|slot| pad as f64 + ((slot * SIDE + 4) as f64 + inset) * PITCH as f64)
        .collect()
}

struct Frame {
    frame: Img,
    x: Img,
    strip: Img,
    profile: Vec<f64>,
    /// The print-geometry inset the frame image was warped with:
    /// how many cells lie between the frame's outer edge and the
    /// first cell row/column. The stock pipeline's frames come from
    /// the M02S-geometry deskew (FRAME_INSET); the frame-rectangle
    /// path warps each candidate print geometry directly.
    inset: f64,
}

impl Frame {
    fn new(frame: Img) -> Self {
        Self::with_anchor(frame, 0)
    }

    fn with_anchor(frame: Img, anchor_delta: i32) -> Self {
        Self::with_params(frame, anchor_delta, FRAME_INSET)
    }

    /// A frame warped straight from a photographed frame rectangle
    /// under a candidate print-geometry inset.
    fn with_inset(frame: Img, inset: f64) -> Self {
        Self::with_params(frame, 0, inset)
    }

    fn with_params(frame: Img, anchor_delta: i32, inset: f64) -> Self {
        let x = column_centers(&frame, anchor_delta, inset);
        let strip = Img::from_fn(COLS, frame.h, |col, row| {
            img::sample(&frame, x.at(col, row), row as f32)
        });
        let profile = ink_profile(&strip, COLS / 2..COLS * 7 / 8);
        Self {
            frame,
            x,
            strip,
            profile,
            inset,
        }
    }

    /// The same frame image with the column anchor shifted by
    /// `delta` cells (column centers, strip, and profile are
    /// re-derived from the image).
    fn reanchored(&self, delta: i32) -> Self {
        Self::with_params(
            Img {
                w: self.frame.w,
                h: self.frame.h,
                px: self.frame.px.clone(),
            },
            delta,
            self.inset,
        )
    }
}

fn sample_grid(
    frame: &Frame,
    rows: usize,
    slots: &[usize],
    hints: Option<&[f64]>,
) -> Result<Img, AlignmentError> {
    let dips = sync_lattice(
        &frame.profile,
        &targets_with_inset(slots, 0, frame.inset),
        PITCH as f64,
        hints,
    )?;
    let paths = band_paths(&frame.strip, &dips, frame.inset);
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

/// Read the data blocks of a sampled score grid: each block's
/// rank (or erasure, when its margin is below MIN_MARGIN or its
/// top pattern is outside the alphabet), the erasure set, and
/// each erased block's alternate candidate ranks (keyed by
/// logical position) for the decoder's stage-3 search: the
/// block's own top pattern when it is in the alphabet, plus the
/// patterns one, two, and three boundary swaps away (exchanging
/// the lightest included cells for the darkest excluded ones),
/// most plausible first.
fn read_data_with_alternates(
    scores: &Img,
) -> (Vec<Option<u64>>, HashSet<usize>, HashMap<usize, Vec<u64>>) {
    let block_rows = scores.h / SIDE;
    let physical: Vec<(Option<u64>, Vec<u64>)> = (0..block_rows * BLOCK_COLS)
        .map(|pos| {
            let (top, left) = (pos / BLOCK_COLS * SIDE, pos % BLOCK_COLS * SIDE);
            let mut ordered: [(usize, f32); SIDE * SIDE] =
                std::array::from_fn(|i| (i, scores.at(left + i % SIDE, top + i / SIDE)));
            ordered.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            let margin = (ordered[BLACK_COUNT].1 - ordered[BLACK_COUNT - 1].1) / 255.0;
            let rank_of = |cells: &[usize]| -> Option<u64> {
                let mut pattern = [[false; SIDE]; SIDE];
                for &i in cells {
                    pattern[i / SIDE][i % SIDE] = true;
                }
                pattern_to_rank(&pattern).ok()
            };
            let top_cells: Vec<usize> = ordered[..BLACK_COUNT].iter().map(|&(i, _)| i).collect();
            let top_rank = rank_of(&top_cells);
            if margin >= MIN_MARGIN {
                return (top_rank, Vec::new());
            }
            let mut alternates: Vec<u64> = Vec::new();
            if let Some(rank) = top_rank {
                alternates.push(rank);
            }
            for depth in 0..3 {
                let mut cells = top_cells.clone();
                let leaving = ordered[BLACK_COUNT - 1 - depth].0;
                let entering = ordered[BLACK_COUNT + depth].0;
                if let Some(slot) = cells.iter().position(|&cell| cell == leaving) {
                    cells[slot] = entering;
                    if let Some(rank) = rank_of(&cells) {
                        if !alternates.contains(&rank) {
                            alternates.push(rank);
                        }
                    }
                }
            }
            (None, alternates)
        })
        .collect();
    let physical_order = interleave::permutation(block_rows, BLOCK_COLS);
    let erasures = physical_order
        .iter()
        .zip(&physical)
        .filter_map(|(&index, (rank, _))| rank.is_none().then_some(index))
        .collect();
    let ranks: Vec<Option<u64>> = physical.iter().map(|(rank, _)| *rank).collect();
    let logical = interleave::permute(&ranks, &interleave::inverse_permutation(&physical_order));
    let alternates: HashMap<usize, Vec<u64>> = physical_order
        .iter()
        .zip(&physical)
        .filter_map(|(&index, (_, options))| {
            (!options.is_empty()).then(|| (index, options.clone()))
        })
        .collect();
    (logical, erasures, alternates)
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

fn sample_u8(img: &GrayView<'_>, x: f64, y: f64) -> f32 {
    let (w, h) = (img.width as isize, img.height as isize);
    let x0 = x.floor() as isize;
    let y0 = y.floor() as isize;
    let fx = (x - x0 as f64) as f32;
    let fy = (y - y0 as f64) as f32;
    let at = |x: isize, y: isize| {
        f32::from(img.data[y.clamp(0, h - 1) as usize * img.width + x.clamp(0, w - 1) as usize])
    };
    let (a, b, c, d) = (
        at(x0, y0),
        at(x0 + 1, y0),
        at(x0, y0 + 1),
        at(x0 + 1, y0 + 1),
    );
    a * ((1.0 - fx) * (1.0 - fy)) + b * (fx * (1.0 - fy)) + c * ((1.0 - fx) * fy) + d * (fx * fy)
}

/// Rotate by quarter turns and cap the long edge in a single sampling
/// pass over the caller's bytes: the v0.3 entry stage, after which the
/// pipeline never touches the full-resolution source again.
fn capped_rotated(img: &GrayView<'_>, quarter_turns: usize, cap: usize) -> Img {
    let (w, h) = (img.width, img.height);
    let (rw, rh) = if quarter_turns % 2 == 0 {
        (w, h)
    } else {
        (h, w)
    };
    let scale = if rw.max(rh) > cap {
        cap as f64 / rw.max(rh) as f64
    } else {
        1.0
    };
    let out_w = ((rw as f64 * scale).round() as usize).max(1);
    let out_h = ((rh as f64 * scale).round() as usize).max(1);
    Img::from_fn(out_w, out_h, |x, y| {
        let rx = (x as f64 + 0.5) / scale - 0.5;
        let ry = (y as f64 + 0.5) / scale - 0.5;
        let (sx, sy) = match quarter_turns {
            0 => (rx, ry),
            1 => (ry, (h - 1) as f64 - rx),
            2 => ((w - 1) as f64 - rx, (h - 1) as f64 - ry),
            3 => ((w - 1) as f64 - ry, rx),
            _ => unreachable!(),
        };
        sample_u8(img, sx, sy)
    })
}

/// Downscale so the long edge is at most `long_edge` (a clone when the
/// image is already small enough). Aspect is preserved.
fn downscale_to(img: &Img, long_edge: usize) -> Img {
    let longest = img.w.max(img.h);
    if longest <= long_edge {
        return Img {
            w: img.w,
            h: img.h,
            px: img.px.clone(),
        };
    }
    let scale = long_edge as f64 / longest as f64;
    let w = ((img.w as f64 * scale).round() as usize).max(1);
    let h = ((img.h as f64 * scale).round() as usize).max(1);
    img::resize_linear(img, w, h)
}

fn scale_corners(corners: &[Point; 4], fx: f64, fy: f64) -> [Point; 4] {
    corners.map(|point| [point[0] * fx, point[1] * fy])
}

/// Position-only simulation of the product-code peeling decoder: an
/// erasure pattern is within correction capacity iff repeatedly
/// removing erasures that are alone in their row or column clears the
/// whole set. Mirrors `codec::decode_payload`'s peel step without
/// touching block values, so it can veto hopeless candidates cheaply.
/// Early-abort check for a sampled candidate: whether the erasure
/// pattern could still decode. This used to simulate peeling,
/// which vetoed patterns the decoder's linear stages solve
/// exactly; it is now the exact position analysis, extended for
/// the candidate search: when free variables remain, each of them
/// must have at least one alternate candidate and their count
/// must fit the search budget.
fn erasures_rescuable(
    erasures: &HashSet<usize>,
    block_rows: usize,
    alternates: &HashMap<usize, Vec<u64>>,
) -> bool {
    if erasures.len() <= 1 {
        return true;
    }
    let analysis = analyze_erasures(erasures, block_rows, BLOCK_COLS);
    analysis.unique
        || (analysis.free_positions.len() <= MAX_FREE_VARIABLES
            && analysis
                .free_positions
                .iter()
                .all(|pos| alternates.get(pos).is_some_and(|options| !options.is_empty())))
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
    /// Run the cheap camera gate first (the fast path): reject frames
    /// with no plausible sheet (ink quad, aspect, ink coverage)
    /// before paying for deskew and sampling. The gate's estimated
    /// geometry leads the main search. The gate never looks for the
    /// sync lattice -- see camera_gate's docs for why.
    pub camera_gate: bool,
    /// Batch accumulation mode: `false` (the default) weights each
    /// frame's cells by the square of the frame's margin in that
    /// block and lets a clearly dominant frame own its blocks
    /// outright; `true` keeps the plain averaging of v0.3.2 for
    /// A/B comparison.
    pub batch_plain_average: bool,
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

/// What the camera gate estimated about a frame, reused as leading
/// candidates by the main search.
struct GateOutcome {
    total_slots: usize,
    k: usize,
}

/// Area-average downscale: every output pixel is the coverage-
/// weighted mean of the source box it maps to. Unlike the
/// point-sampled bilinear resampling used elsewhere this is a true
/// decimation filter — point-sampling a fine cell grid folds it
/// into low-frequency moire, while the gate works on the
/// thresholded result either way, so the copy stays faithful
/// for the quad detection too.
fn downscale_area(img: &Img, w: usize, h: usize) -> Img {
    if img.w <= w && img.h <= h {
        return Img {
            w: img.w,
            h: img.h,
            px: img.px.clone(),
        };
    }
    let sx = img.w as f64 / w as f64;
    let sy = img.h as f64 / h as f64;
    let mut horiz = vec![0.0f32; img.h * w];
    for y in 0..img.h {
        for ox in 0..w {
            let x0 = ox as f64 * sx;
            let x1 = x0 + sx;
            let (mut sum, mut weight) = (0.0f64, 0.0f64);
            let mut xi = x0.floor() as usize;
            while (xi as f64) < x1 {
                let cover = ((xi as f64 + 1.0).min(x1) - (xi as f64).max(x0)).max(0.0);
                if cover > 0.0 {
                    sum += img.at(xi.min(img.w - 1), y) as f64 * cover;
                    weight += cover;
                }
                xi += 1;
            }
            horiz[y * w + ox] = (sum / weight.max(1e-9)) as f32;
        }
    }
    let tmp = Img {
        w,
        h: img.h,
        px: horiz,
    };
    let mut out = vec![0.0f32; w * h];
    for oy in 0..h {
        let y0 = oy as f64 * sy;
        let y1 = y0 + sy;
        for x in 0..w {
            let (mut sum, mut weight) = (0.0f64, 0.0f64);
            let mut yi = y0.floor() as usize;
            while (yi as f64) < y1 {
                let cover = ((yi as f64 + 1.0).min(y1) - (yi as f64).max(y0)).max(0.0);
                if cover > 0.0 {
                    sum += tmp.at(x, yi.min(tmp.h - 1)) as f64 * cover;
                    weight += cover;
                }
                yi += 1;
            }
            out[oy * w + x] = (sum / weight.max(1e-9)) as f32;
        }
    }
    Img { w, h, px: out }
}

/// ReadOptions.camera_gate's admission test. The gate answers one
/// question cheaply -- does this frame contain something shaped
/// like a Tanec sheet? -- on a small anti-aliased copy: an ink quad
/// (via ink_quad), an aspect that maps to a plausible slot count,
/// and an ink coverage inside the quad in the band a printed sheet
/// produces (its cells are half black by construction, so a real
/// sheet lands mid-band; a solid dark object saturates the band
/// and a faint ghost barely registers). The gate deliberately does
/// NOT look for the sync lattice: on a small, not-yet-deskewed copy
/// the timing pattern's single-cell stripes wash out (a 720 px-wide
/// camera frame leaves ~2.7 px per cell), so requiring dips here
/// discards frames the main pipeline reads perfectly well -- the
/// main pipeline searches for dips after deskew, on the normalized
/// strip, where they survive. A frame with no plausible sheet is
/// rejected here with stage "gate", before any of the expensive
/// contour, deskew, or sampling stages run; that early discard is
/// the camera path's normal mode of operation. A frame that passes
/// is decoded by the main pipeline, whose early abort bounds the
/// cost of one that turns out too damaged to correct.
fn camera_gate(work: &Img, options: &ReadOptions) -> Result<GateOutcome, ReadError> {
    let gate_err = |reason: &str| ReadError {
        stage: "gate".into(),
        reason: reason.into(),
    };
    let scale = (GATE_LONG_EDGE as f64 / work.w.max(work.h) as f64).min(1.0);
    let gw = ((work.w as f64 * scale).round_ties_even() as usize).max(1);
    let gh = ((work.h as f64 * scale).round_ties_even() as usize).max(1);
    let small = downscale_area(work, gw, gh);
    let ink = img::adaptive_threshold_inv(&small, 31, 10.0);
    let corners = ink_quad(&small, &ink).map_err(|(_, reason)| gate_err(reason))?;
    let [tl, tr, br, bl] = corners;
    let aspect = (img::distance(tl, bl) + img::distance(tr, br))
        / (img::distance(tl, tr) + img::distance(bl, br));
    let height_cells = aspect * (COLS as f64 + 2.0 * FRAME_INSET) - 2.0 * FRAME_INSET;
    let estimate = (height_cells / SIDE as f64).round_ties_even() as i64;
    let center = options
        .slots_hint
        .map(|hint| hint as i64)
        .unwrap_or(estimate);
    if !(8..=160).contains(&center) {
        return Err(gate_err("implausible_sheet_geometry"));
    }
    // Coverage: warp the thresholded ink into the sheet rectangle
    // and average it. No rotation search, no lattice -- just the
    // dark-coverage plausibility described above.
    let total_slots = center as usize;
    let rows = total_slots * SIDE;
    let width = ((COLS as f64 + 2.0 * FRAME_INSET) * GATE_PITCH).round_ties_even() as usize;
    let height = ((rows as f64 + 2.0 * FRAME_INSET) * GATE_PITCH).round_ties_even() as usize;
    let target = [
        [0.0, 0.0],
        [width as f64, 0.0],
        [width as f64, height as f64],
        [0.0, height as f64],
    ];
    let transform = img::perspective_transform(&corners, &target)
        .ok_or_else(|| gate_err("invalid_ink_blob_corners"))?;
    let strip = img::warp_perspective(&ink, transform, width, height);
    let coverage = strip.px.iter().map(|&v| v as f64 / 255.0).sum::<f64>()
        / strip.px.len().max(1) as f64;
    if !(0.15..=0.85).contains(&coverage) {
        return Err(gate_err("implausible_ink_coverage"));
    }
    Ok(GateOutcome {
        total_slots,
        k: k_order(options)[0],
    })
}

/// Frame-inset candidates for the frame-rectangle path, tried
/// after the stock FRAME_INSET (the sweep of the Python reference
/// fix, exp2/photo_read.py). The inset is fixed by the print
/// geometry -- dots per cell, quiet zone and border width -- which
/// a photograph does not declare; the optimum is sharp (a quarter
/// cell off can cost hundreds of erasures), so a candidate counts
/// only when its sync band numbers validate.
const INSET_CANDIDATES: [f64; 8] = [2.75, 3.0, 2.5, 2.25, 3.25, 2.0, 3.5, 1.5];

/// Contours of the sheet-sized dark regions of a detection copy,
/// under several independent binarizations, as (area, contour)
/// pairs. The printed frame is a solid black ring, so its contour
/// survives thresholds under which the ink-density blob merges the
/// sheet with textured or occupied backgrounds (on one Lily
/// photograph the blob covered 93.6% of the image and the deskew
/// warped the whole desk into sheet space).
fn frame_contours(gray: &Img) -> Vec<(f64, Vec<Point>)> {
    let blur = img::gaussian_blur(gray, 0.8, 0.8);
    let mut masks = Vec::with_capacity(6);
    for threshold in [90.0, 120.0, 150.0, 180.0] {
        masks.push(img::morph_close(&img::threshold_inv(&blur, threshold), 5));
    }
    let otsu = img::otsu_threshold(&blur);
    masks.push(img::morph_close(&img::threshold_inv(&blur, otsu), 5));
    let ink = img::adaptive_threshold_inv(gray, 31, 10.0);
    masks.push(img::morph_close(&ink, 3));
    let min_area = 0.12 * gray.px.len() as f64;
    let mut found = Vec::new();
    for mask in &masks {
        for contour in img::external_contours(mask) {
            let area = img::contour_area(&contour);
            if area >= min_area {
                found.push((area, contour));
            }
        }
    }
    found
}

fn approx_quad(contour: &[Point]) -> Option<[Point; 4]> {
    let perimeter = img::arc_length(contour);
    for factor in [0.005, 0.01, 0.02, 0.03] {
        let approx = img::approx_poly_dp(contour, factor * perimeter);
        if approx.len() == 4 {
            return Some(order_corners(&[
                approx[0], approx[1], approx[2], approx[3],
            ]));
        }
    }
    None
}

fn quad_width_height(quad: &[Point; 4]) -> (f64, f64) {
    let width = (img::distance(quad[1], quad[0]) + img::distance(quad[2], quad[3])) / 2.0;
    let height = (img::distance(quad[3], quad[0]) + img::distance(quad[2], quad[1])) / 2.0;
    (width, height)
}

/// Candidate corners of the printed frame rectangle for a sheet of
/// `rows` cell rows: the contours whose 4-point approximation has
/// the sheet's aspect ratio, largest first, deduplicated, at most
/// three.
fn frame_quads(contours: &[(f64, Vec<Point>)], rows: usize) -> Vec<[Point; 4]> {
    let aspect = COLS as f64 / rows as f64;
    let mut found: Vec<(f64, [Point; 4])> = Vec::new();
    for (area, contour) in contours {
        let perimeter = img::arc_length(contour);
        for factor in [0.005, 0.01, 0.02, 0.03] {
            let approx = img::approx_poly_dp(contour, factor * perimeter);
            if approx.len() == 4 {
                let quad = order_corners(&[approx[0], approx[1], approx[2], approx[3]]);
                let (width, height) = quad_width_height(&quad);
                if height > 0.0 && width / height > 0.78 * aspect && width / height < 1.28 * aspect
                {
                    found.push((*area, quad));
                }
                break;
            }
        }
    }
    let mut clusters = cluster_quads(found);
    clusters.truncate(3);
    clusters.into_iter().map(|(_, quad)| quad).collect()
}

/// Group quad measurements of the same physical rectangle (the
/// independent binarizations agree to within a few pixels) and
/// replace each group by its component-wise median quad, with the
/// group's largest area. A single mask's polygon approximation can
/// snap one corner several pixels off -- one Lily photograph's
/// top-left corner came out 4.6 px high in the largest-area quad,
/// which alone cost hundreds of erasures -- while the median over
/// the masks is stable.
fn cluster_quads(found: Vec<(f64, [Point; 4])>) -> Vec<(f64, [Point; 4])> {
    let mut sorted = found;
    sorted.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut clusters: Vec<Vec<(f64, [Point; 4])>> = Vec::new();
    for (area, quad) in sorted {
        let near = |kept: &[Point; 4]| {
            quad.iter()
                .zip(kept.iter())
                .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
                .fold(0.0, f64::max)
                <= 25.0
        };
        match clusters.iter_mut().find(|group| near(&group[0].1)) {
            Some(group) => group.push((area, quad)),
            None => clusters.push(vec![(area, quad)]),
        }
    }
    clusters
        .into_iter()
        .map(|group| {
            let area = group.iter().map(|(area, _)| *area).fold(0.0, f64::max);
            let mut quad = [[0.0; 2]; 4];
            for corner in 0..4 {
                for axis in 0..2 {
                    let mut values: Vec<f64> =
                        group.iter().map(|(_, quad)| quad[corner][axis]).collect();
                    values.sort_by(f64::total_cmp);
                    let mid = values.len() / 2;
                    quad[corner][axis] = if values.len() % 2 == 1 {
                        values[mid]
                    } else {
                        (values[mid - 1] + values[mid]) / 2.0
                    };
                }
            }
            (area, quad)
        })
        .collect()
}

/// Estimate the total slot count from a frame quad's aspect ratio
/// under the stock print geometry: the frame spans COLS + 2i cells
/// across and rows + 2i cells down, so the quad's height/width
/// ratio pins the row count once the width is known.
fn frame_slot_estimate(quad: &[Point; 4]) -> Option<usize> {
    let (width, height) = quad_width_height(quad);
    if width <= 0.0 || height <= 0.0 {
        return None;
    }
    let rows = (COLS as f64 + 2.0 * FRAME_INSET) * (height / width) - 2.0 * FRAME_INSET;
    let slots = (rows / SIDE as f64).round_ties_even() as i64;
    (8..=160).contains(&slots).then_some(slots as usize)
}

/// Warp a frame quad straight to the canonical frame image for a
/// sheet of `rows` cell rows printed with the given frame inset
/// (the Lily diagnosis' oracle geometry), then normalize.
fn warp_frame(gray: &Img, quad: &[Point; 4], rows: usize, inset: f64) -> Option<Img> {
    let pitch = PITCH as f64;
    let width = ((COLS as f64 + 2.0 * inset) * pitch).round_ties_even() as usize;
    let height = ((rows as f64 + 2.0 * inset) * pitch).round_ties_even() as usize;
    let (w, h) = (width as f64, height as f64);
    let target = [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]];
    let transform = img::perspective_transform(quad, &target)?;
    Some(normalize(&img::warp_perspective(
        gray,
        transform,
        width + 1,
        height + 1,
    )))
}

/// The frame-rectangle path: warp candidate frame quads straight
/// to the canonical frame and sample them under a sweep of
/// print-geometry insets, validating the sync band numbers of every
/// candidate. Returns the decoded report on success and None on
/// failure (failures are recorded through `record` like the stock
/// pipeline's). The stock deskew pipeline remains the fallback;
/// mirroring the Python reference fix, a decode on either path is
/// returned at once, so it always wins over the other path's
/// failure, and when neither decodes the recorded failure is the
/// furthest stage either path reached.
/// Sampling attempts the frame path may spend per photograph,
/// shared across rotations. A hopeless photograph (no readable
/// sheet, or geometry no inset fits) would otherwise sweep every
/// slot estimate, K and inset for minutes; the readable sheets
/// found so far decode within a dozen attempts. The stock pipeline
/// still runs unchanged when the budget runs out.
const FRAME_PATH_ATTEMPT_BUDGET: usize = 40;

fn frame_path(
    work: &Img,
    detect: &Img,
    quarter_turns: usize,
    options: &ReadOptions,
    record: &mut dyn FnMut(AlignmentError),
    attempts: &std::cell::Cell<usize>,
) -> Option<ReadReport> {
    let contours = frame_contours(detect);
    if contours.is_empty() {
        return None;
    }
    // Sweep centers: the caller's hint, or one estimate per quad
    // cluster. The largest cluster by area is often the photograph's
    // own border (the dark region touches all four edges of some
    // binarizations), whose implied slot count is meaningless, so
    // border-touching quads are swept last.
    let centers: Vec<i64> = match options.slots_hint {
        Some(hint) => vec![hint as i64],
        None => {
            let measured: Vec<(f64, [Point; 4])> = contours
                .iter()
                .filter_map(|(area, contour)| {
                    approx_quad(contour).map(|quad| (*area, quad))
                })
                .collect();
            let mut inner: Vec<i64> = Vec::new();
            let mut border: Vec<i64> = Vec::new();
            for (_, quad) in cluster_quads(measured) {
                let touches_border = quad.iter().all(|point| {
                    point[0] <= 4.0
                        || point[1] <= 4.0
                        || point[0] >= detect.w as f64 - 5.0
                        || point[1] >= detect.h as f64 - 5.0
                });
                if let Some(slots) = frame_slot_estimate(&quad) {
                    let slots = slots as i64;
                    let list = if touches_border { &mut border } else { &mut inner };
                    if !list.contains(&slots) {
                        list.push(slots);
                    }
                }
            }
            inner.extend(border);
            let estimates = inner;
            if estimates.is_empty() {
                return None;
            }
            estimates
        }
    };
    let mut candidates: Vec<i64> = Vec::new();
    for center in centers {
        for slot in [center, center - 1, center + 1] {
            if (8..=160).contains(&slot) && !candidates.contains(&slot) {
                candidates.push(slot);
            }
        }
    }
    let (fx, fy) = (
        work.w as f64 / detect.w as f64,
        work.h as f64 / detect.h as f64,
    );
    for total_slots in candidates.into_iter().map(|slot| slot as usize) {
        let rows = total_slots * SIDE;
        let quads = frame_quads(&contours, rows);
        if quads.is_empty() {
            continue;
        }
        for k in k_order(options) {
            let slots = sync_slots(k, total_slots);
            if slots.is_empty() {
                continue;
            }
            for quad in &quads {
                let quad = scale_corners(quad, fx, fy);
                for inset in [FRAME_INSET].into_iter().chain(INSET_CANDIDATES) {
                    if attempts.get() >= FRAME_PATH_ATTEMPT_BUDGET {
                        return None;
                    }
                    attempts.set(attempts.get() + 1);
                    let Some(frame_img) = warp_frame(work, &quad, rows, inset) else {
                        continue;
                    };
                    let frame = Frame::with_inset(frame_img, inset);
                    let hints = sync_lattice(
                        &frame.profile,
                        &targets_with_inset(&slots, 0, inset),
                        PITCH as f64,
                        None,
                    )
                    .ok();
                    let scores = match sample_grid(&frame, rows, &slots, hints.as_deref()) {
                        Ok(scores) => scores,
                        Err(error) => {
                            record(error);
                            continue;
                        }
                    };
                    if !assess_bands(&scores, &slots) {
                        record((Stage::Bands, "invalid_band_numbers"));
                        continue;
                    }
                    let (ranks, erasures, alternates) =
                        read_data_with_alternates(&data_scores(scores, &slots));
                    match decode_payload_with_alternates(
                        &ranks,
                        BLOCK_COLS,
                        &erasures,
                        &alternates,
                    ) {
                        Ok(payload) => {
                            return Some(ReadReport {
                                payload,
                                bands_found: slots.len(),
                                band_numbers_ok: true,
                                erasures: erasures.len(),
                                total_slots,
                                k,
                                quarter_turns,
                                frames_used: 1,
                                frames_skipped: 0,
                            });
                        }
                        Err(error) => record((Stage::Decode, error.reason)),
                    }
                }
            }
        }
    }
    None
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
    let mut sample_attempts = 0usize;
    // Camera gate (fast path): run before everything else on the
    // upright capped frame. A rejection returns immediately with
    // stage "gate" — no contour detection, deskew, or sampling is
    // paid for a frame with no plausible sheet. On a pass, the
    // gate's estimated geometry leads the main search below.
    let mut gate: Option<GateOutcome> = None;
    let mut gated_work: Option<Img> = None;
    if options.camera_gate {
        let work0 = capped_rotated(img, 0, ENTRY_CAP);
        gate = Some(camera_gate(&work0, options)?);
        gated_work = Some(work0);
    }
    let frame_attempts = std::cell::Cell::new(0);
    for &quarter_turns in rotations {
        // v0.3 entry stage: rotate and cap in one pass, then detect
        // the sheet quad on a downscaled copy. The deskew works at
        // the capped resolution with the mapped-back quad; detection
        // never runs at full resolution.
        let work = if quarter_turns == 0 {
            match gated_work.take() {
                Some(work0) => work0,
                None => capped_rotated(img, quarter_turns, ENTRY_CAP),
            }
        } else {
            capped_rotated(img, quarter_turns, ENTRY_CAP)
        };
        let detect = downscale_to(&work, DETECT_LONG_EDGE);
        // Frame-rectangle path (v0.3.4): warp the printed frame
        // ring directly and sweep the print-geometry inset, for the
        // prints whose geometry the stock deskew cannot see (its
        // ink blob merges textured backgrounds into the sheet, and
        // its frame inset is the M02S print's). A decode here ends
        // the search; failure falls through to the stock pipeline
        // unchanged. The gated camera fast path keeps its existing
        // behavior and attempt budget.
        if !options.camera_gate {
            if let Some(report) = frame_path(
                &work,
                &detect,
                quarter_turns,
                options,
                &mut record_failure,
                &frame_attempts,
            ) {
                return Ok(report);
            }
        }
        let ink = img::adaptive_threshold_inv(&detect, 31, 10.0);
        let corners_detect = match ink_quad(&detect, &ink) {
            Ok(corners) => corners,
            Err(error) => {
                record_failure(error);
                continue;
            }
        };
        let corners = scale_corners(
            &corners_detect,
            work.w as f64 / detect.w as f64,
            work.h as f64 / detect.h as f64,
        );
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
        if let Some(outcome) = &gate {
            let lead = outcome.total_slots as i64;
            candidates.retain(|&slot| slot != lead);
            candidates.insert(0, lead);
        }
        let mut k_order = k_order(options);
        if let Some(outcome) = &gate {
            k_order.retain(|&k| k != outcome.k);
            k_order.insert(0, outcome.k);
        }
        'candidates: for total_slots in candidates.into_iter().map(|slot| slot as usize) {
            let rows = total_slots * SIDE;
            let (photo, width, height) =
                match deskew(&work, &corners, &ink, &corners_detect, rows) {
                    Ok(photo) => photo,
                    Err(error) => {
                        record_failure(error);
                        continue;
                    }
                };
            let profile = ink_profile(&photo, PAD + width / 2..PAD + width * 7 / 8);
            let base_frame = Frame::new(frame_grid(&photo, width, height));
            // Anchor candidates: the nominal column anchor (delta
            // 0) is tried first; when sampling under it fails, the
            // +/-1-cell anchors get their turn before the candidate
            // is abandoned. A flipped anchor mimics heavy damage --
            // band numbers can validate while erasures explode --
            // so the erasures_remain abort inside is only final
            // once every anchor has produced it.
            let mut anchor_aborted = false;
            let mut reanchored: Option<Frame> = None;
            'anchor: for anchor_delta in [0, 1, -1] {
            let frame: &Frame = if anchor_delta == 0 {
                &base_frame
            } else {
                reanchored.insert(base_frame.reanchored(anchor_delta))
            };
            let mut sampled = false;
            'k: for k in k_order.iter().copied() {
                if options.camera_gate {
                    sample_attempts += 1;
                    if sample_attempts > FAST_ATTEMPT_BUDGET {
                        break 'candidates;
                    }
                }
                let slots = sync_slots(k, total_slots);
                let hints = sync_lattice(&profile, &targets(&slots, PAD), PITCH as f64, None)
                    .ok()
                    .map(|dips| {
                        dips.into_iter()
                            .map(|dip| dip - PAD as f64)
                            .collect::<Vec<_>>()
                    });
                let scores = match sample_grid(frame, rows, &slots, hints.as_deref()) {
                    Ok(scores) => scores,
                    Err(error) => {
                        // The anchor shapes the strip the band
                        // paths are tracked on, so a band-path
                        // failure still counts as sampled for the
                        // anchor retry; a missing lattice does not.
                        if error.1 == "invalid_band_paths" {
                            sampled = true;
                        }
                        record_failure(error);
                        continue;
                    }
                };
                sampled = true;
                if !assess_bands(&scores, &slots) {
                    record_failure((Stage::Bands, "invalid_band_numbers"));
                    continue;
                }
                let (ranks, erasures, alternates) =
                    read_data_with_alternates(&data_scores(scores, &slots));
                // Early abort: with valid band numbers the geometry is
                // right, so an erasure pattern beyond the product
                // code's peeling capacity cannot be rescued by any
                // other candidate — the frame is simply too damaged,
                // and grinding through the remaining rotations, slot
                // counts, and K values only burns time.
                if !slots.is_empty()
                    && erasures.len() >= 2
                    && !erasures_rescuable(&erasures, ranks.len() / BLOCK_COLS, &alternates)
                {
                    anchor_aborted = true;
                    break 'k;
                }
                match decode_payload_with_alternates(&ranks, BLOCK_COLS, &erasures, &alternates) {
                    Ok(payload) => {
                        return Ok(ReadReport {
                            payload,
                            bands_found: slots.len(),
                            band_numbers_ok: true,
                            erasures: erasures.len(),
                            total_slots,
                            k,
                            quarter_turns,
                            frames_used: 1,
                            frames_skipped: 0,
                        });
                    }
                    Err(error) => {
                        if error.reason == "erasures_remain" && !slots.is_empty() {
                            anchor_aborted = true;
                            break 'k;
                        }
                        record_failure((Stage::Decode, error.reason));
                    }
                }
            }
            if !sampled && !anchor_aborted {
                break 'anchor;
            }
            }
            if anchor_aborted {
                return Err(ReadError {
                    stage: Stage::Decode.name().into(),
                    reason: "erasures_remain".into(),
                });
            }
        }
    }
    let (stage, reason) = failure.unwrap_or((Stage::Deskew, "invalid_structure"));
    Err(ReadError {
        reason: reason.into(),
        stage: stage.name().into(),
    })
}





// ---------------------------------------------------------------------
// Batch reading: multi-frame accumulation on the sampled score grid.
//
// A single camera frame often carries too much sensor noise for the
// soft-decision margins to survive: blocks fall below MIN_MARGIN and
// the erasure count overflows the product code. The noise is
// independent between frames while the sheet is not, so averaging
// several frames before the decode restores the margins.
//
// The accumulation unit is the sampled cell-score grid — the output
// of `sample_grid`, one f32 per logical cell. Two more-upstream
// accumulation points were implemented and measured first, and both
// failed on frames that decode individually:
//   * Averaging the deskewed photos: each frame's quad and
//     residual-rotation estimates jitter by a pixel / an angle step,
//     so a pixel-space average smears the cell edges it was meant
//     to clean (two good frames averaged this way fail to decode,
//     while a frame averaged with itself reproduces its decode).
//   * Averaging the `Frame` bundles (grid image, column centers,
//     strip): inconsistent — one pair improved, another pair that
//     decodes singly failed its band numbers. The bundle carries
//     coordinate maps whose phase normalization is periodic (a
//     whole-cell ambiguity), so their element-wise average is not
//     a well-posed estimate.
// The score grid has neither problem: every per-frame estimate
// (quad, deskew, frame grid, band paths, phase centers) is applied
// to that frame's own pixels first, and what remains is one value
// per logical cell, in register across frames by construction. The
// band numbers benefit too — they are assessed on the averaged
// grid, so the number-field cells get the same noise reduction as
// the data cells. Geometry and sampling therefore run per frame;
// band assessment and the payload decode run once, on the average.
//
// The first frame that yields a score grid locks the trial key —
// orientation, total slot count, and K — and later frames reuse it
// verbatim: their own quads are still located individually, only
// the search is skipped. (The averaged grid is sampled for the
// locked K's slot layout, so the decode cannot revisit other K
// values; the key search probes K in the usual order on the first
// frame, where the lattice match identifies it.) A frame whose
// geometry or sampling fails under the locked key is skipped and
// counted, never averaged in. With exactly one grid the average is
// that grid itself (x / 1 is exact), so a one-frame batch decodes
// the same scores a single-frame read would.
// ---------------------------------------------------------------------

// Weighted accumulation (v0.3.3): the plain average treats a
// blurred frame's cells as the equals of a sharp frame's, so a
// region blurred in some frames drags the combined margins down
// with it. The default mode therefore weights each frame's cells
// by the square of that frame's margin in the block (its local
// separation), and lets a frame whose block margin clears
// MIN_MARGIN and dominates the mean of the frames accumulated
// before it by 3x or more own that block outright -- its cells
// are substituted verbatim into the combined grid. The
// `batch_plain_average` option keeps the plain average for A/B
// comparison. With exactly one frame, every mode reduces to that
// frame's grid, so a one-frame batch matches a single read.

/// The trial key locked by the first score-producing frame of a
/// batch.
#[derive(Clone, Copy)]
struct BatchLock {
    quarter_turns: usize,
    total_slots: usize,
    k: usize,
    anchor: i32,
}

fn note_failure(slot: &mut Option<AlignmentError>, error: AlignmentError) {
    if slot.is_none_or(|previous| error.0 > previous.0) {
        *slot = Some(error);
    }
}

fn alignment_error(error: AlignmentError) -> ReadError {
    ReadError {
        stage: error.0.name().into(),
        reason: error.1.into(),
    }
}

/// Slot candidates for one orientation, in the single-frame search's
/// order: hint window (or aspect estimate +/- 4), nearest first, with
/// the camera gate's estimate leading when present.
fn slot_candidates(estimate: i64, options: &ReadOptions, gate: Option<&GateOutcome>) -> Vec<usize> {
    let (center, radius) = match options.slots_hint {
        Some(hint) => (hint as i64, 1),
        None => (estimate, 4),
    };
    let low = center.saturating_sub(radius).max(8);
    let high = center.saturating_add(radius).min(160);
    let mut candidates: Vec<_> = (low..=high).collect();
    candidates.sort_by_key(|&slot| slot.abs_diff(center));
    if let Some(outcome) = gate {
        let lead = outcome.total_slots as i64;
        candidates.retain(|&slot| slot != lead);
        candidates.insert(0, lead);
    }
    candidates.into_iter().map(|slot| slot as usize).collect()
}

fn k_order_with_lead(options: &ReadOptions, lead: Option<usize>) -> Vec<usize> {
    let mut order = k_order(options);
    if let Some(k) = lead {
        order.retain(|&x| x != k);
        order.insert(0, k);
    }
    order
}

/// Sample one frame's cell-score grid for a (slot count, K) pair,
/// with the single-frame path's hint computation: the deskewed
/// photo's profile lattice, when it matches, guides the strip
/// lattice inside `sample_grid`.
fn sample_scores(
    frame: &Frame,
    profile: &[f64],
    rows: usize,
    total_slots: usize,
    k: usize,
) -> Result<Img, AlignmentError> {
    let slots = sync_slots(k, total_slots);
    let hints = sync_lattice(profile, &targets(&slots, PAD), PITCH as f64, None)
        .ok()
        .map(|dips| {
            dips.into_iter()
                .map(|dip| dip - PAD as f64)
                .collect::<Vec<_>>()
        });
    sample_grid(frame, rows, &slots, hints.as_deref())
}

/// Incremental multi-frame reader: feed frames with
/// [`BatchReader::add_frame`], then call [`BatchReader::decode`].
/// The decode runs once, over the averaged score grids (see the
/// batch-reading notes above).
pub struct BatchReader {
    options: ReadOptions,
    lock: Option<BatchLock>,
    sum: Option<Img>,
    weighted_sum: Option<Img>,
    weight_sum: Option<Img>,
    margin_sum: Vec<f32>,
    best: Option<Img>,
    best_margin: Vec<f32>,
    used: usize,
    seen: usize,
    first_error: Option<ReadError>,
}

impl BatchReader {
    pub fn new(options: &ReadOptions) -> Self {
        Self {
            options: *options,
            lock: None,
            sum: None,
            weighted_sum: None,
            weight_sum: None,
            margin_sum: Vec::new(),
            best: None,
            best_margin: Vec::new(),
            used: 0,
            seen: 0,
            first_error: None,
        }
    }

    /// Frames that produced a score grid and were averaged in.
    pub fn frames_used(&self) -> usize {
        self.used
    }

    /// Frames seen but skipped (their geometry or sampling failed).
    pub fn frames_skipped(&self) -> usize {
        self.seen - self.used
    }

    /// Feed one frame. `Ok(())` means the frame produced a score
    /// grid and was averaged in; `Err` means the frame was skipped —
    /// the error describes where it failed — and the batch
    /// continues. The first frame's error is retained for
    /// [`BatchReader::decode`] in case no frame ever produces a
    /// grid.
    pub fn add_frame(&mut self, img: &GrayView<'_>) -> Result<(), ReadError> {
        let first = self.seen == 0;
        self.seen += 1;
        if img.width == 0
            || img.height == 0
            || img.width.checked_mul(img.height) != Some(img.data.len())
        {
            let error = ReadError {
                stage: "input".into(),
                reason: "image_unreadable".into(),
            };
            if first {
                self.first_error = Some(error.clone());
            }
            return Err(error);
        }
        let scores = match self.scores_for(img) {
            Ok(scores) => scores,
            Err(error) => {
                if first {
                    self.first_error = Some(error.clone());
                }
                return Err(error);
            }
        };
        if let Some(sum) = &self.sum {
            if (sum.w, sum.h) != (scores.w, scores.h) {
                // Cannot happen under a locked key (grid size is a
                // pure function of the slot count); guard anyway
                // rather than corrupt the accumulation. The frame
                // counts as skipped.
                return Err(ReadError {
                    stage: "sample".into(),
                    reason: "strip_size_mismatch".into(),
                });
            }
        }
        self.accumulate(scores);
        self.used += 1;
        Ok(())
    }


    /// Fold one frame's score grid into the batch accumulators:
    /// the plain sum (kept for the plain-average mode, and as the
    /// fallback wherever a cell's total weight is zero) and, for
    /// the weighted mode, the margin-squared weighted sums plus
    /// the per-block best-frame store.
    fn accumulate(&mut self, scores: Img) {
        match &mut self.sum {
            None => self.sum = Some(Img {
                w: scores.w,
                h: scores.h,
                px: scores.px.clone(),
            }),
            Some(sum) => {
                for (acc, value) in sum.px.iter_mut().zip(&scores.px) {
                    *acc += value;
                }
            }
        }
        if self.options.batch_plain_average {
            return;
        }
        let blocks_x = scores.w / SIDE;
        let blocks_y = scores.h / SIDE;
        let nblocks = blocks_x * blocks_y;
        if self.margin_sum.len() != nblocks {
            self.margin_sum = vec![0.0; nblocks];
            self.best_margin = vec![0.0; nblocks];
        }
        // This frame's per-block margins (the same 32nd/33rd order
        // statistic gap read_data uses, on the raw score scale).
        let mut margins = vec![0.0f32; nblocks];
        for block in 0..nblocks {
            let (bx, by) = (block % blocks_x, block / blocks_x);
            let mut values: Vec<f32> = (0..SIDE * SIDE)
                .map(|i| scores.at(bx * SIDE + i % SIDE, by * SIDE + i / SIDE))
                .collect();
            values.sort_by(|a, b| a.partial_cmp(b).unwrap());
            margins[block] = (values[BLACK_COUNT] - values[BLACK_COUNT - 1]) / 255.0;
        }
        // Best-frame preference: a block whose margin in this frame
        // clears MIN_MARGIN, beats the running best, and dominates
        // the mean of the frames accumulated before it by 3x or
        // more is owned by this frame -- its cells are kept
        // verbatim instead of being averaged with blurrier frames.
        if self.used >= 1 {
            let others = self.used as f32;
            for block in 0..nblocks {
                let margin = margins[block];
                let mean_others = self.margin_sum[block] / others;
                if margin >= MIN_MARGIN
                    && margin > self.best_margin[block]
                    && margin >= 3.0 * mean_others
                {
                    let (bx, by) = (block % blocks_x, block / blocks_x);
                    let best = self.best.get_or_insert_with(|| Img {
                        w: scores.w,
                        h: scores.h,
                        px: vec![0.0; scores.px.len()],
                    });
                    for dy in 0..SIDE {
                        for dx in 0..SIDE {
                            let (x, y) = (bx * SIDE + dx, by * SIDE + dy);
                            best.px[y * scores.w + x] = scores.at(x, y);
                        }
                    }
                    self.best_margin[block] = margin;
                }
            }
        }
        for (acc, margin) in self.margin_sum.iter_mut().zip(&margins) {
            *acc += margin;
        }
        let weighted = self.weighted_sum.get_or_insert_with(|| Img {
            w: scores.w,
            h: scores.h,
            px: vec![0.0; scores.px.len()],
        });
        let weights = self.weight_sum.get_or_insert_with(|| Img {
            w: scores.w,
            h: scores.h,
            px: vec![0.0; scores.px.len()],
        });
        for block in 0..nblocks {
            let weight = margins[block] * margins[block];
            if weight == 0.0 {
                continue;
            }
            let (bx, by) = (block % blocks_x, block / blocks_x);
            for dy in 0..SIDE {
                for dx in 0..SIDE {
                    let (x, y) = (bx * SIDE + dx, by * SIDE + dy);
                    let idx = y * scores.w + x;
                    weighted.px[idx] += weight * scores.px[idx];
                    weights.px[idx] += weight;
                }
            }
        }
    }

    /// The combined score grid the decode runs on: the plain
    /// average in plain mode (and whenever a single frame was
    /// accumulated, where every mode coincides with that frame's
    /// own grid), otherwise the margin-weighted average with
    /// best-frame blocks substituted verbatim.
    pub fn combined_grid(&self) -> Option<Img> {
        let sum = self.sum.as_ref()?;
        if self.options.batch_plain_average || self.used <= 1 {
            let divisor = self.used.max(1) as f32;
            return Some(Img {
                w: sum.w,
                h: sum.h,
                px: sum.px.iter().map(|value| value / divisor).collect(),
            });
        }
        let weighted = self.weighted_sum.as_ref()?;
        let weights = self.weight_sum.as_ref()?;
        let mut px: Vec<f32> = weighted
            .px
            .iter()
            .zip(&weights.px)
            .zip(&sum.px)
            .map(|((&acc, &w), &plain)| {
                if w > 0.0 {
                    acc / w
                } else {
                    plain / self.used as f32
                }
            })
            .collect();
        if let Some(best) = &self.best {
            let blocks_x = sum.w / SIDE;
            for (block, &margin) in self.best_margin.iter().enumerate() {
                if margin <= 0.0 {
                    continue;
                }
                let (bx, by) = (block % blocks_x, block / blocks_x);
                for dy in 0..SIDE {
                    for dx in 0..SIDE {
                        let (x, y) = (bx * SIDE + dx, by * SIDE + dy);
                        px[y * sum.w + x] = best.at(x, y);
                    }
                }
            }
        }
        Some(Img {
            w: sum.w,
            h: sum.h,
            px,
        })
    }

    fn scores_for(&mut self, img: &GrayView<'_>) -> Result<Img, ReadError> {
        if let Some(lock) = self.lock {
            return self.locked_scores(img, &lock);
        }
        self.key_search(img)
    }

    /// The per-frame geometry pipeline: entry cap, quad detection
    /// on the downscaled copy, deskew at `rows`, frame grid — plus
    /// the deskewed photo's ink profile, which the sampling hints
    /// are computed from.
    fn geometry(
        work: &Img,
        ink: &Img,
        corners_detect: &[Point; 4],
        rows: usize,
        anchor: i32,
    ) -> Result<(Frame, Vec<f64>), AlignmentError> {
        let corners = scale_corners(
            corners_detect,
            work.w as f64 / ink.w as f64,
            work.h as f64 / ink.h as f64,
        );
        let (photo, width, height) = deskew(work, &corners, ink, corners_detect, rows)?;
        let profile = ink_profile(&photo, PAD + width / 2..PAD + width * 7 / 8);
        let frame = Frame::with_anchor(frame_grid(&photo, width, height), anchor);
        Ok((frame, profile))
    }

    /// Admit a frame through the camera gate when enabled, returning
    /// the upright capped image for reuse as the turns=0 work image.
    fn gate_admit(&self, img: &GrayView<'_>) -> Result<Option<Img>, ReadError> {
        if self.options.camera_gate {
            let work0 = capped_rotated(img, 0, ENTRY_CAP);
            camera_gate(&work0, &self.options)?;
            return Ok(Some(work0));
        }
        Ok(None)
    }

    /// Scores for a frame under the locked key: gate admission (when
    /// enabled), its own quad, the pipeline at the locked row count,
    /// and sampling for the locked K.
    fn locked_scores(&self, img: &GrayView<'_>, lock: &BatchLock) -> Result<Img, ReadError> {
        let gated_work = self.gate_admit(img)?;
        let work = if lock.quarter_turns == 0 {
            match gated_work {
                Some(work0) => work0,
                None => capped_rotated(img, 0, ENTRY_CAP),
            }
        } else {
            capped_rotated(img, lock.quarter_turns, ENTRY_CAP)
        };
        let detect = downscale_to(&work, DETECT_LONG_EDGE);
        let ink = img::adaptive_threshold_inv(&detect, 31, 10.0);
        let corners_detect = ink_quad(&detect, &ink).map_err(alignment_error)?;
        let rows = lock.total_slots * SIDE;
        let (frame, profile) = Self::geometry(&work, &ink, &corners_detect, rows, lock.anchor)
            .map_err(alignment_error)?;
        sample_scores(&frame, &profile, rows, lock.total_slots, lock.k)
            .map_err(alignment_error)
    }

    /// The key search, run on the first frame that reaches it: the
    /// single-frame candidate order (rotations, then slot counts,
    /// then K), but stopping at the score grid. The first candidate
    /// whose sampling succeeds locks the key; this frame's grid is
    /// the first accumulation.
    fn key_search(&mut self, img: &GrayView<'_>) -> Result<Img, ReadError> {
        let options = self.options;
        let mut failure: Option<AlignmentError> = None;
        let rotations: &[usize] = if options.skip_rotation { &[0] } else { &[0, 1, 2, 3] };
        let mut gate: Option<GateOutcome> = None;
        let mut gated_work: Option<Img> = None;
        if options.camera_gate {
            let work0 = capped_rotated(img, 0, ENTRY_CAP);
            gate = Some(camera_gate(&work0, &options)?);
            gated_work = Some(work0);
        }
        for &quarter_turns in rotations {
            let work = if quarter_turns == 0 {
                match gated_work.take() {
                    Some(work0) => work0,
                    None => capped_rotated(img, quarter_turns, ENTRY_CAP),
                }
            } else {
                capped_rotated(img, quarter_turns, ENTRY_CAP)
            };
            let detect = downscale_to(&work, DETECT_LONG_EDGE);
            let ink = img::adaptive_threshold_inv(&detect, 31, 10.0);
            let corners_detect = match ink_quad(&detect, &ink) {
                Ok(corners) => corners,
                Err(error) => {
                    note_failure(&mut failure, error);
                    continue;
                }
            };
            let corners = scale_corners(
                &corners_detect,
                work.w as f64 / detect.w as f64,
                work.h as f64 / detect.h as f64,
            );
            let [tl, tr, br, bl] = corners;
            let aspect = (img::distance(tl, bl) + img::distance(tr, br))
                / (img::distance(tl, tr) + img::distance(bl, br));
            let height_cells = aspect * (COLS as f64 + 2.0 * FRAME_INSET) - 2.0 * FRAME_INSET;
            let estimate = (height_cells / SIDE as f64).round_ties_even() as i64;
            let candidates = slot_candidates(estimate, &options, gate.as_ref());
            let ks = k_order_with_lead(&options, gate.as_ref().map(|outcome| outcome.k));
            for total_slots in candidates {
                let rows = total_slots * SIDE;
                let (frame, profile) = match Self::geometry(&work, &ink, &corners_detect, rows, 0) {
                    Ok(products) => products,
                    Err(error) => {
                        note_failure(&mut failure, error);
                        continue;
                    }
                };
                for &k in &ks {
                    let scores = match sample_scores(&frame, &profile, rows, total_slots, k) {
                        Ok(scores) => scores,
                        Err(error) => {
                            note_failure(&mut failure, error);
                            continue;
                        }
                    };
                    // The first sampled grid also fixes the batch's
                    // column anchor: if its band numbers do not
                    // validate, the anchor may be flipped, so the
                    // +/-1 anchors are sampled before locking. When
                    // no anchor validates, the nominal one is kept --
                    // accumulation may still repair the bands.
                    let slots = sync_slots(k, total_slots);
                    if assess_bands(&scores, &slots) {
                        self.lock = Some(BatchLock {
                            quarter_turns,
                            total_slots,
                            k,
                            anchor: 0,
                        });
                        return Ok(scores);
                    }
                    for delta in [1, -1] {
                        let shifted = frame.reanchored(delta);
                        if let Ok(alt) = sample_scores(&shifted, &profile, rows, total_slots, k)
                        {
                            if assess_bands(&alt, &slots) {
                                self.lock = Some(BatchLock {
                                    quarter_turns,
                                    total_slots,
                                    k,
                                    anchor: delta,
                                });
                                return Ok(alt);
                            }
                        }
                    }
                    self.lock = Some(BatchLock {
                        quarter_turns,
                        total_slots,
                        k,
                        anchor: 0,
                    });
                    return Ok(scores);
                }
            }
        }
        Err(alignment_error(
            failure.unwrap_or((Stage::Deskew, "invalid_structure")),
        ))
    }

    /// Decode the averaged score grids: band assessment and the
    /// payload decode run once, on the average, with the
    /// single-frame path's early abort. With no score-producing
    /// frame this returns the first frame's error.
    pub fn decode(&self) -> Result<ReadReport, ReadError> {
        let (lock, _) = match (self.lock, &self.sum) {
            (Some(lock), Some(sum)) => (lock, sum),
            _ => {
                return Err(self.first_error.clone().unwrap_or_else(|| ReadError {
                    stage: "input".into(),
                    reason: "no_frames".into(),
                }));
            }
        };
        let avg = self.combined_grid().expect("sum present");
        let total_slots = lock.total_slots;
        let slots = sync_slots(lock.k, total_slots);
        if !assess_bands(&avg, &slots) {
            return Err(ReadError {
                stage: Stage::Bands.name().into(),
                reason: "invalid_band_numbers".into(),
            });
        }
        let (ranks, erasures, alternates) = read_data_with_alternates(&data_scores(avg, &slots));
        // Same early abort as the single-frame path: with valid
        // band numbers the geometry is right, so an erasure pattern
        // the decoder's stages cannot solve cannot be rescued.
        if !slots.is_empty()
            && erasures.len() >= 2
            && !erasures_rescuable(&erasures, ranks.len() / BLOCK_COLS, &alternates)
        {
            return Err(ReadError {
                stage: Stage::Decode.name().into(),
                reason: "erasures_remain".into(),
            });
        }
        match decode_payload_with_alternates(&ranks, BLOCK_COLS, &erasures, &alternates) {
            Ok(payload) => Ok(ReadReport {
                payload,
                bands_found: slots.len(),
                band_numbers_ok: true,
                erasures: erasures.len(),
                total_slots,
                k: lock.k,
                quarter_turns: lock.quarter_turns,
                frames_used: self.used,
                frames_skipped: self.frames_skipped(),
            }),
            Err(error) => Err(ReadError {
                stage: Stage::Decode.name().into(),
                reason: error.reason.into(),
            }),
        }
    }
}

/// Decode one sheet from several frames of it: each frame's
/// cell-score grid is computed with [`BatchReader`]'s geometry and
/// sampling, and the grids are averaged before the single decode.
/// Convenience wrapper over [`BatchReader`] for callers that
/// already hold all the frames.
pub fn read_photo_batch(
    frames: &[GrayView<'_>],
    options: &ReadOptions,
) -> Result<ReadReport, ReadError> {
    let mut reader = BatchReader::new(options);
    for frame in frames {
        let _ = reader.add_frame(frame);
    }
    reader.decode()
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
        let (ranks, erasures, _) = read_data_with_alternates(&scores);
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

    /// The exp4 ideal sheet frame (the deskewed frame-grid
    /// stage's output) for `payload`: the full 352x184 cell grid
    /// with K=8 sync bands, rendered at PITCH with the frame
    /// inset and the 4 px border lines.
    fn wavex_ideal_frame(payload: &[u8]) -> Img {
        use crate::codec::encode_payload;
        let logical = encode_payload(payload, BLOCK_COLS).unwrap();
        let block_rows = logical.len() / BLOCK_COLS;
        assert_eq!(block_rows, 38);
        let order = interleave::permutation(block_rows, BLOCK_COLS);
        let physical = interleave::permute(&logical, &order);
        let data_cells = crate::cells::ranks_to_cells(&physical, BLOCK_COLS).unwrap();
        let mut grid: Vec<Vec<bool>> = Vec::new();
        grid.extend(syncband::start_band().iter().map(|row| row.to_vec()));
        let mut sync_index = 0;
        for r in 0..block_rows {
            grid.extend_from_slice(&data_cells[r * SIDE..(r + 1) * SIDE]);
            if (r + 1) % 8 == 0 && r + 1 < block_rows {
                grid.extend(syncband::sync_band(sync_index).iter().map(|row| row.to_vec()));
                sync_index += 1;
            }
        }
        grid.extend(syncband::end_band().iter().map(|row| row.to_vec()));
        assert_eq!(grid.len(), 352);

        let (fw, fh) = (938usize, 1778usize);
        let off = (FRAME_INSET * PITCH as f64).round() as usize;
        let mut ideal = Img {
            w: fw,
            h: fh,
            px: vec![255.0; fw * fh],
        };
        for y in 0..fh {
            for x in 0..fw {
                if x < 4 || y < 4 || x >= fw - 4 || y >= fh - 4 {
                    ideal.px[y * fw + x] = 0.0;
                }
            }
        }
        for (cy, row) in grid.iter().enumerate() {
            for (cx, &black) in row.iter().enumerate() {
                if black {
                    for dy in 0..PITCH {
                        for dx in 0..PITCH {
                            ideal.px[(off + cy * PITCH + dy) * fw + off + cx * PITCH + dx] = 0.0;
                        }
                    }
                }
            }
        }
        ideal
    }

    /// exp4's wave_x warp (amplitude 2 px) plus a constant x
    /// shift, applied to the ideal frame.
    fn wavex_warp(ideal: &Img, shift: f64) -> Img {
        let (fw, fh) = (ideal.w, ideal.h);
        Img::from_fn(fw, fh, |x, y| {
            let dx = 2.0
                * (std::f64::consts::TAU * x as f64 / fw as f64).sin()
                * (std::f64::consts::PI * y as f64 / fh as f64).sin();
            img::sample(ideal, (x as f64 + dx + shift) as f32, y as f32)
        })
    }

    /// Read one warped frame through the post-deskew pipeline,
    /// trying the given anchor deltas in order (band validation,
    /// then the payload CRC, are the judges).
    fn wavex_read(frame_img: Img, deltas: &[i32]) -> Option<Vec<u8>> {
        let slots = sync_slots(8, 44);
        let base = Frame::new(frame_img);
        for &delta in deltas {
            let frame = base.reanchored(delta);
            let Ok(scores) = sample_grid(&frame, 352, &slots, None) else {
                continue;
            };
            if !assess_bands(&scores, &slots) {
                continue;
            }
            let (ranks, erasures, alternates) =
                read_data_with_alternates(&data_scores(scores, &slots));
            if let Ok(out) =
                decode_payload_with_alternates(&ranks, BLOCK_COLS, &erasures, &alternates)
            {
                return Some(out);
            }
        }
        None
    }

    fn clone_img(img: &Img) -> Img {
        Img {
            w: img.w,
            h: img.h,
            px: img.px.clone(),
        }
    }

    const ANCHOR_FIXTURE_SEED: u64 = 2u64.wrapping_mul(0x9E37_79B9_7F4A_7C15);

    fn wavex_payload(seed: u64) -> Vec<u8> {
        let mut state = seed;
        (0..5999)
            .map(|_| (crate::interleave::splitmix64(&mut state) >> 32) as u8)
            .collect()
    }

    #[test]
    fn anchor_candidates_rescue_wavex_shifts() {
        // exp4's synthetic benchmark: an ideal sheet frame warped
        // by wave_x at amplitude 2 px and shifted by -1/0/+1 px.
        // The nominal column anchor -- a whole-cell rounding of
        // the left edge's phase -- sits on a rounding cliff for
        // this fixture family: at some shifts it flips by one
        // cell and the read collapses (~740 erasures), while a
        // 1 px input shift lands it correctly. The anchor
        // candidate set {0, +1, -1} must decode every shift, and
        // the nominal anchor alone must fail for at least one
        // shift (otherwise the fixture proves nothing). The seed
        // was selected by a one-off scan so the fixture sits in
        // the same clean global-flip regime as exp4's measurement
        // (the phase landing is payload-dependent; most seeds
        // scanned behaved exactly like exp4's payload).
        let payload = wavex_payload(ANCHOR_FIXTURE_SEED);
        let ideal = wavex_ideal_frame(&payload);
        let mut nominal_failures = 0;
        for shift in [-1.0f64, 0.0, 1.0] {
            let warped = wavex_warp(&ideal, shift);
            if wavex_read(clone_img(&warped), &[0]).is_none() {
                nominal_failures += 1;
            }
            assert_eq!(
                wavex_read(warped, &[0, 1, -1]).as_deref(),
                Some(payload.as_slice()),
                "shift {shift} must decode with anchor candidates"
            );
        }
        assert!(
            nominal_failures >= 1,
            "fixture must exercise the anchor cliff (nominal failures: {nominal_failures})"
        );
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
