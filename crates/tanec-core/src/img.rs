use std::{collections::VecDeque, f64::consts::TAU, ops::Range};

#[derive(Debug)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub px: Vec<f32>,
}

impl Img {
    pub fn from_fn(w: usize, h: usize, mut pixel: impl FnMut(usize, usize) -> f32) -> Self {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                px.push(pixel(x, y));
            }
        }
        Self { w, h, px }
    }

    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.px[y * self.w + x]
    }

    pub fn row(&self, y: usize) -> &[f32] {
        &self.px[y * self.w..(y + 1) * self.w]
    }

    pub fn row_mut(&mut self, y: usize) -> &mut [f32] {
        &mut self.px[y * self.w..(y + 1) * self.w]
    }

    pub fn transpose(&self) -> Self {
        let mut px = vec![0.0; self.px.len()];
        for y0 in (0..self.h).step_by(32) {
            for x0 in (0..self.w).step_by(32) {
                for y in y0..(y0 + 32).min(self.h) {
                    for x in x0..(x0 + 32).min(self.w) {
                        px[x * self.h + y] = self.at(x, y);
                    }
                }
            }
        }
        Self {
            w: self.h,
            h: self.w,
            px,
        }
    }
}

#[inline]
fn bilinear(img: &Img, x: f32, y: f32, replicate: bool) -> f32 {
    let x0 = x.floor();
    let y0 = y.floor();
    let fx = x - x0;
    let fy = y - y0;
    let (x0, y0) = (x0 as isize, y0 as isize);
    let (x1, y1) = (x0 + 1, y0 + 1);
    let at = |x: isize, y: isize| {
        if replicate {
            img.at(
                x.clamp(0, img.w as isize - 1) as usize,
                y.clamp(0, img.h as isize - 1) as usize,
            )
        } else if x >= 0 && y >= 0 && x < img.w as isize && y < img.h as isize {
            img.at(x as usize, y as usize)
        } else {
            0.0
        }
    };
    let (a, b, c, d) = if x0 >= 0 && y0 >= 0 && x1 < img.w as isize && y1 < img.h as isize {
        (
            img.at(x0 as usize, y0 as usize),
            img.at(x1 as usize, y0 as usize),
            img.at(x0 as usize, y1 as usize),
            img.at(x1 as usize, y1 as usize),
        )
    } else {
        (at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1))
    };
    a * ((1.0 - fx) * (1.0 - fy)) + b * (fx * (1.0 - fy)) + c * ((1.0 - fx) * fy) + d * (fx * fy)
}

/// OpenCV INTER_LINEAR remaps use a 32-step interpolation table.
#[inline]
pub fn sample(img: &Img, x: f32, y: f32) -> f32 {
    let quantize = |v: f32| (v * 32.0).round_ties_even() / 32.0;
    bilinear(img, quantize(x), quantize(y), true)
}

pub fn warp_perspective(img: &Img, m: [f64; 9], w: usize, h: usize) -> Img {
    let [a, b, c, d, e, f, g, j, k] = m;
    let adj = [
        e * k - f * j,
        c * j - b * k,
        b * f - c * e,
        f * g - d * k,
        a * k - c * g,
        c * d - a * f,
        d * j - e * g,
        b * g - a * j,
        a * e - b * d,
    ];
    let det = a * adj[0] + b * adj[3] + c * adj[6];
    if det == 0.0 {
        return Img::from_fn(w, h, |_, _| img.at(0, 0));
    }
    let [a, b, c, d, e, f, g, j, k] = adj.map(|val| val / det);
    Img::from_fn(w, h, |x, y| {
        let (x, y) = (x as f64, y as f64);
        let denom = g * x + (j * y + k);
        let scale = if denom == 0.0 { 0.0 } else { 32.0 / denom };
        let sx = ((a * x + (b * y + c)) * scale).round_ties_even() as f32 / 32.0;
        let sy = ((d * x + (e * y + f)) * scale).round_ties_even() as f32 / 32.0;
        bilinear(img, sx, sy, false)
    })
}

/// Inverse-map an output rectangle in the destination coordinate system.
pub fn warp_affine(img: &Img, m: [f64; 6], columns: Range<usize>, rows: Range<usize>) -> Img {
    let [a, b, c, d, e, f] = m;
    let det = a * e - b * d;
    let inv_det = if det == 0.0 { 0.0 } else { det.recip() };
    let (ia, ib, id, ie) = (e * inv_det, -b * inv_det, -d * inv_det, a * inv_det);
    let (ic, iff) = (-ia * c - ib * f, -id * c - ie * f);
    // warpAffine accumulates x and y at 10-bit precision before rounding
    // to the same 5-bit fraction used by remap.
    let fixed = |value: f64| (1024.0 * value).round_ties_even() as i64;
    let x_terms: Vec<_> = columns
        .map(|x| (fixed(ia * x as f64), fixed(id * x as f64)))
        .collect();
    let y_terms: Vec<_> = rows
        .map(|y| (fixed(ib * y as f64 + ic), fixed(ie * y as f64 + iff)))
        .collect();
    Img::from_fn(x_terms.len(), y_terms.len(), |x, y| {
        let sx = ((x_terms[x].0 + y_terms[y].0 + 16) >> 5) as f32 / 32.0;
        let sy = ((x_terms[x].1 + y_terms[y].1 + 16) >> 5) as f32 / 32.0;
        bilinear(img, sx, sy, false)
    })
}

pub fn rotation_matrix_2d(cx: f64, cy: f64, angle: f64) -> [f64; 6] {
    let (beta, alpha) = angle.to_radians().sin_cos();
    [
        alpha,
        beta,
        (1.0 - alpha) * cx - beta * cy,
        -beta,
        alpha,
        beta * cx + (1.0 - alpha) * cy,
    ]
}

fn reflect101(index: isize, size: usize) -> usize {
    if size == 1 {
        return 0;
    }
    let edge = size as isize - 1;
    let index = index.rem_euclid(2 * edge);
    index.min(2 * edge - index) as usize
}

fn gaussian_kernel(sigma: f64) -> Vec<f32> {
    let radius = (3.0 * sigma).ceil() as isize;
    let weights: Vec<_> = (-radius..=radius)
        .map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    weights.into_iter().map(|val| (val / sum) as f32).collect()
}

fn gaussian_rows(img: &Img, kernel: &[f32], replicate: bool, first: usize, stride: usize) -> Img {
    let radius = kernel.len() / 2;
    let columns: Vec<_> = (0..img.w + 2 * radius)
        .map(|x| {
            let x = x as isize - radius as isize;
            if replicate {
                x.clamp(0, img.w as isize - 1) as usize
            } else {
                reflect101(x, img.w)
            }
        })
        .collect();
    let mut padded = vec![0.0; columns.len()];
    let width = (img.w - first).div_ceil(stride);
    let mut px = Vec::with_capacity(width * img.h);
    for row in img.px.chunks_exact(img.w) {
        for (dest, &x) in padded.iter_mut().zip(&columns) {
            *dest = row[x];
        }
        for window in padded.windows(kernel.len()).skip(first).step_by(stride) {
            px.push(
                window
                    .iter()
                    .zip(kernel)
                    .map(|(v, weight)| v * weight)
                    .sum(),
            );
        }
    }
    Img {
        w: width,
        h: img.h,
        px,
    }
}

fn separable_gaussian(
    img: &Img,
    kx: &[f32],
    ky: &[f32],
    replicate: bool,
    first_row: usize,
    row_stride: usize,
) -> Img {
    let horizontal = gaussian_rows(img, kx, replicate, 0, 1);
    gaussian_rows(
        &horizontal.transpose(),
        ky,
        replicate,
        first_row,
        row_stride,
    )
    .transpose()
}

pub fn gaussian_blur(img: &Img, sigma_x: f64, sigma_y: f64) -> Img {
    gaussian_blur_sampled_rows(img, sigma_x, sigma_y, 0, 1)
}

/// Evaluate the vertical pass only at output rows retained by the caller.
pub fn gaussian_blur_sampled_rows(
    img: &Img,
    sigma_x: f64,
    sigma_y: f64,
    first_row: usize,
    row_stride: usize,
) -> Img {
    separable_gaussian(
        img,
        &gaussian_kernel(sigma_x),
        &gaussian_kernel(sigma_y),
        false,
        first_row,
        row_stride,
    )
}

pub fn gaussian_smooth_1d(values: &[f32], sigma: f64) -> Vec<f32> {
    gaussian_rows(
        &Img {
            w: values.len(),
            h: 1,
            px: values.to_vec(),
        },
        &gaussian_kernel(sigma),
        false,
        0,
        1,
    )
    .px
}

pub fn adaptive_threshold_inv(gray: &Img, block: usize, c: f32) -> Img {
    let kernel = gaussian_kernel((block - 1) as f64 / 6.0);
    let mut mean = separable_gaussian(gray, &kernel, &kernel, true, 0, 1);
    for (value, &src) in mean.px.iter_mut().zip(&gray.px) {
        *value = if src <= *value - c { 255.0 } else { 0.0 };
    }
    mean
}

/// Inverse fixed threshold: pixels at or below `threshold` become
/// 255, the rest 0 -- the mask convention of the contour detectors.
pub fn threshold_inv(img: &Img, threshold: f32) -> Img {
    Img::from_fn(img.w, img.h, |x, y| {
        if img.at(x, y) <= threshold {
            255.0
        } else {
            0.0
        }
    })
}

/// Otsu's binarization level: the gray value whose two classes
/// (at-or-below vs above) have the largest between-class variance.
pub fn otsu_threshold(img: &Img) -> f32 {
    let mut hist = [0u64; 256];
    for &value in &img.px {
        hist[value.round().clamp(0.0, 255.0) as usize] += 1;
    }
    let total = img.px.len() as f64;
    let sum: f64 = hist
        .iter()
        .enumerate()
        .map(|(level, &count)| level as f64 * count as f64)
        .sum();
    let (mut weight0, mut sum0) = (0.0, 0.0);
    let (mut best_variance, mut best_level) = (-1.0, 0usize);
    for (level, &count) in hist.iter().enumerate() {
        weight0 += count as f64;
        sum0 += level as f64 * count as f64;
        let weight1 = total - weight0;
        if weight0 == 0.0 || weight1 == 0.0 {
            continue;
        }
        let mean0 = sum0 / weight0;
        let mean1 = (sum - sum0) / weight1;
        let variance = weight0 * weight1 * (mean0 - mean1).powi(2);
        if variance > best_variance {
            best_variance = variance;
            best_level = level;
        }
    }
    best_level as f32
}

fn box_rows(img: &Img, k: usize) -> Img {
    let columns: Vec<_> = (0..img.w + k - 1)
        .map(|x| reflect101(x as isize - (k / 2) as isize, img.w))
        .collect();
    let mut px = Vec::with_capacity(img.px.len());
    for row in img.px.chunks_exact(img.w) {
        let mut sum: f64 = columns[..k].iter().map(|&x| f64::from(row[x])).sum();
        px.push((sum / k as f64) as f32);
        for window in columns.windows(k + 1) {
            sum += f64::from(row[window[k]]) - f64::from(row[window[0]]);
            px.push((sum / k as f64) as f32);
        }
    }
    Img {
        w: img.w,
        h: img.h,
        px,
    }
}

pub fn box_filter(img: &Img, kw: usize, kh: usize) -> Img {
    box_rows(&box_rows(img, kw).transpose(), kh).transpose()
}

fn morph_rows(img: &Img, k: usize, take_max: bool) -> Img {
    let mut px = Vec::with_capacity(img.px.len());
    let mut window = VecDeque::with_capacity(k);
    for row in img.px.chunks_exact(img.w) {
        window.clear();
        let mut next = 0;
        for x in 0..img.w {
            let start = x.saturating_sub(k / 2);
            while window.front().is_some_and(|&i| i < start) {
                window.pop_front();
            }
            let end = (x + k - k / 2).min(img.w);
            while next < end {
                while window.back().is_some_and(|&i| {
                    if take_max {
                        row[i] <= row[next]
                    } else {
                        row[i] >= row[next]
                    }
                }) {
                    window.pop_back();
                }
                window.push_back(next);
                next += 1;
            }
            px.push(row[window[0]]);
        }
    }
    Img {
        w: img.w,
        h: img.h,
        px,
    }
}

pub fn erode(img: &Img, k: usize) -> Img {
    morph_rows(&morph_rows(img, k, false).transpose(), k, false).transpose()
}

pub fn dilate(img: &Img, k: usize) -> Img {
    morph_rows(&morph_rows(img, k, true).transpose(), k, true).transpose()
}

pub fn morph_close(img: &Img, k: usize) -> Img {
    erode(&dilate(img, k), k)
}

pub fn sobel_x_abs(img: &Img) -> Img {
    Img::from_fn(img.w, img.h, |x, y| {
        let left = reflect101(x as isize - 1, img.w);
        let right = reflect101(x as isize + 1, img.w);
        (img.at(right, y) - img.at(left, y)).abs()
    })
}

pub fn resize_linear(img: &Img, w: usize, h: usize) -> Img {
    let sx = img.w as f64 / w as f64;
    let sy = img.h as f64 / h as f64;
    Img::from_fn(w, h, |x, y| {
        bilinear(
            img,
            ((x as f64 + 0.5) * sx - 0.5) as f32,
            ((y as f64 + 0.5) * sy - 0.5) as f32,
            true,
        )
    })
}

pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let right = xp.partition_point(|&point| point <= x);
    if right == 0 {
        return fp[0];
    }
    if right == xp.len() {
        return fp[right - 1];
    }
    let left = right - 1;
    fp[left] + (x - xp[left]) * (fp[right] - fp[left]) / (xp[right] - xp[left])
}

pub fn convolve_same(profile: &[f64], kernel: &[f64]) -> Vec<f64> {
    let (long, short) = if profile.len() >= kernel.len() {
        (profile, kernel)
    } else {
        (kernel, profile)
    };
    let offset = (short.len() - 1) / 2;
    (0..long.len())
        .map(|index| {
            let center = index + offset;
            let start = center.saturating_sub(long.len() - 1);
            let stop = (center + 1).min(short.len());
            (start..stop).map(|k| long[center - k] * short[k]).sum()
        })
        .collect()
}

pub fn unwrap(phases: &mut [f64]) {
    let mut previous = phases[0];
    let mut correction = 0.0;
    for phase in &mut phases[1..] {
        let current = *phase;
        let difference = current - previous;
        if difference > TAU / 2.0 {
            correction -= TAU;
        } else if difference < -TAU / 2.0 {
            correction += TAU;
        }
        *phase += correction;
        previous = current;
    }
}

pub type Point = [f64; 2];

const MOORE: [(isize, isize); 8] = [
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
];

fn trace_contour(mask: &[bool], w: usize, h: usize, start: (isize, isize)) -> Vec<Point> {
    let mut contour = Vec::new();
    let mut current = start;
    let mut backtrack = (start.0 - 1, start.1);
    let mut first_step = None;
    loop {
        let entry = MOORE
            .iter()
            .position(|&(dx, dy)| (current.0 + dx, current.1 + dy) == backtrack)
            .unwrap();
        let mut next = None;
        for step in 0..8 {
            let i = (entry + step) % 8;
            let (dx, dy) = MOORE[i];
            let (x, y) = (current.0 + dx, current.1 + dy);
            if x >= 0
                && y >= 0
                && x < w as isize
                && y < h as isize
                && mask[y as usize * w + x as usize]
            {
                let (bx, by) = MOORE[(i + 7) % 8];
                next = Some((x, y));
                backtrack = (current.0 + bx, current.1 + by);
                break;
            }
        }
        // Jacob's criterion: stop when about to repeat the first directed step.
        if !contour.is_empty() && current == start && next == first_step {
            break;
        }
        contour.push([current.0 as f64, current.1 as f64]);
        let Some(next) = next else { break };
        first_step.get_or_insert(next);
        current = next;
    }
    contour
}

pub fn external_contours(mask: &Img) -> Vec<Vec<Point>> {
    let (w, h) = (mask.w, mask.h);
    let mask: Vec<_> = mask.px.iter().map(|&v| v != 0.0).collect();
    let mut visited = vec![false; mask.len()];
    let mut pending = Vec::new();
    let mut contours = Vec::new();
    for start in 0..mask.len() {
        if !mask[start] || visited[start] {
            continue;
        }
        // The first pixel of an 8-connected component is on its outer boundary.
        let contour = trace_contour(&mask, w, h, ((start % w) as isize, (start / w) as isize));
        contours.push(contour);
        // Mark whole runs of the component so holes do not create contours.
        visited[start] = true;
        pending.push(start);
        while let Some(index) = pending.pop() {
            let (x, y) = (index % w, index / w);
            let mut left = x;
            let mut right = x;
            while left > 0 && mask[y * w + left - 1] {
                left -= 1;
            }
            while right + 1 < w && mask[y * w + right + 1] {
                right += 1;
            }
            visited[y * w + left..=y * w + right].fill(true);
            for yy in [y.checked_sub(1), (y + 1 < h).then_some(y + 1)]
                .into_iter()
                .flatten()
            {
                let mut in_run = false;
                for xx in left.saturating_sub(1)..=(right + 1).min(w - 1) {
                    let neighbor = yy * w + xx;
                    if mask[neighbor] && !visited[neighbor] {
                        visited[neighbor] = true;
                        if !in_run {
                            pending.push(neighbor);
                        }
                        in_run = true;
                    } else {
                        in_run = false;
                    }
                }
            }
        }
    }
    contours
}

pub fn largest_external_contour(mask: &Img) -> Option<Vec<Point>> {
    let mut largest = None;
    let mut best_area = -1.0;
    for contour in external_contours(mask) {
        let area = contour_area(&contour);
        if area >= best_area {
            best_area = area;
            largest = Some(contour);
        }
    }
    largest
}

fn closed_edges(points: &[Point]) -> impl Iterator<Item = (Point, Point)> + '_ {
    points
        .iter()
        .copied()
        .zip(points.iter().copied().cycle().skip(1))
}

pub fn contour_area(points: &[Point]) -> f64 {
    closed_edges(points)
        .map(|(a, b)| a[0] * b[1] - a[1] * b[0])
        .sum::<f64>()
        .abs()
        / 2.0
}

pub fn distance(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

pub fn arc_length(points: &[Point]) -> f64 {
    closed_edges(points).map(|(a, b)| distance(a, b)).sum()
}

fn cross(a: Point, b: Point, c: Point) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

pub fn approx_poly_dp(contour: &[Point], epsilon: f64) -> Vec<Point> {
    if contour.len() <= 2 {
        return contour.to_vec();
    }
    let farthest_from = |start: usize| {
        let mut farthest = start;
        let mut best = 0.0;
        for offset in 1..contour.len() {
            let i = (start + offset) % contour.len();
            let d = distance(contour[start], contour[i]);
            if d > best {
                farthest = i;
                best = d;
            }
        }
        farthest
    };
    let first = farthest_from(0);
    let split = (farthest_from(first) + contour.len() - first) % contour.len();
    let mut ring = contour[first..].to_vec();
    ring.extend_from_slice(&contour[..first]);
    ring.push(ring[0]);
    let mut stack = vec![(split, contour.len()), (0, split)];
    let mut points = Vec::new();
    while let Some((first, last)) = stack.pop() {
        let length = distance(ring[first], ring[last]);
        let mut max_distance = 0.0;
        let mut middle = first;
        for i in first + 1..last {
            let d = if length == 0.0 {
                distance(ring[first], ring[i])
            } else {
                cross(ring[first], ring[last], ring[i]).abs() / length
            };
            if d > max_distance {
                max_distance = d;
                middle = i;
            }
        }
        if max_distance > epsilon {
            stack.push((middle, last));
            stack.push((first, middle));
        } else {
            points.push(ring[first]);
        }
    }
    points
}

fn convex_hull(points: &[Point]) -> Vec<Point> {
    let mut sorted = points.to_vec();
    sorted.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    sorted.dedup();
    if sorted.len() <= 1 {
        return sorted;
    }
    let mut hull = Vec::new();
    for &point in &sorted {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], point) <= 0.0 {
            hull.pop();
        }
        hull.push(point);
    }
    let upper_start = hull.len();
    for &point in sorted[..sorted.len() - 1].iter().rev() {
        while hull.len() > upper_start
            && cross(hull[hull.len() - 2], hull[hull.len() - 1], point) <= 0.0
        {
            hull.pop();
        }
        hull.push(point);
    }
    hull.pop();
    hull
}

pub fn min_area_rect(points: &[Point]) -> [Point; 4] {
    let hull = convex_hull(points);
    match hull.as_slice() {
        [] => return [[0.0; 2]; 4],
        &[a] => return [a; 4],
        &[a, b] => return [a, b, b, a],
        _ => {}
    }
    let dot = |a: Point, b: Point| a[0] * b[0] + a[1] * b[1];
    let mut supports = [0; 4];
    let mut best = [[0.0; 2]; 4];
    let mut best_area = f64::INFINITY;
    for (edge, (a, b)) in closed_edges(&hull).enumerate() {
        let len = distance(a, b);
        let u = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
        let v = [-u[1], u[0]];
        let normals = [u, v, [-u[0], -u[1]], [-v[0], -v[1]]];
        // All four support points advance around the hull as the edge rotates.
        for (index, normal) in supports.iter_mut().zip(normals) {
            if edge == 0 {
                *index = (0..hull.len())
                    .max_by(|&i, &j| dot(hull[i], normal).total_cmp(&dot(hull[j], normal)))
                    .unwrap();
            }
            loop {
                let next = (*index + 1) % hull.len();
                if dot(hull[next], normal) < dot(hull[*index], normal) {
                    break;
                }
                *index = next;
            }
        }
        let [hi_u, hi_v, lo_u, lo_v] = supports.map(|i| hull[i]);
        let (x0, x1) = (dot(lo_u, u), dot(hi_u, u));
        let (y0, y1) = (dot(lo_v, v), dot(hi_v, v));
        let area = (x1 - x0) * (y1 - y0);
        if area < best_area {
            best_area = area;
            best = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                .map(|[x, y]| [x * u[0] + y * v[0], x * u[1] + y * v[1]]);
        }
    }
    best
}

pub fn is_convex_quad(quad: &[Point; 4]) -> bool {
    let turns =
        std::array::from_fn::<_, 4, _>(|i| cross(quad[i], quad[(i + 1) % 4], quad[(i + 2) % 4]));
    turns.iter().all(|&v| v > 0.0) || turns.iter().all(|&v| v < 0.0)
}

pub fn perspective_transform(src: &[Point; 4], dst: &[Point; 4]) -> Option<[f64; 9]> {
    let mut system = [[0.0; 9]; 8];
    for (i, (&[x, y], &[u, v])) in src.iter().zip(dst).enumerate() {
        system[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -x * u, -y * u, u];
        system[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -x * v, -y * v, v];
    }
    for col in 0..8 {
        let pivot = (col..8)
            .max_by(|&a, &b| system[a][col].abs().total_cmp(&system[b][col].abs()))
            .unwrap();
        system.swap(col, pivot);
        let divisor = system[col][col];
        if divisor.abs() < f64::EPSILON {
            return None;
        }
        for value in &mut system[col][col..] {
            *value /= divisor;
        }
        for row in 0..8 {
            if row != col {
                let factor = system[row][col];
                for k in col..9 {
                    system[row][k] -= factor * system[col][k];
                }
            }
        }
    }
    Some(std::array::from_fn(
        |i| if i < 8 { system[i][8] } else { 1.0 },
    ))
}

pub fn multiply_3x3(a: [f64; 9], b: [f64; 9]) -> [f64; 9] {
    std::array::from_fn(|i| (0..3).map(|k| a[i / 3 * 3 + k] * b[k * 3 + i % 3]).sum())
}
