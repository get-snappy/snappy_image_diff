use image::RgbaImage;

use crate::regions::{DimensionMismatch, Rect};

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub threshold: u8,
    pub max_shift: u32,
    pub min_explained: f64,
    pub region: Option<Rect>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shift {
    pub dx: i32,
    pub dy: i32,
    pub match_ratio: f64,
    pub explained: f64,
}

const MAX_SAMPLES: usize = 4096;
const COARSE_STEP: i32 = 4;
const COARSE_SAMPLES: usize = 1024;

#[inline]
fn pixels_match(a: &[u8], b: &[u8], threshold: u8) -> bool {
    a[0].abs_diff(b[0]) <= threshold
        && a[1].abs_diff(b[1]) <= threshold
        && a[2].abs_diff(b[2]) <= threshold
        && a[3].abs_diff(b[3]) <= threshold
}

/// Estimate the dominant `(dx, dy)` translation of content from `baseline` to
/// `current` (so baseline pixel `(x, y)` lands at `(x + dx, y + dy)` in
/// `current`). Returns `Ok(None)` when images are identical or when no shift
/// explains at least `options.min_explained` of the changed pixels.
pub fn detect(
    baseline: &RgbaImage,
    current: &RgbaImage,
    options: &Options,
) -> Result<Option<Shift>, DimensionMismatch> {
    if baseline.dimensions() != current.dimensions() {
        return Err(DimensionMismatch);
    }
    if baseline.as_raw() == current.as_raw() || options.max_shift == 0 {
        return Ok(None);
    }

    let (img_w, img_h) = baseline.dimensions();
    let bounds = match options.region {
        Some(r) => Rect {
            x0: r.x0.min(img_w),
            y0: r.y0.min(img_h),
            x1: r.x1.min(img_w),
            y1: r.y1.min(img_h),
        },
        None => Rect {
            x0: 0,
            y0: 0,
            x1: img_w,
            y1: img_h,
        },
    };

    if bounds.x0 >= bounds.x1 || bounds.y0 >= bounds.y1 {
        return Ok(None);
    }

    let w = img_w as usize;
    let h = img_h as usize;
    let base_raw = baseline.as_raw();
    let curr_raw = current.as_raw();
    let threshold = options.threshold;

    // Collect changed pixel coordinates within bounds.
    let mut changed: Vec<(i32, i32)> = Vec::new();
    for y in bounds.y0..bounds.y1 {
        let row = y as usize * w * 4;
        for x in bounds.x0..bounds.x1 {
            let idx = row + x as usize * 4;
            if !pixels_match(&base_raw[idx..idx + 4], &curr_raw[idx..idx + 4], threshold) {
                changed.push((x as i32, y as i32));
            }
        }
    }

    if changed.is_empty() {
        return Ok(None);
    }

    let samples = subsample(&changed, MAX_SAMPLES);
    let coarse_samples = subsample(&changed, COARSE_SAMPLES);
    let max_s = options.max_shift as i32;

    let score_samples = |pts: &[(i32, i32)], dx: i32, dy: i32| -> u64 {
        let mut matched: u64 = 0;
        let wi = w as i32;
        let hi = h as i32;
        for &(x, y) in pts {
            let nx = x + dx;
            let ny = y + dy;
            if nx >= 0 && nx < wi && ny >= 0 && ny < hi {
                let bi = (y as usize * w + x as usize) * 4;
                let ci = (ny as usize * w + nx as usize) * 4;
                if pixels_match(&base_raw[bi..bi + 4], &curr_raw[ci..ci + 4], threshold) {
                    matched += 1;
                }
            }
        }
        matched
    };

    let mut best_dx = 0i32;
    let mut best_dy = 0i32;
    let mut best_score = 0u64;

    // 1. Exact pure-vertical and pure-horizontal scans (covers >95% of UI shifts).
    for d in -max_s..=max_s {
        if d == 0 {
            continue;
        }
        let sv = score_samples(&samples, 0, d);
        if sv > best_score || (sv == best_score && sv > 0 && d.abs() < best_dx.abs() + best_dy.abs())
        {
            best_score = sv;
            best_dx = 0;
            best_dy = d;
        }
        let sh = score_samples(&samples, d, 0);
        if sh > best_score || (sh == best_score && sh > 0 && d.abs() < best_dx.abs() + best_dy.abs())
        {
            best_score = sh;
            best_dx = d;
            best_dy = 0;
        }
    }

    // 2. Coarse 2D grid scan for diagonal shifts, then refine locally.
    let mut coarse_dx = 0i32;
    let mut coarse_dy = 0i32;
    let mut coarse_best = 0u64;
    let mut dy = -max_s;
    while dy <= max_s {
        let mut dx = -max_s;
        while dx <= max_s {
            if dx != 0 && dy != 0 {
                let s = score_samples(&coarse_samples, dx, dy);
                if s > coarse_best {
                    coarse_best = s;
                    coarse_dx = dx;
                    coarse_dy = dy;
                }
            }
            dx += COARSE_STEP;
        }
        dy += COARSE_STEP;
    }

    if coarse_best > 0 {
        let rx0 = (coarse_dx - COARSE_STEP).max(-max_s);
        let rx1 = (coarse_dx + COARSE_STEP).min(max_s);
        let ry0 = (coarse_dy - COARSE_STEP).max(-max_s);
        let ry1 = (coarse_dy + COARSE_STEP).min(max_s);
        for ry in ry0..=ry1 {
            for rx in rx0..=rx1 {
                if rx == 0 && ry == 0 {
                    continue;
                }
                let s = score_samples(&samples, rx, ry);
                if s > best_score
                    || (s == best_score
                        && s > 0
                        && rx.abs() + ry.abs() < best_dx.abs() + best_dy.abs())
                {
                    best_score = s;
                    best_dx = rx;
                    best_dy = ry;
                }
            }
        }
    }

    if best_score == 0 || (best_dx == 0 && best_dy == 0) {
        return Ok(None);
    }

    // 3. Exact full verification across the overlapping area of `bounds`.
    let x_start = (bounds.x0 as i32).max(-best_dx) as u32;
    let x_end = (bounds.x1 as i32).min(img_w as i32 - best_dx).max(0) as u32;
    let y_start = (bounds.y0 as i32).max(-best_dy) as u32;
    let y_end = (bounds.y1 as i32).min(img_h as i32 - best_dy).max(0) as u32;

    if x_start >= x_end || y_start >= y_end {
        return Ok(None);
    }

    let mut overlap_total: u64 = 0;
    let mut changed_before: u64 = 0;
    let mut changed_after: u64 = 0;
    let mut newly_matched_changed: u64 = 0;

    for y in y_start..y_end {
        let ny = (y as i32 + best_dy) as usize;
        let row_b = y as usize * w * 4;
        let row_c_shifted = ny * w * 4;
        for x in x_start..x_end {
            let nx = (x as i32 + best_dx) as usize;
            let bi = row_b + x as usize * 4;
            let ci_shifted = row_c_shifted + nx * 4;

            overlap_total += 1;
            let matched_before =
                pixels_match(&base_raw[bi..bi + 4], &curr_raw[bi..bi + 4], threshold);
            let matched_after = pixels_match(
                &base_raw[bi..bi + 4],
                &curr_raw[ci_shifted..ci_shifted + 4],
                threshold,
            );

            if !matched_before {
                changed_before += 1;
                if matched_after {
                    newly_matched_changed += 1;
                }
            }
            if !matched_after {
                changed_after += 1;
            }
        }
    }

    if overlap_total == 0 || changed_before == 0 {
        return Ok(None);
    }

    // Net reduction in changed pixels across the overlap (prevents false
    // positives where shifting breaks unchanged areas to match changed ones).
    let net_explained = if changed_before > changed_after {
        (changed_before - changed_after) as f64 / changed_before as f64
    } else {
        0.0
    };
    let changed_explained = newly_matched_changed as f64 / changed_before as f64;
    let explained = net_explained.min(changed_explained);

    if explained < options.min_explained {
        return Ok(None);
    }

    let match_ratio = (overlap_total - changed_after) as f64 / overlap_total as f64;

    Ok(Some(Shift {
        dx: best_dx,
        dy: best_dy,
        match_ratio,
        explained,
    }))
}

fn subsample(points: &[(i32, i32)], max: usize) -> Vec<(i32, i32)> {
    if points.len() <= max {
        return points.to_vec();
    }
    let step = points.len() / max;
    points.iter().step_by(step).take(max).copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    fn solid(w: u32, h: u32, color: [u8; 4]) -> RgbaImage {
        RgbaImage::from_pixel(w, h, Rgba(color))
    }

    fn draw_box(img: &mut RgbaImage, x0: u32, y0: u32, w: u32, h: u32, color: [u8; 4]) {
        for y in y0..(y0 + h).min(img.height()) {
            for x in x0..(x0 + w).min(img.width()) {
                img.put_pixel(x, y, Rgba(color));
            }
        }
    }

    fn default_opts() -> Options {
        Options {
            threshold: 4,
            max_shift: 64,
            min_explained: 0.5,
            region: None,
        }
    }

    #[test]
    fn detects_vertical_shift() {
        let mut base = solid(200, 200, [255, 255, 255, 255]);
        draw_box(&mut base, 20, 40, 120, 30, [30, 41, 59, 255]);
        draw_box(&mut base, 20, 90, 140, 20, [79, 70, 229, 255]);

        let mut curr = solid(200, 200, [255, 255, 255, 255]);
        draw_box(&mut curr, 20, 50, 120, 30, [30, 41, 59, 255]);
        draw_box(&mut curr, 20, 100, 140, 20, [79, 70, 229, 255]);

        let shift = detect(&base, &curr, &default_opts()).unwrap().unwrap();
        assert_eq!((shift.dx, shift.dy), (0, 10));
        assert!(shift.match_ratio > 0.99);
        assert!(shift.explained > 0.99);
    }

    #[test]
    fn detects_horizontal_and_diagonal_shift() {
        let mut base = solid(200, 200, [255, 255, 255, 255]);
        draw_box(&mut base, 40, 40, 80, 50, [16, 185, 129, 255]);

        let mut curr = solid(200, 200, [255, 255, 255, 255]);
        draw_box(&mut curr, 52, 33, 80, 50, [16, 185, 129, 255]);

        let shift = detect(&base, &curr, &default_opts()).unwrap().unwrap();
        assert_eq!((shift.dx, shift.dy), (12, -7));
        assert!(shift.match_ratio > 0.99);
    }

    #[test]
    fn ignores_colour_only_changes() {
        let mut base = solid(200, 200, [255, 255, 255, 255]);
        draw_box(&mut base, 40, 40, 100, 40, [220, 38, 38, 255]);

        let mut curr = solid(200, 200, [255, 255, 255, 255]);
        draw_box(&mut curr, 40, 40, 100, 40, [37, 99, 235, 255]);

        assert_eq!(detect(&base, &curr, &default_opts()).unwrap(), None);
    }

    #[test]
    fn returns_none_for_identical_images() {
        let base = solid(100, 100, [255, 255, 255, 255]);
        assert_eq!(detect(&base, &base, &default_opts()).unwrap(), None);
    }
}
