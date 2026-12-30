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

#[derive(Clone, Copy)]
struct Sample {
    x: i32,
    y: i32,
    px: [u8; 4],
}

#[inline]
fn pixels_match_4(a: &[u8], b: &[u8], threshold: u8) -> bool {
    a[0].abs_diff(b[0]) <= threshold
        && a[1].abs_diff(b[1]) <= threshold
        && a[2].abs_diff(b[2]) <= threshold
        && a[3].abs_diff(b[3]) <= threshold
}

#[inline]
fn pixels_match_3(a: &[u8], b: &[u8], threshold: u8) -> bool {
    a[0].abs_diff(b[0]) <= threshold
        && a[1].abs_diff(b[1]) <= threshold
        && a[2].abs_diff(b[2]) <= threshold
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
    let (w, h) = baseline.dimensions();
    Ok(detect_raw(baseline.as_raw(), current.as_raw(), w, h, 4, options))
}

/// Same as `detect`, operating on packed RGB (`channels == 3`) or RGBA (`channels == 4`) buffers.
pub fn detect_raw(
    base_raw: &[u8],
    curr_raw: &[u8],
    img_w: u32,
    img_h: u32,
    channels: usize,
    options: &Options,
) -> Option<Shift> {
    debug_assert!(channels == 3 || channels == 4);
    if base_raw == curr_raw || options.max_shift == 0 {
        return None;
    }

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
        return None;
    }

    let w = img_w as usize;
    let h = img_h as usize;
    let row_stride = w * channels;
    let x0_b = bounds.x0 as usize * channels;
    let x1_b = bounds.x1 as usize * channels;
    let threshold = options.threshold;

    // Pass 1: count changed pixels in `bounds` without allocating a giant Vec.
    let mut total_changed: usize = 0;
    for y in bounds.y0..bounds.y1 {
        let row = y as usize * row_stride;
        let b_slice = &base_raw[row + x0_b..row + x1_b];
        let c_slice = &curr_raw[row + x0_b..row + x1_b];
        if b_slice == c_slice {
            continue;
        }
        if channels == 4 {
            for (bp, cp) in b_slice.as_chunks::<4>().0.iter().zip(c_slice.as_chunks::<4>().0) {
                if bp != cp && !pixels_match_4(bp, cp, threshold) {
                    total_changed += 1;
                }
            }
        } else {
            for (bp, cp) in b_slice.as_chunks::<3>().0.iter().zip(c_slice.as_chunks::<3>().0) {
                if bp != cp && !pixels_match_3(bp, cp, threshold) {
                    total_changed += 1;
                }
            }
        }
    }

    if total_changed == 0 {
        return None;
    }

    // Pass 2: collect only the exact subsampled points (pre-packed with their baseline pixel).
    let step = if total_changed <= MAX_SAMPLES {
        1
    } else {
        total_changed / MAX_SAMPLES
    };
    let coarse_step = if total_changed <= COARSE_SAMPLES {
        1
    } else {
        total_changed / COARSE_SAMPLES
    };

    let mut samples: Vec<Sample> = Vec::with_capacity(total_changed.min(MAX_SAMPLES));
    let mut coarse_samples: Vec<Sample> = Vec::with_capacity(total_changed.min(COARSE_SAMPLES));
    let mut seen: usize = 0;
    let mut next_sample: usize = 0;
    let mut next_coarse: usize = 0;

    'collect: for y in bounds.y0..bounds.y1 {
        let row = y as usize * row_stride;
        let b_slice = &base_raw[row + x0_b..row + x1_b];
        let c_slice = &curr_raw[row + x0_b..row + x1_b];
        if b_slice == c_slice {
            continue;
        }
        for x in bounds.x0..bounds.x1 {
            let off = (x - bounds.x0) as usize * channels;
            let bp = &b_slice[off..off + channels];
            let cp = &c_slice[off..off + channels];
            let changed = if channels == 4 {
                bp != cp && !pixels_match_4(bp, cp, threshold)
            } else {
                bp != cp && !pixels_match_3(bp, cp, threshold)
            };
            if changed {
                let want_s = seen == next_sample && samples.len() < MAX_SAMPLES;
                let want_c = seen == next_coarse && coarse_samples.len() < COARSE_SAMPLES;
                if want_s || want_c {
                    let px = if channels == 4 {
                        [bp[0], bp[1], bp[2], bp[3]]
                    } else {
                        [bp[0], bp[1], bp[2], 255]
                    };
                    let s = Sample {
                        x: x as i32,
                        y: y as i32,
                        px,
                    };
                    if want_s {
                        samples.push(s);
                        next_sample += step;
                    }
                    if want_c {
                        coarse_samples.push(s);
                        next_coarse += coarse_step;
                    }
                    if samples.len() == MAX_SAMPLES && coarse_samples.len() == COARSE_SAMPLES {
                        break 'collect;
                    }
                }
                seen += 1;
            }
        }
    }

    let max_s = options.max_shift as i32;
    let wi = w as u32;
    let hi = h as u32;

    // Exact branch-and-bound scorer: stops as soon as reaching `min_needed` becomes impossible.
    let score_bounded = |pts: &[Sample], dx: i32, dy: i32, min_needed: u64| -> u64 {
        let total = pts.len() as u64;
        if min_needed > total {
            return 0;
        }
        let max_misses = total - min_needed;
        let mut matched: u64 = 0;
        let mut misses: u64 = 0;

        if channels == 4 {
            for s in pts {
                let nx = s.x.wrapping_add(dx) as u32;
                let ny = s.y.wrapping_add(dy) as u32;
                if nx < wi && ny < hi {
                    let ci = (ny as usize * w + nx as usize) * 4;
                    if pixels_match_4(&s.px, &curr_raw[ci..ci + 4], threshold) {
                        matched += 1;
                        continue;
                    }
                }
                misses += 1;
                if misses > max_misses {
                    return 0;
                }
            }
        } else {
            for s in pts {
                let nx = s.x.wrapping_add(dx) as u32;
                let ny = s.y.wrapping_add(dy) as u32;
                if nx < wi && ny < hi {
                    let ci = (ny as usize * w + nx as usize) * 3;
                    if pixels_match_3(&s.px, &curr_raw[ci..ci + 3], threshold) {
                        matched += 1;
                        continue;
                    }
                }
                misses += 1;
                if misses > max_misses {
                    return 0;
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
        let dist = d.abs();
        let best_dist = best_dx.abs() + best_dy.abs();
        let min_v = if best_score > 0 && dist < best_dist {
            best_score
        } else {
            best_score + 1
        };
        let sv = score_bounded(&samples, 0, d, min_v);
        if sv > best_score || (sv == best_score && sv > 0 && dist < best_dist) {
            best_score = sv;
            best_dx = 0;
            best_dy = d;
        }

        let best_dist = best_dx.abs() + best_dy.abs();
        let min_h = if best_score > 0 && dist < best_dist {
            best_score
        } else {
            best_score + 1
        };
        let sh = score_bounded(&samples, d, 0, min_h);
        if sh > best_score || (sh == best_score && sh > 0 && dist < best_dist) {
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
                let s = score_bounded(&coarse_samples, dx, dy, coarse_best + 1);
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
                let dist = rx.abs() + ry.abs();
                let best_dist = best_dx.abs() + best_dy.abs();
                let min_r = if best_score > 0 && dist < best_dist {
                    best_score
                } else {
                    best_score + 1
                };
                let s = score_bounded(&samples, rx, ry, min_r);
                if s > best_score || (s == best_score && s > 0 && dist < best_dist) {
                    best_score = s;
                    best_dx = rx;
                    best_dy = ry;
                }
            }
        }
    }

    if best_score == 0 || (best_dx == 0 && best_dy == 0) {
        return None;
    }

    // 3. Exact full verification across the overlapping area of `bounds`.
    let x_start = (bounds.x0 as i32).max(-best_dx) as u32;
    let x_end = (bounds.x1 as i32).min(img_w as i32 - best_dx).max(0) as u32;
    let y_start = (bounds.y0 as i32).max(-best_dy) as u32;
    let y_end = (bounds.y1 as i32).min(img_h as i32 - best_dy).max(0) as u32;

    if x_start >= x_end || y_start >= y_end {
        return None;
    }

    let span_pixels = (x_end - x_start) as u64;
    let overlap_total = span_pixels * (y_end - y_start) as u64;
    let mut changed_before: u64 = 0;
    let mut changed_after: u64 = 0;
    let mut newly_matched_changed: u64 = 0;

    let xb0 = x_start as usize * channels;
    let xb1 = x_end as usize * channels;
    let xc0 = (x_start as i32 + best_dx) as usize * channels;
    let xc1 = (x_end as i32 + best_dx) as usize * channels;

    for y in y_start..y_end {
        let ny = (y as i32 + best_dy) as usize;
        let b_row = &base_raw[y as usize * row_stride + xb0..y as usize * row_stride + xb1];
        let c_row = &curr_raw[y as usize * row_stride + xb0..y as usize * row_stride + xb1];
        let cs_row = &curr_raw[ny * row_stride + xc0..ny * row_stride + xc1];

        let eq_before = b_row == c_row;
        let eq_after = b_row == cs_row;
        if eq_before && eq_after {
            continue;
        }

        if channels == 4 {
            for ((bp, cp), csp) in b_row
                .as_chunks::<4>()
                .0
                .iter()
                .zip(c_row.as_chunks::<4>().0)
                .zip(cs_row.as_chunks::<4>().0)
            {
                let matched_before = eq_before || bp == cp || pixels_match_4(bp, cp, threshold);
                let matched_after = eq_after || bp == csp || pixels_match_4(bp, csp, threshold);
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
        } else {
            for ((bp, cp), csp) in b_row
                .as_chunks::<3>()
                .0
                .iter()
                .zip(c_row.as_chunks::<3>().0)
                .zip(cs_row.as_chunks::<3>().0)
            {
                let matched_before = eq_before || bp == cp || pixels_match_3(bp, cp, threshold);
                let matched_after = eq_after || bp == csp || pixels_match_3(bp, csp, threshold);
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
    }

    if overlap_total == 0 || changed_before == 0 {
        return None;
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
        return None;
    }

    let match_ratio = (overlap_total - changed_after) as f64 / overlap_total as f64;

    Some(Shift {
        dx: best_dx,
        dy: best_dy,
        match_ratio,
        explained,
    })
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
