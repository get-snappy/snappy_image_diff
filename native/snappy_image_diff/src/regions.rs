use std::cmp::Reverse;

use image::RgbaImage;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub threshold: u8,
    pub dilation: u32,
    pub merge_distance: u32,
    pub min_changed_pixels: u64,
    pub max_regions: usize,
    pub max_coverage: f64,
}

/// Pixel bounds; `x1` and `y1` are exclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl Rect {
    pub fn width(&self) -> u32 {
        self.x1 - self.x0
    }

    pub fn height(&self) -> u32 {
        self.y1 - self.y0
    }

    fn area(&self) -> u64 {
        u64::from(self.width()) * u64::from(self.height())
    }

    fn union(&self, other: &Rect) -> Rect {
        Rect {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }

    /// Whether the gap between the rects is at most `distance` on both axes.
    fn near(&self, other: &Rect, distance: u32) -> bool {
        let gap =
            |a0: u32, a1: u32, b0: u32, b1: u32| b0.saturating_sub(a1).max(a0.saturating_sub(b1));
        gap(self.x0, self.x1, other.x0, other.x1) <= distance
            && gap(self.y0, self.y1, other.y0, other.y1) <= distance
    }

    pub fn padded(&self, padding: u32, width: u32, height: u32) -> Rect {
        Rect {
            x0: self.x0.saturating_sub(padding),
            y0: self.y0.saturating_sub(padding),
            x1: self.x1.saturating_add(padding).min(width),
            y1: self.y1.saturating_add(padding).min(height),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub bounds: Rect,
    pub changed_pixels: u64,
}

impl Region {
    fn absorb(&mut self, other: Region) {
        self.bounds = self.bounds.union(&other.bounds);
        self.changed_pixels += other.changed_pixels;
    }
}

#[derive(Debug, Default, PartialEq)]
pub struct Detection {
    pub coverage: f64,
    pub regions: Vec<Region>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct DimensionMismatch;

pub fn detect(
    baseline: &RgbaImage,
    current: &RgbaImage,
    options: &Options,
) -> Result<Detection, DimensionMismatch> {
    if baseline.dimensions() != current.dimensions() {
        return Err(DimensionMismatch);
    }
    if baseline.as_raw() == current.as_raw() {
        return Ok(Detection::default());
    }

    let (width, height) = baseline.dimensions();
    let row_bytes = width as usize * 4;
    let mut detector = StreamingDetector::new(width, height, *options);
    for (base_row, curr_row) in baseline
        .as_raw()
        .chunks_exact(row_bytes)
        .zip(current.as_raw().chunks_exact(row_bytes))
    {
        detector.add_row(base_row, 4, curr_row, 4);
    }
    Ok(detector.finish())
}

/// Largest per-channel difference within `bounds`, so callers can tell a
/// change too faint to see from one the eye should catch.
pub fn max_delta(baseline: &RgbaImage, current: &RgbaImage, bounds: &Rect) -> u8 {
    let stride = baseline.width() as usize * 4;
    let (x0, x1) = (bounds.x0 as usize * 4, bounds.x1 as usize * 4);
    (bounds.y0 as usize..bounds.y1 as usize)
        .flat_map(|y| {
            let row = y * stride;
            baseline.as_raw()[row + x0..row + x1]
                .iter()
                .zip(&current.as_raw()[row + x0..row + x1])
        })
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0)
}

/// A horizontal run of `joined` pixels on a single row.
#[derive(Clone, Copy)]
struct Run {
    x0: u32,
    x1: u32,
    id: usize,
}

/// Row-by-row streaming region detector using bitpacked (`u64`) sliding windows.
///
/// Uses `O(r * width / 8)` working memory instead of three full-image `Vec<bool>`
/// buffers, while producing identical connected components and bounds.
pub struct StreamingDetector {
    width: u32,
    height: u32,
    options: Options,
    r: usize,
    last_word_mask: u64,

    // Ring buffers for streaming separable dilation:
    // - `mask_ring` holds `r + 1` rows of raw changed-pixel bitsets
    // - `horiz_ring` holds `2*r + 1` rows of horizontally-dilated bitsets
    mask_ring: Vec<Vec<u64>>,
    mask_nonempty: Vec<bool>,
    horiz_ring: Vec<Vec<u64>>,
    horiz_nonempty: Vec<bool>,
    /// Scratch buffer for multi-pass horizontal bit-dilation.
    scratch: Vec<u64>,
    /// Reusable buffer for the current output row's vertically-dilated bitset.
    joined_row: Vec<u64>,
    /// Column counts used only when `r > 16` so vertical dilation stays O(w).
    col_counts: Vec<u32>,
    active_horiz: usize,

    in_y: usize,
    out_y: usize,

    // Run-based 8-connected components state (only previous and current rows of runs).
    prev_runs: Vec<Run>,
    curr_runs: Vec<Run>,
    parent: Vec<usize>,
    comp_regions: Vec<Option<Region>>,
}

impl StreamingDetector {
    pub fn new(width: u32, height: u32, options: Options) -> Self {
        let w = width as usize;
        let h = height as usize;
        let r = (options.dilation as usize).min(w.max(h));
        let words = w.div_ceil(64);
        let rem = w % 64;
        let last_word_mask = if rem == 0 { !0u64 } else { (1u64 << rem) - 1 };

        let mask_slots = r + 1;
        let horiz_slots = 2 * r + 1;

        StreamingDetector {
            width,
            height,
            options,
            r,
            last_word_mask,
            mask_ring: (0..mask_slots).map(|_| vec![0u64; words]).collect(),
            mask_nonempty: vec![false; mask_slots],
            horiz_ring: (0..horiz_slots).map(|_| vec![0u64; words]).collect(),
            horiz_nonempty: vec![false; horiz_slots],
            scratch: vec![0u64; words],
            joined_row: vec![0u64; words],
            col_counts: if r > 16 { vec![0u32; w] } else { Vec::new() },
            active_horiz: 0,
            in_y: 0,
            out_y: 0,
            prev_runs: Vec::new(),
            curr_runs: Vec::new(),
            parent: Vec::new(),
            comp_regions: Vec::new(),
        }
    }

    /// Feed row `in_y` from `baseline` and `current`.
    /// `samples`: 1 = Gray, 2 = GrayAlpha, 3 = RGB, 4 = RGBA.
    pub fn add_row(
        &mut self,
        base_row: &[u8],
        base_samples: usize,
        curr_row: &[u8],
        curr_samples: usize,
    ) {
        let y = self.in_y;
        let mask_slot = y % (self.r + 1);
        let horiz_slot = y % (2 * self.r + 1);

        // If `horiz_slot` is being overwritten, it is leaving the vertical window.
        if y >= 2 * self.r + 1 && self.horiz_nonempty[horiz_slot] {
            self.active_horiz -= 1;
            if self.r > 16 {
                sub_bits_from_counts(&self.horiz_ring[horiz_slot], &mut self.col_counts);
            }
        }

        let any_changed = fill_changed_bits(
            base_row,
            base_samples,
            curr_row,
            curr_samples,
            self.options.threshold,
            &mut self.mask_ring[mask_slot],
        );
        self.mask_nonempty[mask_slot] = any_changed;

        if any_changed {
            dilate_horiz_bits(
                &self.mask_ring[mask_slot],
                &mut self.horiz_ring[horiz_slot],
                &mut self.scratch,
                self.width as usize,
                self.r,
                self.last_word_mask,
            );
            self.horiz_nonempty[horiz_slot] = true;
            self.active_horiz += 1;
            if self.r > 16 {
                add_bits_to_counts(&self.horiz_ring[horiz_slot], &mut self.col_counts);
            }
        } else {
            self.horiz_nonempty[horiz_slot] = false;
        }

        self.in_y = y + 1;

        // Once we have `r` rows ahead of `out_y`, we can emit `out_y`.
        if y >= self.r {
            self.emit_row();
        }
    }

    /// Flush remaining buffered rows and return the final detection result.
    pub fn finish(mut self) -> Detection {
        let h = self.height as usize;
        while self.out_y < h {
            // Remove the row leaving the top of the vertical window (if any).
            if let Some(leaving) = self.out_y.checked_sub(self.r + 1) {
                let slot = leaving % (2 * self.r + 1);
                if self.horiz_nonempty[slot] {
                    self.active_horiz -= 1;
                    self.horiz_nonempty[slot] = false;
                    if self.r > 16 {
                        sub_bits_from_counts(&self.horiz_ring[slot], &mut self.col_counts);
                    }
                }
            }
            self.emit_row();
        }

        let mut regions: Vec<Region> = Vec::new();
        // Aggregate all component regions into their DSU roots.
        let n = self.parent.len();
        for i in 0..n {
            if let Some(reg) = self.comp_regions[i].take() {
                let root = find(&mut self.parent, i);
                match &mut self.comp_regions[root] {
                    Some(existing) => existing.absorb(reg),
                    slot => *slot = Some(reg),
                }
            }
        }
        for reg in self.comp_regions.into_iter().flatten() {
            regions.push(reg);
        }

        let mut regions = merge(regions, self.options.merge_distance);
        regions.retain(|region| region.changed_pixels >= self.options.min_changed_pixels);

        // Merged boxes are disjoint, so their areas sum to the covered area.
        let covered: u64 = regions.iter().map(|region| region.bounds.area()).sum();
        let coverage = if self.width == 0 || self.height == 0 {
            0.0
        } else {
            covered as f64 / (f64::from(self.width) * f64::from(self.height))
        };

        if coverage > self.options.max_coverage {
            regions.clear();
        }
        regions.sort_by_key(|region| {
            (
                Reverse(region.changed_pixels),
                region.bounds.y0,
                region.bounds.x0,
            )
        });
        regions.truncate(self.options.max_regions);

        Detection { coverage, regions }
    }

    fn emit_row(&mut self) {
        let y = self.out_y;
        self.out_y += 1;

        if self.active_horiz == 0 {
            self.prev_runs.clear();
            return;
        }

        // Build `joined_row` by vertically ORing the active window.
        if self.r <= 16 {
            self.joined_row.fill(0);
            let y_lo = y.saturating_sub(self.r);
            let y_hi = (y + self.r).min(self.in_y.saturating_sub(1));
            let ring_len = 2 * self.r + 1;
            for wy in y_lo..=y_hi {
                let slot = wy % ring_len;
                if self.horiz_nonempty[slot] {
                    for (dst, &src) in self.joined_row.iter_mut().zip(&self.horiz_ring[slot]) {
                        *dst |= src;
                    }
                }
            }
        } else {
            self.joined_row.fill(0);
            for (x, &cnt) in self.col_counts.iter().enumerate() {
                if cnt > 0 {
                    self.joined_row[x >> 6] |= 1u64 << (x & 63);
                }
            }
        }

        let mask_slot = y % (self.r + 1);
        let mask_has_bits = self.mask_nonempty[mask_slot];
        let mask_bits = &self.mask_ring[mask_slot];

        // Extract horizontal runs of 1-bits from `joined_row` using hardware ctz.
        self.curr_runs.clear();
        let w = self.width as usize;
        let mut x = 0usize;
        while let Some(x0) = next_one_bit(&self.joined_row, x, w) {
            let x1 = next_zero_bit(&self.joined_row, x0, w);
            let id = self.parent.len();
            self.parent.push(id);
            let changed = if mask_has_bits {
                changed_in_bits(mask_bits, x0, x1, y as u32)
            } else {
                None
            };
            self.comp_regions.push(changed);
            self.curr_runs.push(Run {
                x0: x0 as u32,
                x1: x1 as u32,
                id,
            });
            x = x1;
        }

        // Union touching runs with the previous row (8-connected).
        let mut above = 0usize;
        let prev_len = self.prev_runs.len();
        for run in &self.curr_runs {
            while above < prev_len && self.prev_runs[above].x1 < run.x0 {
                above += 1;
            }
            let mut touching = above;
            while touching < prev_len && self.prev_runs[touching].x0 <= run.x1 {
                union(&mut self.parent, self.prev_runs[touching].id, run.id);
                touching += 1;
            }
        }

        std::mem::swap(&mut self.prev_runs, &mut self.curr_runs);
    }
}

/// Fill `out` with 1-bits where pixels in `base_row` and `curr_row` differ by more
/// than `threshold` on any channel. Returns `true` if any bit was set.
fn fill_changed_bits(
    base_row: &[u8],
    base_samples: usize,
    curr_row: &[u8],
    curr_samples: usize,
    threshold: u8,
    out: &mut [u64],
) -> bool {
    // Fast path: identical raw rows have zero changed pixels.
    if base_samples == curr_samples && base_row == curr_row {
        return false;
    }

    out.fill(0);
    let mut any = false;

    match (base_samples, curr_samples) {
        (4, 4) => {
            let (b_px, _) = base_row.as_chunks::<4>();
            let (c_px, _) = curr_row.as_chunks::<4>();
            for (word_idx, (bw, cw)) in b_px.chunks(64).zip(c_px.chunks(64)).enumerate() {
                if bw == cw {
                    continue;
                }
                let mut bits = 0u64;
                for (bit, (a, b)) in bw.iter().zip(cw).enumerate() {
                    if a != b
                        && (a[0].abs_diff(b[0]) > threshold
                            || a[1].abs_diff(b[1]) > threshold
                            || a[2].abs_diff(b[2]) > threshold
                            || a[3].abs_diff(b[3]) > threshold)
                    {
                        bits |= 1u64 << bit;
                    }
                }
                if bits != 0 {
                    out[word_idx] = bits;
                    any = true;
                }
            }
        }
        (3, 3) => {
            let (b_px, _) = base_row.as_chunks::<3>();
            let (c_px, _) = curr_row.as_chunks::<3>();
            for (word_idx, (bw, cw)) in b_px.chunks(64).zip(c_px.chunks(64)).enumerate() {
                if bw == cw {
                    continue;
                }
                let mut bits = 0u64;
                for (bit, (a, b)) in bw.iter().zip(cw).enumerate() {
                    if a != b
                        && (a[0].abs_diff(b[0]) > threshold
                            || a[1].abs_diff(b[1]) > threshold
                            || a[2].abs_diff(b[2]) > threshold)
                    {
                        bits |= 1u64 << bit;
                    }
                }
                if bits != 0 {
                    out[word_idx] = bits;
                    any = true;
                }
            }
        }
        _ => {
            let pixels = base_row
                .chunks_exact(base_samples)
                .zip(curr_row.chunks_exact(curr_samples));
            for (x, (a, b)) in pixels.enumerate() {
                let pa = pixel_rgba(a, base_samples);
                let pb = pixel_rgba(b, curr_samples);
                if pa[0].abs_diff(pb[0]) > threshold
                    || pa[1].abs_diff(pb[1]) > threshold
                    || pa[2].abs_diff(pb[2]) > threshold
                    || pa[3].abs_diff(pb[3]) > threshold
                {
                    out[x >> 6] |= 1u64 << (x & 63);
                    any = true;
                }
            }
        }
    }

    any
}

#[inline]
fn pixel_rgba(px: &[u8], samples: usize) -> [u8; 4] {
    match samples {
        1 => [px[0], px[0], px[0], 255],
        2 => [px[0], px[0], px[0], px[1]],
        3 => [px[0], px[1], px[2], 255],
        _ => [px[0], px[1], px[2], px[3]],
    }
}

/// Horizontal bitset dilation by radius `r` using O(log r) shift-OR doubling passes.
fn dilate_horiz_bits(
    src: &[u64],
    dst: &mut [u64],
    scratch: &mut [u64],
    w: usize,
    r: usize,
    last_word_mask: u64,
) {
    let words = src.len();
    if words == 0 {
        return;
    }
    if r == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let r = r.min(w);

    // Build steps: cur_r grows as 0 -> 1 -> 4 -> 13 -> ... (each step <= 2*cur_r + 1 and <= 63).
    let mut cur_r = 0usize;
    let mut first = true;
    let mut in_dst = false;

    while cur_r < r {
        let step = (r - cur_r).min(2 * cur_r + 1).min(63);
        let inv = 64 - step;
        let (input, output): (&[u64], &mut [u64]) = if first {
            first = false;
            in_dst = true;
            (src, dst)
        } else if in_dst {
            in_dst = false;
            (&*dst, scratch)
        } else {
            in_dst = true;
            (&*scratch, dst)
        };

        let mut prev = 0u64;
        for i in 0..words {
            let cur = input[i];
            let next = if i + 1 < words { input[i + 1] } else { 0 };
            output[i] = cur | (cur << step) | (prev >> inv) | (cur >> step) | (next << inv);
            prev = cur;
        }
        output[words - 1] &= last_word_mask;
        cur_r += step;
    }

    if !in_dst {
        dst.copy_from_slice(scratch);
    }
}

fn add_bits_to_counts(bits: &[u64], counts: &mut [u32]) {
    for (wi, &word) in bits.iter().enumerate() {
        let mut w = word;
        let base = wi * 64;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            counts[base + tz] += 1;
            w &= w - 1;
        }
    }
}

fn sub_bits_from_counts(bits: &[u64], counts: &mut [u32]) {
    for (wi, &word) in bits.iter().enumerate() {
        let mut w = word;
        let base = wi * 64;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            counts[base + tz] -= 1;
            w &= w - 1;
        }
    }
}

#[inline]
fn next_one_bit(bits: &[u64], start: usize, limit: usize) -> Option<usize> {
    if start >= limit {
        return None;
    }
    let mut wi = start >> 6;
    let bit = start & 63;
    let mut word = bits[wi] & (!0u64 << bit);
    loop {
        if word != 0 {
            let pos = (wi << 6) + word.trailing_zeros() as usize;
            return (pos < limit).then_some(pos);
        }
        wi += 1;
        if wi >= bits.len() {
            return None;
        }
        word = bits[wi];
    }
}

#[inline]
fn next_zero_bit(bits: &[u64], start: usize, limit: usize) -> usize {
    if start >= limit {
        return limit;
    }
    let mut wi = start >> 6;
    let bit = start & 63;
    let mut inv = (!bits[wi]) & (!0u64 << bit);
    loop {
        if inv != 0 {
            let pos = (wi << 6) + inv.trailing_zeros() as usize;
            return pos.min(limit);
        }
        wi += 1;
        if wi >= bits.len() {
            return limit;
        }
        inv = !bits[wi];
    }
}

fn changed_in_bits(mask: &[u64], x0: usize, x1: usize, y: u32) -> Option<Region> {
    let w0 = x0 >> 6;
    let w1 = (x1 - 1) >> 6;
    let lo_mask = !0u64 << (x0 & 63);
    let hi_shift = 64 - (((x1 - 1) & 63) + 1);
    let hi_mask = !0u64 >> hi_shift;

    let mut first: Option<usize> = None;
    let mut last: usize = 0;
    let mut count: u64 = 0;

    if w0 == w1 {
        let word = mask[w0] & lo_mask & hi_mask;
        if word == 0 {
            return None;
        }
        first = Some((w0 << 6) + word.trailing_zeros() as usize);
        last = (w0 << 6) + 63 - word.leading_zeros() as usize;
        count = u64::from(word.count_ones());
    } else {
        for wi in w0..=w1 {
            let mut word = mask[wi];
            if wi == w0 {
                word &= lo_mask;
            }
            if wi == w1 {
                word &= hi_mask;
            }
            if word != 0 {
                if first.is_none() {
                    first = Some((wi << 6) + word.trailing_zeros() as usize);
                }
                last = (wi << 6) + 63 - word.leading_zeros() as usize;
                count += u64::from(word.count_ones());
            }
        }
    }

    let first = first?;
    Some(Region {
        bounds: Rect {
            x0: first as u32,
            y0: y,
            x1: (last + 1) as u32,
            y1: y + 1,
        },
        changed_pixels: count,
    })
}

fn find(parent: &mut [usize], mut index: usize) -> usize {
    while parent[index] != index {
        parent[index] = parent[parent[index]];
        index = parent[index];
    }
    index
}

fn union(parent: &mut [usize], a: usize, b: usize) {
    let (root_a, root_b) = (find(parent, a), find(parent, b));
    if root_a != root_b {
        parent[root_a.max(root_b)] = root_a.min(root_b);
    }
}

/// Absorbing a region can bring it within reach of ones already placed, so
/// passes repeat until nothing merges.
fn merge(mut regions: Vec<Region>, distance: u32) -> Vec<Region> {
    loop {
        let count = regions.len();
        let mut merged: Vec<Region> = Vec::with_capacity(count);
        for region in regions {
            match merged
                .iter_mut()
                .find(|existing| existing.bounds.near(&region.bounds, distance))
            {
                Some(existing) => existing.absorb(region),
                None => merged.push(region),
            }
        }
        if merged.len() == count {
            return merged;
        }
        regions = merged;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    const OPTIONS: Options = Options {
        threshold: 4,
        dilation: 2,
        merge_distance: 8,
        min_changed_pixels: 1,
        max_regions: 6,
        max_coverage: 0.5,
    };

    const BLACK: [u8; 4] = [0, 0, 0, 255];

    fn blank(width: u32, height: u32) -> RgbaImage {
        RgbaImage::from_pixel(width, height, Rgba([255, 255, 255, 255]))
    }

    fn rect(x0: u32, y0: u32, x1: u32, y1: u32) -> Rect {
        Rect { x0, y0, x1, y1 }
    }

    fn paint(image: &mut RgbaImage, area: Rect, colour: [u8; 4]) {
        for y in area.y0..area.y1 {
            for x in area.x0..area.x1 {
                image.put_pixel(x, y, Rgba(colour));
            }
        }
    }

    fn painted(width: u32, height: u32, areas: &[Rect]) -> (RgbaImage, RgbaImage) {
        let baseline = blank(width, height);
        let mut current = baseline.clone();
        for &area in areas {
            paint(&mut current, area, BLACK);
        }
        (baseline, current)
    }

    #[test]
    fn identical_images_have_no_regions() {
        let image = blank(50, 50);
        assert_eq!(detect(&image, &image, &OPTIONS), Ok(Detection::default()));
    }

    #[test]
    fn dimension_mismatch_is_an_error() {
        assert_eq!(
            detect(&blank(10, 10), &blank(10, 11), &OPTIONS),
            Err(DimensionMismatch)
        );
    }

    #[test]
    fn differences_at_or_below_threshold_are_ignored() {
        let baseline = blank(20, 20);
        let mut current = baseline.clone();
        paint(&mut current, rect(5, 5, 11, 11), [251, 251, 251, 255]);
        assert_eq!(
            detect(&baseline, &current, &OPTIONS),
            Ok(Detection::default())
        );
    }

    #[test]
    fn single_block_reports_exact_unpadded_bounds() {
        let (baseline, current) = painted(100, 100, &[rect(10, 20, 20, 25)]);
        let detection = detect(&baseline, &current, &OPTIONS).unwrap();
        assert_eq!(
            detection.regions,
            vec![Region {
                bounds: rect(10, 20, 20, 25),
                changed_pixels: 50
            }]
        );
        assert!((detection.coverage - 50.0 / 10_000.0).abs() < 1e-12);
    }

    #[test]
    fn one_pixel_outline_is_one_region() {
        let (baseline, current) = painted(
            100,
            100,
            &[
                rect(20, 20, 61, 21),
                rect(20, 50, 61, 51),
                rect(20, 20, 21, 51),
                rect(60, 20, 61, 51),
            ],
        );
        let detection = detect(&baseline, &current, &OPTIONS).unwrap();
        assert_eq!(detection.regions.len(), 1);
        assert_eq!(detection.regions[0].bounds, rect(20, 20, 61, 51));
    }

    #[test]
    fn nearby_fragments_merge_and_distant_ones_do_not() {
        let (baseline, current) = painted(
            200,
            200,
            &[
                rect(10, 10, 13, 13),
                rect(20, 10, 23, 13),
                rect(150, 150, 156, 156),
            ],
        );
        let detection = detect(&baseline, &current, &OPTIONS).unwrap();
        assert_eq!(
            detection.regions,
            vec![
                Region {
                    bounds: rect(150, 150, 156, 156),
                    changed_pixels: 36
                },
                Region {
                    bounds: rect(10, 10, 23, 13),
                    changed_pixels: 18
                },
            ]
        );
    }

    #[test]
    fn diagonal_neighbours_are_connected() {
        let baseline = blank(20, 20);
        let mut current = baseline.clone();
        for i in 0..10 {
            current.put_pixel(5 + i, 5 + i, Rgba(BLACK));
        }
        let options = Options {
            dilation: 0,
            merge_distance: 0,
            ..OPTIONS
        };
        let detection = detect(&baseline, &current, &options).unwrap();
        assert_eq!(detection.regions.len(), 1);
        assert_eq!(detection.regions[0].changed_pixels, 10);
    }

    #[test]
    fn u_shape_joined_from_below_is_one_component() {
        let (baseline, current) = painted(
            30,
            30,
            &[rect(5, 5, 6, 21), rect(15, 5, 16, 21), rect(5, 20, 16, 21)],
        );
        let options = Options {
            dilation: 0,
            merge_distance: 0,
            ..OPTIONS
        };
        let detection = detect(&baseline, &current, &options).unwrap();
        assert_eq!(detection.regions.len(), 1);
        assert_eq!(detection.regions[0].bounds, rect(5, 5, 16, 21));
    }

    #[test]
    fn small_regions_below_minimum_are_dropped() {
        let (baseline, current) = painted(100, 100, &[rect(5, 5, 6, 6), rect(50, 50, 60, 60)]);
        let options = Options {
            min_changed_pixels: 4,
            ..OPTIONS
        };
        let detection = detect(&baseline, &current, &options).unwrap();
        assert_eq!(detection.regions.len(), 1);
        assert_eq!(detection.regions[0].bounds, rect(50, 50, 60, 60));
    }

    #[test]
    fn coverage_above_maximum_returns_no_regions() {
        let (baseline, current) = painted(100, 100, &[rect(0, 30, 100, 100)]);
        let detection = detect(&baseline, &current, &OPTIONS).unwrap();
        assert!(detection.regions.is_empty());
        assert!((detection.coverage - 0.7).abs() < 1e-12);
    }

    #[test]
    fn keeps_only_the_largest_regions() {
        let areas: Vec<Rect> = (0..8u32)
            .map(|i| rect(i * 50, 5, i * 50 + i + 1, 6 + i))
            .collect();
        let (baseline, current) = painted(400, 40, &areas);
        let options = Options {
            max_regions: 3,
            ..OPTIONS
        };
        let detection = detect(&baseline, &current, &options).unwrap();
        let sizes: Vec<u64> = detection.regions.iter().map(|r| r.changed_pixels).collect();
        assert_eq!(sizes, vec![64, 49, 36]);
    }

    #[test]
    fn alpha_changes_count() {
        let baseline = blank(10, 10);
        let mut current = baseline.clone();
        current.put_pixel(3, 3, Rgba([255, 255, 255, 0]));
        let detection = detect(&baseline, &current, &OPTIONS).unwrap();
        assert_eq!(detection.regions.len(), 1);
    }

    #[test]
    fn padding_is_clamped_to_the_image() {
        assert_eq!(rect(2, 3, 9, 10).padded(5, 10, 12), rect(0, 0, 10, 12));
        assert_eq!(
            rect(20, 20, 31, 31).padded(5, 100, 100),
            rect(15, 15, 36, 36)
        );
    }

    #[test]
    fn rects_are_near_when_the_gap_is_within_distance() {
        let a = rect(0, 0, 10, 10);
        assert!(a.near(&rect(10, 0, 20, 10), 0));
        assert!(a.near(&rect(15, 0, 20, 10), 5));
        assert!(!a.near(&rect(16, 0, 20, 10), 5));
        assert!(!a.near(&rect(0, 16, 10, 20), 5));
    }

    #[test]
    fn max_delta_is_the_largest_channel_difference_inside_the_bounds() {
        let baseline = blank(20, 20);
        let mut current = baseline.clone();
        paint(&mut current, rect(2, 2, 4, 4), [250, 255, 255, 255]);
        paint(&mut current, rect(10, 10, 12, 12), [255, 155, 255, 255]);

        assert_eq!(max_delta(&baseline, &current, &rect(0, 0, 8, 8)), 5);
        assert_eq!(max_delta(&baseline, &current, &rect(0, 0, 20, 20)), 100);
        assert_eq!(max_delta(&baseline, &current, &rect(14, 14, 20, 20)), 0);
        assert_eq!(max_delta(&baseline, &current, &rect(5, 5, 5, 9)), 0);
    }

    #[test]
    fn dilation_extends_by_radius_only() {
        let mut src = vec![0u64; 1];
        let mut dst = vec![0u64; 1];
        let mut scratch = vec![0u64; 1];
        src[0] = 1u64 << 3;
        dilate_horiz_bits(&src, &mut dst, &mut scratch, 7, 1, (1u64 << 7) - 1);
        assert_eq!(dst[0], (1 << 2) | (1 << 3) | (1 << 4));

        // Verify 2D dilation radius via StreamingDetector on a 7x7 image with 1 changed pixel
        // and another pixel just inside vs just outside 2*r + 1 = 3 distance.
        let mut base = blank(7, 7);
        let mut curr = base.clone();
        curr.put_pixel(3, 3, Rgba(BLACK));
        curr.put_pixel(6, 3, Rgba(BLACK)); // gap of 2 pixels -> joined at dilation=1 (each expands by 1 -> 4 and 5 touch!)
        let opts = Options {
            dilation: 1,
            merge_distance: 0,
            ..OPTIONS
        };
        assert_eq!(detect(&base, &curr, &opts).unwrap().regions.len(), 1);

        base = blank(10, 10);
        curr = base.clone();
        curr.put_pixel(2, 2, Rgba(BLACK));
        curr.put_pixel(6, 2, Rgba(BLACK)); // gap of 3 pixels -> NOT joined at dilation=1 (3 and 5 don't touch)
        assert_eq!(detect(&base, &curr, &opts).unwrap().regions.len(), 2);
    }

    #[test]
    fn streaming_detector_handles_word_boundaries_and_large_dilation() {
        // Test across 64-bit word boundaries (width = 130) and large dilation (r = 20 > 16).
        let (baseline, current) = painted(
            130,
            80,
            &[
                rect(62, 10, 66, 14), // straddles 64-bit boundary
                rect(127, 5, 130, 8), // touches right edge
                rect(0, 75, 3, 80),   // touches left & bottom edges
            ],
        );
        for dilation in [0u32, 1, 2, 3, 4, 20] {
            let opts = Options {
                dilation,
                merge_distance: 0,
                max_coverage: 1.0,
                ..OPTIONS
            };
            let det = detect(&baseline, &current, &opts).unwrap();
            let total_changed: u64 = det.regions.iter().map(|r| r.changed_pixels).sum();
            assert_eq!(total_changed, 16 + 9 + 15);
        }
    }
}
