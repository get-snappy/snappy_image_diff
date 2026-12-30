use std::io::Write;

use image::imageops::FilterType;
use image::DynamicImage;

use crate::decode;

/// Size with the long edge at most `max_edge`, preserving aspect ratio; `None`
/// when the image already fits.
pub fn target_size(width: u32, height: u32, max_edge: u32) -> Option<(u32, u32)> {
    let long = width.max(height);
    if long <= max_edge {
        return None;
    }

    let scale = f64::from(max_edge) / f64::from(long);
    let scaled = |edge: u32| ((f64::from(edge) * scale).round() as u32).clamp(1, max_edge);
    Some((scaled(width), scaled(height)))
}

/// Lanczos3 keeps small text legible after heavy downscaling.
pub fn resize(image: &DynamicImage, (width, height): (u32, u32)) -> DynamicImage {
    image.resize_exact(width, height, FilterType::Lanczos3)
}

const FIXED_SHIFT: i32 = 14;
const FIXED_ONE: i32 = 1 << FIXED_SHIFT;
/// Keep 4 fractional bits (signed) between horizontal and vertical passes so
/// Lanczos3 negative lobes aren't clipped to [0, 255] mid-filter.
const INTER_FRAC: i32 = 4;
const INTER_SHIFT: i32 = FIXED_SHIFT - INTER_FRAC;
const INTER_HALF: i32 = 1 << (INTER_SHIFT - 1);
const FINAL_SHIFT: i32 = FIXED_SHIFT + INTER_FRAC;
const FINAL_HALF: i32 = 1 << (FINAL_SHIFT - 1);

#[inline]
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

#[inline]
fn lanczos3(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 3.0 {
        sinc(ax) * sinc(ax / 3.0)
    } else {
        0.0
    }
}

struct TapRange {
    start: usize,
    offset: usize,
    len: usize,
}

struct KernelTable {
    ranges: Vec<TapRange>,
    weights: Vec<i32>,
    max_taps: usize,
}

impl KernelTable {
    fn lanczos3(src_len: usize, dst_len: usize) -> Self {
        let ratio = src_len as f64 / dst_len as f64;
        let scale = ratio.max(1.0);
        let support = 3.0 * scale;

        let mut ranges = Vec::with_capacity(dst_len);
        let mut weights = Vec::with_capacity(dst_len * ((2.0 * support).ceil() as usize + 2));
        let mut raw = Vec::new();
        let mut max_taps = 0usize;

        for dst_i in 0..dst_len {
            let center = (dst_i as f64 + 0.5) * ratio - 0.5;
            let left = (center - support).ceil().max(0.0) as usize;
            let right = (center + support)
                .floor()
                .min((src_len - 1) as f64)
                .max(left as f64) as usize;

            raw.clear();
            let mut sum = 0.0f64;
            for j in left..=right {
                let w = lanczos3((j as f64 - center) / scale);
                raw.push(w);
                sum += w;
            }

            let offset = weights.len();
            let mut fixed_sum = 0i32;
            let mut peak_idx = 0usize;
            let mut peak_val = f64::NEG_INFINITY;
            if sum.abs() < 1e-12 {
                weights.push(FIXED_ONE);
                ranges.push(TapRange {
                    start: left,
                    offset,
                    len: 1,
                });
                max_taps = max_taps.max(1);
                continue;
            }

            for (idx, &w) in raw.iter().enumerate() {
                let norm = w / sum;
                if norm > peak_val {
                    peak_val = norm;
                    peak_idx = idx;
                }
                let q = (norm * f64::from(FIXED_ONE)).round() as i32;
                weights.push(q);
                fixed_sum += q;
            }
            // Keep exact DC gain so flat areas don't drift by 1 LSB.
            weights[offset + peak_idx] += FIXED_ONE - fixed_sum;

            let len = right - left + 1;
            max_taps = max_taps.max(len);
            ranges.push(TapRange {
                start: left,
                offset,
                len,
            });
        }

        KernelTable {
            ranges,
            weights,
            max_taps,
        }
    }
}

fn resample_horizontal(src: &[u8], dst: &mut [i16], ch: usize, table: &KernelTable) {
    match ch {
        3 => {
            let (src_px, _) = src.as_chunks::<3>();
            let (dst_px, _) = dst.as_chunks_mut::<3>();
            for (d, range) in dst_px.iter_mut().zip(&table.ranges) {
                let ws = &table.weights[range.offset..range.offset + range.len];
                let sp = &src_px[range.start..range.start + range.len];
                let mut r = INTER_HALF;
                let mut g = INTER_HALF;
                let mut b = INTER_HALF;
                for (p, &w) in sp.iter().zip(ws) {
                    r += i32::from(p[0]) * w;
                    g += i32::from(p[1]) * w;
                    b += i32::from(p[2]) * w;
                }
                d[0] = (r >> INTER_SHIFT) as i16;
                d[1] = (g >> INTER_SHIFT) as i16;
                d[2] = (b >> INTER_SHIFT) as i16;
            }
        }
        4 => {
            let (src_px, _) = src.as_chunks::<4>();
            let (dst_px, _) = dst.as_chunks_mut::<4>();
            for (d, range) in dst_px.iter_mut().zip(&table.ranges) {
                let ws = &table.weights[range.offset..range.offset + range.len];
                let sp = &src_px[range.start..range.start + range.len];
                let mut r = INTER_HALF;
                let mut g = INTER_HALF;
                let mut b = INTER_HALF;
                let mut a = INTER_HALF;
                for (p, &w) in sp.iter().zip(ws) {
                    r += i32::from(p[0]) * w;
                    g += i32::from(p[1]) * w;
                    b += i32::from(p[2]) * w;
                    a += i32::from(p[3]) * w;
                }
                d[0] = (r >> INTER_SHIFT) as i16;
                d[1] = (g >> INTER_SHIFT) as i16;
                d[2] = (b >> INTER_SHIFT) as i16;
                d[3] = (a >> INTER_SHIFT) as i16;
            }
        }
        1 => {
            for (d, range) in dst.iter_mut().zip(&table.ranges) {
                let ws = &table.weights[range.offset..range.offset + range.len];
                let sp = &src[range.start..range.start + range.len];
                let mut v = INTER_HALF;
                for (&p, &w) in sp.iter().zip(ws) {
                    v += i32::from(p) * w;
                }
                *d = (v >> INTER_SHIFT) as i16;
            }
        }
        2 => {
            let (src_px, _) = src.as_chunks::<2>();
            let (dst_px, _) = dst.as_chunks_mut::<2>();
            for (d, range) in dst_px.iter_mut().zip(&table.ranges) {
                let ws = &table.weights[range.offset..range.offset + range.len];
                let sp = &src_px[range.start..range.start + range.len];
                let mut v = INTER_HALF;
                let mut a = INTER_HALF;
                for (p, &w) in sp.iter().zip(ws) {
                    v += i32::from(p[0]) * w;
                    a += i32::from(p[1]) * w;
                }
                d[0] = (v >> INTER_SHIFT) as i16;
                d[1] = (a >> INTER_SHIFT) as i16;
            }
        }
        _ => unreachable!(),
    }
}

/// Stream-decode, Lanczos3-resize, and fast-PNG-encode in `O(taps * dst_width)` memory
/// instead of materializing full input and intermediate images.
/// Returns `Ok(None)` if the PNG format isn't supported by streaming (e.g., 16-bit or interlaced).
pub fn resize_png_streaming(
    png_bytes: &[u8],
    (dst_w, dst_h): (u32, u32),
) -> Result<Option<Vec<u8>>, decode::Error> {
    let Some(mut rows) = decode::PngRows::open(png_bytes)? else {
        return Ok(None);
    };
    let (src_w, src_h) = rows.dimensions();
    let ch = rows.samples;
    let color = match ch {
        1 => png::ColorType::Grayscale,
        2 => png::ColorType::GrayscaleAlpha,
        3 => png::ColorType::Rgb,
        4 => png::ColorType::Rgba,
        _ => return Ok(None),
    };

    let h_table = KernelTable::lanczos3(src_w as usize, dst_w as usize);
    let v_table = KernelTable::lanczos3(src_h as usize, dst_h as usize);

    let row_bytes = dst_w as usize * ch;
    let ring_len = v_table.max_taps.max(1);
    let mut ring: Vec<Vec<i16>> = (0..ring_len).map(|_| vec![0i16; row_bytes]).collect();
    let mut acc: Vec<i32> = vec![0; row_bytes];
    let mut out_row: Vec<u8> = vec![0u8; row_bytes];

    struct SharedVec(std::rc::Rc<std::cell::RefCell<Vec<u8>>>);
    impl Write for SharedVec {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.borrow_mut().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let out_buf = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    {
        let mut encoder = png::Encoder::new(SharedVec(std::rc::Rc::clone(&out_buf)), dst_w, dst_h);
        encoder.set_color(color);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        encoder.set_filter(png::Filter::Up);
        let mut writer = encoder
            .write_header()
            .map_err(|_| decode::Error::Invalid)?
            .into_stream_writer()
            .map_err(|_| decode::Error::Invalid)?;

        let mut next_src_y = 0usize;
        for range in &v_table.ranges {
            let bottom = range.start + range.len - 1;
            while next_src_y <= bottom {
                let src_row = rows.next_row()?.ok_or(decode::Error::Invalid)?;
                resample_horizontal(src_row, &mut ring[next_src_y % ring_len], ch, &h_table);
                next_src_y += 1;
            }

            acc.fill(FINAL_HALF);
            let ws = &v_table.weights[range.offset..range.offset + range.len];
            for (i, &w) in ws.iter().enumerate() {
                let r = &ring[(range.start + i) % ring_len];
                for (a, &p) in acc.iter_mut().zip(r) {
                    *a += i32::from(p) * w;
                }
            }
            for (d, &a) in out_row.iter_mut().zip(&acc) {
                *d = (a >> FINAL_SHIFT).clamp(0, 255) as u8;
            }
            writer
                .write_all(&out_row)
                .map_err(|_| decode::Error::Invalid)?;
        }

        // Drain any remaining rows and verify stream termination.
        while next_src_y < src_h as usize {
            rows.next_row()?.ok_or(decode::Error::Invalid)?;
            next_src_y += 1;
        }
        rows.finish()?;
        writer.finish().map_err(|_| decode::Error::Invalid)?;
    }

    let out_bytes = std::rc::Rc::try_unwrap(out_buf)
        .expect("encoder dropped")
        .into_inner();
    Ok(Some(out_bytes))
}

/// Enlarging stops here so a degenerate sliver cannot blow up the response.
const MAX_ENLARGE: u32 = 8;

/// Integer factor that brings the long edge up to about `target` when it is
/// shorter than `below`; 1 means leave the image alone. `below` of 0 disables
/// enlarging.
pub fn enlarge_factor(width: u32, height: u32, below: u32, target: u32) -> u32 {
    let long = width.max(height).max(1);
    if long >= below {
        return 1;
    }
    (target / long).clamp(2, MAX_ENLARGE)
}

/// Nearest-neighbour keeps every source pixel a crisp block, so one-pixel
/// borders and colour shifts stay visible instead of being smoothed away.
pub fn enlarge(image: &DynamicImage, factor: u32) -> DynamicImage {
    image.resize_exact(
        image.width() * factor,
        image.height() * factor,
        FilterType::Nearest,
    )
}

/// Fast integer nearest-neighbour enlargement of a raw packed pixel buffer (`channels` = 3 or 4).
pub fn enlarge_raw(
    src: &[u8],
    width: u32,
    height: u32,
    channels: usize,
    factor: u32,
) -> Vec<u8> {
    let f = factor as usize;
    let w = width as usize;
    let h = height as usize;
    let src_stride = w * channels;
    let dst_stride = w * f * channels;
    let mut dst = vec![0u8; dst_stride * h * f];

    for y in 0..h {
        let src_row = &src[y * src_stride..(y + 1) * src_stride];
        let first_dst_y = y * f;
        let dst_row_start = first_dst_y * dst_stride;

        // Expand one row horizontally.
        {
            let first_row = &mut dst[dst_row_start..dst_row_start + dst_stride];
            for (x, px) in src_row.chunks_exact(channels).enumerate() {
                let base = x * f * channels;
                for rep in 0..f {
                    let off = base + rep * channels;
                    first_row[off..off + channels].copy_from_slice(px);
                }
            }
        }

        // Duplicate the expanded row vertically `f - 1` times.
        for rep in 1..f {
            let target_start = (first_dst_y + rep) * dst_stride;
            dst.copy_within(dst_row_start..dst_row_start + dst_stride, target_start);
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    #[test]
    fn enlarge_factor_targets_the_long_edge() {
        assert_eq!(enlarge_factor(52, 52, 128, 256), 4);
        assert_eq!(enlarge_factor(68, 40, 128, 256), 3);
        assert_eq!(enlarge_factor(100, 10, 128, 256), 2);
    }

    #[test]
    fn enlarge_factor_is_at_least_two_and_capped() {
        assert_eq!(enlarge_factor(127, 127, 128, 200), 2);
        assert_eq!(enlarge_factor(3, 3, 128, 256), MAX_ENLARGE);
        assert_eq!(enlarge_factor(0, 0, 128, 256), MAX_ENLARGE);
    }

    #[test]
    fn enlarge_factor_leaves_large_images_and_disabled_option_alone() {
        assert_eq!(enlarge_factor(128, 10, 128, 256), 1);
        assert_eq!(enlarge_factor(10, 10, 0, 256), 1);
    }

    #[test]
    fn enlarge_repeats_pixels_without_blending() {
        let mut image = RgbaImage::from_pixel(2, 1, Rgba([0, 0, 0, 255]));
        image.put_pixel(1, 0, Rgba([255, 255, 255, 255]));

        let enlarged = enlarge(&DynamicImage::ImageRgba8(image), 3).into_rgba8();
        assert_eq!(enlarged.dimensions(), (6, 3));
        for y in 0..3 {
            for x in 0..6 {
                let expected = if x < 3 { 0 } else { 255 };
                assert_eq!(
                    enlarged.get_pixel(x, y).0,
                    [expected, expected, expected, 255]
                );
            }
        }
    }

    #[test]
    fn leaves_images_within_bounds_alone() {
        assert_eq!(target_size(1568, 800, 1568), None);
        assert_eq!(target_size(10, 10, 1568), None);
    }

    #[test]
    fn scales_portrait_by_height() {
        assert_eq!(target_size(1280, 4200, 1568), Some((478, 1568)));
    }

    #[test]
    fn scales_landscape_by_width() {
        assert_eq!(target_size(3000, 1000, 1500), Some((1500, 500)));
    }

    #[test]
    fn never_collapses_an_edge_to_zero() {
        assert_eq!(target_size(10_000, 1, 100), Some((100, 1)));
    }

    #[test]
    fn resizes_pixels() {
        let resized = resize(&DynamicImage::new_rgba8(400, 100), (200, 50));
        assert_eq!((resized.width(), resized.height()), (200, 50));
    }

    #[test]
    fn streaming_lanczos3_matches_reference_closely() {
        use image::{ImageFormat, Rgb, RgbImage};
        use std::io::Cursor;

        // Smooth gradient + sharp edge to exercise Lanczos3 ringing & DC preservation.
        let img = RgbImage::from_fn(240, 180, |x, y| {
            if x < 120 {
                Rgb([40, 120, 220])
            } else {
                Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
            }
        });
        let dyn_img = DynamicImage::ImageRgb8(img);
        let mut png_bytes = Vec::new();
        dyn_img
            .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .unwrap();

        let ref_img = resize(&dyn_img, (80, 60)).into_rgb8();
        let streamed_png = resize_png_streaming(&png_bytes, (80, 60))
            .unwrap()
            .unwrap();
        let streamed_img = decode::png(&streamed_png).unwrap().into_rgb8();

        assert_eq!(streamed_img.dimensions(), (80, 60));
        // Solid region on the left must be exact (0 DC drift).
        assert_eq!(streamed_img.get_pixel(10, 30).0, [40, 120, 220]);
        // Every pixel should closely match image::imageops::resize Lanczos3.
        let max_diff = ref_img
            .as_raw()
            .iter()
            .zip(streamed_img.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        assert!(max_diff <= 2, "max channel diff was {max_diff}");
    }

    #[test]
    fn enlarge_raw_matches_enlarge() {
        let mut image = RgbaImage::from_pixel(3, 2, Rgba([10, 20, 30, 255]));
        image.put_pixel(1, 0, Rgba([200, 100, 50, 128]));
        image.put_pixel(2, 1, Rgba([5, 250, 125, 255]));

        let expected = enlarge(&DynamicImage::ImageRgba8(image.clone()), 3).into_rgba8();
        let actual = enlarge_raw(image.as_raw(), 3, 2, 4, 3);
        assert_eq!(actual.as_slice(), expected.as_raw().as_slice());
    }
}
