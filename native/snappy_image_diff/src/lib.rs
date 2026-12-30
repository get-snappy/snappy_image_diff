mod compare;
mod decode;
mod fit;
mod regions;
mod shift;

use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{imageops, ColorType, DynamicImage, ImageEncoder, RgbaImage};
use rustler::types::atom::{self, Atom};
use rustler::{Binary, Encoder, Env, NewBinary, NifMap, NifResult, Term};
use std::path::Path;

rustler::atoms! {
    decode_error,
    different,
    dimension_mismatch,
    images_match,
    baseline_image_not_found,
    comparison_image_not_found,
    write_failure,
    too_large,
    encode_error,
}

impl From<compare::Error> for Atom {
    fn from(error: compare::Error) -> Atom {
        match error {
            compare::Error::Baseline => baseline_image_not_found(),
            compare::Error::Comparison => comparison_image_not_found(),
            compare::Error::DimensionMismatch => dimension_mismatch(),
            compare::Error::Write => write_failure(),
        }
    }
}

#[rustler::nif(schedule = "DirtyCpu")]
pub fn diff<'a>(
    env: Env<'a>,
    before_path: &str,
    after_path: &str,
    output_path: &str,
) -> NifResult<Term<'a>> {
    let output_file = format!("{}.png", output_path);
    let result = compare::compare(
        Path::new(before_path),
        Path::new(after_path),
        Some(Path::new(&output_file)),
    );
    Ok(match result {
        Ok(None) => (atom::ok(), images_match()).encode(env),
        Ok(Some(score)) => (atom::error(), different(), score, output_file).encode(env),
        Err(error) => (atom::error(), Atom::from(error)).encode(env),
    })
}

#[rustler::nif(schedule = "DirtyCpu")]
pub fn score<'a>(env: Env<'a>, before_path: &str, after_path: &str) -> NifResult<Term<'a>> {
    let result = compare::compare(Path::new(before_path), Path::new(after_path), None);
    Ok(match result {
        Ok(None) => (atom::ok(), images_match()).encode(env),
        Ok(Some(score)) => (atom::error(), different(), score).encode(env),
        Err(error) => (atom::error(), Atom::from(error)).encode(env),
    })
}

#[derive(NifMap)]
struct RegionOptions {
    threshold: u8,
    dilation: u32,
    merge_distance: u32,
    min_changed_pixels: u64,
    padding: u32,
    max_regions: usize,
    max_coverage: f64,
    enlarge_below: u32,
    enlarge_to: u32,
}

impl From<&RegionOptions> for regions::Options {
    fn from(options: &RegionOptions) -> Self {
        regions::Options {
            threshold: options.threshold,
            dilation: options.dilation,
            merge_distance: options.merge_distance,
            min_changed_pixels: options.min_changed_pixels,
            max_regions: options.max_regions,
            max_coverage: options.max_coverage,
        }
    }
}

#[derive(NifMap)]
struct Crop<'a> {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    changed_pixels: u64,
    max_delta: u8,
    scale: u32,
    baseline_png: Binary<'a>,
    current_png: Binary<'a>,
}

#[derive(NifMap)]
struct Regions<'a> {
    coverage: f64,
    regions: Vec<Crop<'a>>,
}

impl From<decode::Error> for Atom {
    fn from(error: decode::Error) -> Atom {
        match error {
            decode::Error::TooLarge => too_large(),
            decode::Error::Invalid => decode_error(),
        }
    }
}

impl From<regions::DimensionMismatch> for Atom {
    fn from(_: regions::DimensionMismatch) -> Atom {
        dimension_mismatch()
    }
}

fn reply<'a>(env: Env<'a>, result: Result<impl Encoder, Atom>) -> NifResult<Term<'a>> {
    Ok(match result {
        Ok(value) => (atom::ok(), value).encode(env),
        Err(reason) => (atom::error(), reason).encode(env),
    })
}

/// Encode speed matters more than size: output is built per request.
fn encode_png_raw<'a>(
    env: Env<'a>,
    pixels: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
) -> Result<Binary<'a>, Atom> {
    let mut bytes = Vec::new();
    PngEncoder::new_with_quality(&mut bytes, CompressionType::Fast, FilterType::Sub)
        .write_image(pixels, width, height, color.into())
        .map_err(|_| encode_error())?;

    let mut binary = NewBinary::new(env, bytes.len());
    binary.as_mut_slice().copy_from_slice(&bytes);
    Ok(binary.into())
}

fn encode_png<'a>(env: Env<'a>, image: &DynamicImage) -> Result<Binary<'a>, Atom> {
    encode_png_raw(env, image.as_bytes(), image.width(), image.height(), image.color())
}

fn crop(image: &RgbaImage, bounds: &regions::Rect) -> DynamicImage {
    let view = imageops::crop_imm(image, bounds.x0, bounds.y0, bounds.width(), bounds.height());
    DynamicImage::ImageRgba8(view.to_image())
}

#[rustler::nif(schedule = "DirtyCpu")]
fn region_crops_nif<'a>(
    env: Env<'a>,
    baseline: Binary,
    current: Binary,
    options: RegionOptions,
) -> NifResult<Term<'a>> {
    reply(env, region_crops(env, &baseline, &current, &options))
}

fn copy_row_span(src: &[u8], src_samples: usize, dst: &mut [u8], dst_channels: usize, x0: usize, x1: usize) {
    if src_samples == dst_channels {
        dst.copy_from_slice(&src[x0 * src_samples..x1 * src_samples]);
        return;
    }
    let count = x1 - x0;
    for i in 0..count {
        let s = &src[(x0 + i) * src_samples..];
        let d = &mut dst[i * dst_channels..(i + 1) * dst_channels];
        match (src_samples, dst_channels) {
            (1, 3) => {
                d[0] = s[0];
                d[1] = s[0];
                d[2] = s[0];
            }
            (1, 4) => {
                d[0] = s[0];
                d[1] = s[0];
                d[2] = s[0];
                d[3] = 255;
            }
            (2, 4) => {
                d[0] = s[0];
                d[1] = s[0];
                d[2] = s[0];
                d[3] = s[1];
            }
            (3, 4) => {
                d[0] = s[0];
                d[1] = s[1];
                d[2] = s[2];
                d[3] = 255;
            }
            _ => unreachable!(),
        }
    }
}

fn row_span_max_delta(
    base_row: &[u8],
    base_samples: usize,
    curr_row: &[u8],
    curr_samples: usize,
    x0: usize,
    x1: usize,
) -> u8 {
    if base_samples == curr_samples {
        let b = &base_row[x0 * base_samples..x1 * base_samples];
        let c = &curr_row[x0 * curr_samples..x1 * curr_samples];
        return b.iter().zip(c).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0);
    }
    let mut best = 0u8;
    for x in x0..x1 {
        let b = &base_row[x * base_samples..];
        let c = &curr_row[x * curr_samples..];
        let pb = match base_samples {
            1 => [b[0], b[0], b[0], 255],
            2 => [b[0], b[0], b[0], b[1]],
            3 => [b[0], b[1], b[2], 255],
            _ => [b[0], b[1], b[2], b[3]],
        };
        let pc = match curr_samples {
            1 => [c[0], c[0], c[0], 255],
            2 => [c[0], c[0], c[0], c[1]],
            3 => [c[0], c[1], c[2], 255],
            _ => [c[0], c[1], c[2], c[3]],
        };
        for ch in 0..4 {
            best = best.max(pb[ch].abs_diff(pc[ch]));
        }
    }
    best
}

fn region_crops<'a>(
    env: Env<'a>,
    baseline: &[u8],
    current: &[u8],
    options: &RegionOptions,
) -> Result<Regions<'a>, Atom> {
    let base_dims = decode::dimensions(baseline)?;
    let curr_dims = decode::dimensions(current)?;
    if base_dims != curr_dims {
        return Err(dimension_mismatch());
    }
    if baseline == current {
        decode::validate_png(baseline)?;
        return Ok(Regions {
            coverage: 0.0,
            regions: Vec::new(),
        });
    }

    // Streaming path: avoids allocating two full decoded RGBA images (~46+ MB on tall pages).
    if let (Some(mut b_rows), Some(mut c_rows)) =
        (decode::PngRows::open(baseline)?, decode::PngRows::open(current)?)
    {
        let (width, height) = b_rows.dimensions();
        if (width, height) != c_rows.dimensions() {
            return Err(dimension_mismatch());
        }
        let b_samples = b_rows.samples;
        let c_samples = c_rows.samples;

        let mut detector = regions::StreamingDetector::new(width, height, options.into());
        for _ in 0..height {
            let br = b_rows.next_row()?.ok_or_else(decode_error)?;
            let cr = c_rows.next_row()?.ok_or_else(decode_error)?;
            detector.add_row(br, b_samples, cr, c_samples);
        }
        b_rows.finish()?;
        c_rows.finish()?;
        let detection = detector.finish();

        if detection.regions.is_empty() {
            return Ok(Regions {
                coverage: detection.coverage,
                regions: Vec::new(),
            });
        }

        // Pass 2: extract only the small crop buffers (stopping at `max_y1`).
        let has_alpha = b_samples == 2 || b_samples == 4 || c_samples == 2 || c_samples == 4;
        let out_channels = if has_alpha { 4 } else { 3 };
        let color_type = if has_alpha { ColorType::Rgba8 } else { ColorType::Rgb8 };

        struct PendingCrop {
            raw_bounds: regions::Rect,
            padded: regions::Rect,
            changed_pixels: u64,
            max_delta: u8,
            base_buf: Vec<u8>,
            curr_buf: Vec<u8>,
        }

        let mut max_y1 = 0u32;
        let mut pending: Vec<PendingCrop> = detection
            .regions
            .iter()
            .map(|r| {
                let padded = r.bounds.padded(options.padding, width, height);
                max_y1 = max_y1.max(padded.y1);
                let bytes = padded.width() as usize * padded.height() as usize * out_channels;
                PendingCrop {
                    raw_bounds: r.bounds,
                    padded,
                    changed_pixels: r.changed_pixels,
                    max_delta: 0,
                    base_buf: vec![0u8; bytes],
                    curr_buf: vec![0u8; bytes],
                }
            })
            .collect();

        let mut b_rows = decode::PngRows::open(baseline)?.ok_or_else(decode_error)?;
        let mut c_rows = decode::PngRows::open(current)?.ok_or_else(decode_error)?;
        for y in 0..max_y1 {
            let br = b_rows.next_row()?.ok_or_else(decode_error)?;
            let cr = c_rows.next_row()?.ok_or_else(decode_error)?;
            for item in &mut pending {
                if y >= item.padded.y0 && y < item.padded.y1 {
                    let row_w = item.padded.width() as usize * out_channels;
                    let dst_off = (y - item.padded.y0) as usize * row_w;
                    let x0 = item.padded.x0 as usize;
                    let x1 = item.padded.x1 as usize;
                    copy_row_span(
                        br,
                        b_samples,
                        &mut item.base_buf[dst_off..dst_off + row_w],
                        out_channels,
                        x0,
                        x1,
                    );
                    copy_row_span(
                        cr,
                        c_samples,
                        &mut item.curr_buf[dst_off..dst_off + row_w],
                        out_channels,
                        x0,
                        x1,
                    );
                }
                if y >= item.raw_bounds.y0 && y < item.raw_bounds.y1 {
                    let d = row_span_max_delta(
                        br,
                        b_samples,
                        cr,
                        c_samples,
                        item.raw_bounds.x0 as usize,
                        item.raw_bounds.x1 as usize,
                    );
                    item.max_delta = item.max_delta.max(d);
                }
            }
        }

        let regions = pending
            .into_iter()
            .map(|item| {
                let w = item.padded.width();
                let h = item.padded.height();
                let scale = fit::enlarge_factor(w, h, options.enlarge_below, options.enlarge_to);
                let encode_buf = |buf: &[u8]| -> Result<Binary<'a>, Atom> {
                    if scale == 1 {
                        encode_png_raw(env, buf, w, h, color_type)
                    } else {
                        let enlarged = fit::enlarge_raw(buf, w, h, out_channels, scale);
                        encode_png_raw(env, &enlarged, w * scale, h * scale, color_type)
                    }
                };
                Ok(Crop {
                    x: item.padded.x0,
                    y: item.padded.y0,
                    width: w,
                    height: h,
                    changed_pixels: item.changed_pixels,
                    max_delta: item.max_delta,
                    scale,
                    baseline_png: encode_buf(&item.base_buf)?,
                    current_png: encode_buf(&item.curr_buf)?,
                })
            })
            .collect::<Result<_, Atom>>()?;

        return Ok(Regions {
            coverage: detection.coverage,
            regions,
        });
    }

    // Fallback for 16-bit / interlaced PNGs.
    let baseline = decode::rgba(baseline)?;
    let current = decode::rgba(current)?;
    let detection = regions::detect(&baseline, &current, &options.into())?;

    let (width, height) = baseline.dimensions();
    let regions = detection
        .regions
        .iter()
        .map(|region| {
            let bounds = region.bounds.padded(options.padding, width, height);
            let scale = fit::enlarge_factor(
                bounds.width(),
                bounds.height(),
                options.enlarge_below,
                options.enlarge_to,
            );
            let render = |image: &RgbaImage| match scale {
                1 => encode_png(env, &crop(image, &bounds)),
                _ => encode_png(env, &fit::enlarge(&crop(image, &bounds), scale)),
            };
            Ok(Crop {
                x: bounds.x0,
                y: bounds.y0,
                width: bounds.width(),
                height: bounds.height(),
                changed_pixels: region.changed_pixels,
                max_delta: regions::max_delta(&baseline, &current, &region.bounds),
                scale,
                baseline_png: render(&baseline)?,
                current_png: render(&current)?,
            })
        })
        .collect::<Result<_, Atom>>()?;

    Ok(Regions {
        coverage: detection.coverage,
        regions,
    })
}

#[derive(NifMap)]
struct ShiftRect {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

#[derive(NifMap)]
struct ShiftOptions {
    threshold: u8,
    max_shift: u32,
    min_explained: f64,
    region: Option<ShiftRect>,
}

impl From<&ShiftOptions> for shift::Options {
    fn from(options: &ShiftOptions) -> Self {
        shift::Options {
            threshold: options.threshold,
            max_shift: options.max_shift,
            min_explained: options.min_explained,
            region: options.region.as_ref().map(|r| regions::Rect {
                x0: r.x,
                y0: r.y,
                x1: r.x.saturating_add(r.width),
                y1: r.y.saturating_add(r.height),
            }),
        }
    }
}

#[derive(NifMap)]
struct ShiftResult {
    dx: i32,
    dy: i32,
    match_ratio: f64,
    explained: f64,
}

#[rustler::nif(schedule = "DirtyCpu")]
fn detect_shift_nif<'a>(
    env: Env<'a>,
    baseline: Binary,
    current: Binary,
    options: ShiftOptions,
) -> NifResult<Term<'a>> {
    reply(env, detect_shift(&baseline, &current, &options))
}

fn detect_shift(
    baseline: &[u8],
    current: &[u8],
    options: &ShiftOptions,
) -> Result<Option<ShiftResult>, Atom> {
    let base_dims = decode::dimensions(baseline)?;
    let curr_dims = decode::dimensions(current)?;
    if base_dims != curr_dims {
        return Err(dimension_mismatch());
    }
    if baseline == current {
        decode::validate_png(baseline)?;
        return Ok(None);
    }
    if options.max_shift == 0 {
        decode::validate_png(baseline)?;
        decode::validate_png(current)?;
        return Ok(None);
    }

    let opts: shift::Options = options.into();
    let found = match (decode::png(baseline)?, decode::png(current)?) {
        (DynamicImage::ImageRgb8(b), DynamicImage::ImageRgb8(c)) => {
            if b.dimensions() != c.dimensions() {
                return Err(dimension_mismatch());
            }
            let (w, h) = b.dimensions();
            shift::detect_raw(b.as_raw(), c.as_raw(), w, h, 3, &opts)
        }
        (b, c) => shift::detect(&b.into_rgba8(), &c.into_rgba8(), &opts)?,
    };

    Ok(found.map(|s| ShiftResult {
        dx: s.dx,
        dy: s.dy,
        match_ratio: s.match_ratio,
        explained: s.explained,
    }))
}

#[rustler::nif(schedule = "DirtyCpu")]
fn fit_nif<'a>(env: Env<'a>, png: Binary<'a>, max_edge: u32) -> NifResult<Term<'a>> {
    reply(env, fit(env, png, max_edge))
}

fn fit<'a>(env: Env<'a>, png: Binary<'a>, max_edge: u32) -> Result<Binary<'a>, Atom> {
    let (width, height) = decode::dimensions(&png)?;
    match fit::target_size(width, height, max_edge) {
        None => Ok(png),
        Some(size) => {
            if let Some(bytes) = fit::resize_png_streaming(&png, size)? {
                let mut binary = NewBinary::new(env, bytes.len());
                binary.as_mut_slice().copy_from_slice(&bytes);
                return Ok(binary.into());
            }
            encode_png(env, &fit::resize(&decode::png(&png)?, size))
        }
    }
}

rustler::init!("Elixir.SnappyImageDiff");
