use std::array;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::LazyLock;

use image::RgbImage;

struct Tables {
    /// Squared error for each possible difference between two samples.
    squared_error: [f64; 256],
    /// Diff colour for each possible difference between two samples.
    colour: [u8; 256],
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    // Going through f32 matches image_compare's rounding, so scores stay
    // comparable with ones already stored.
    let similarity: [f32; 256] = array::from_fn(|d| 1. - d as f32 / 255.);
    Tables {
        squared_error: similarity.map(|s| (1. - s as f64).powi(2)),
        colour: similarity.map(|s| (s * 255.) as u8),
    }
});

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Baseline,
    Comparison,
    DimensionMismatch,
    Write,
}

/// Root-mean-squared similarity of two images, or `None` when every pixel is equal.
///
/// Scores and diff pixels are identical to `image_compare`'s `RootMeanSquared`, which
/// needs about 40 bytes of memory per pixel. This holds a few rows at a time instead.
/// When the images differ, the diff image is written to `output`, if given.
pub fn compare(before: &Path, after: &Path, output: Option<&Path>) -> Result<Option<f64>, Error> {
    // Fast path: if both files have identical raw bytes, we only need to validate
    // `before` once (half the decode time and half the peak memory).
    if files_equal(before, after) {
        validate_image(before).map_err(|_| Error::Baseline)?;
        return Ok(None);
    }

    let result = match (Rows::open(before), Rows::open(after)) {
        (Some(before), Some(after)) => compare_rows(before, after, output),
        _ => compare_whole(before, after, output),
    };

    if let (Err(_), Some(path)) = (&result, output) {
        let _ = fs::remove_file(path);
    }
    result
}

fn files_equal(a: &Path, b: &Path) -> bool {
    let Ok(mut fa) = File::open(a) else {
        return false;
    };
    let Ok(mut fb) = File::open(b) else {
        return false;
    };
    let (Ok(ma), Ok(mb)) = (fa.metadata(), fb.metadata()) else {
        return false;
    };
    if !ma.is_file() || !mb.is_file() || ma.len() != mb.len() {
        return false;
    }
    let mut ba = [0u8; 16 * 1024];
    let mut bb = [0u8; 16 * 1024];
    loop {
        let Ok(na) = read_full(&mut fa, &mut ba) else {
            return false;
        };
        let Ok(nb) = read_full(&mut fb, &mut bb) else {
            return false;
        };
        if na != nb || ba[..na] != bb[..nb] {
            return false;
        }
        if na == 0 {
            return true;
        }
    }
}

fn read_full(file: &mut File, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut total = 0;
    while total < buf.len() {
        match file.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

fn validate_image(path: &Path) -> Result<(), ()> {
    if let Some(mut rows) = Rows::open(path) {
        let (_, height) = rows.dimensions();
        for _ in 0..height {
            rows.next().ok_or(())?;
        }
        rows.end().ok_or(())?;
        Ok(())
    } else {
        open_whole(path).map(|_| ()).ok_or(())
    }
}

fn compare_rows(
    mut before: Rows,
    mut after: Rows,
    output: Option<&Path>,
) -> Result<Option<f64>, Error> {
    let (width, height) = before.dimensions();
    if (width, height) != after.dimensions() {
        return Err(Error::DimensionMismatch);
    }

    let mut comparison = Comparison::new(width, height, output);
    for _ in 0..height {
        let before_row = before.next().ok_or(Error::Baseline)?;
        let after_row = after.next().ok_or(Error::Comparison)?;
        comparison.add(before_row, after_row)?;
    }
    // Reading past the last row makes the decoder check the image data ended properly.
    before.end().ok_or(Error::Baseline)?;
    after.end().ok_or(Error::Comparison)?;
    comparison.finish()
}

fn compare_whole(before: &Path, after: &Path, output: Option<&Path>) -> Result<Option<f64>, Error> {
    let before = open_whole(before).ok_or(Error::Baseline)?;
    let after = open_whole(after).ok_or(Error::Comparison)?;
    if before.dimensions() != after.dimensions() {
        return Err(Error::DimensionMismatch);
    }

    let (width, height) = before.dimensions();
    let row_bytes = width as usize * 3;
    let mut comparison = Comparison::new(width, height, output);
    for (before_row, after_row) in before
        .chunks_exact(row_bytes)
        .zip(after.chunks_exact(row_bytes))
    {
        comparison.add((before_row, 3), (after_row, 3))?;
    }
    comparison.finish()
}

fn open_whole(path: &Path) -> Option<RgbImage> {
    image::open(path).ok().map(|image| image.into_rgb8())
}

/// A row of 8-bit samples and how many samples make up each pixel.
/// 1 = Gray, 2 = GrayAlpha, 3 = RGB, 4 = RGBA. Alpha is ignored.
type Row<'a> = (&'a [u8], usize);

/// Reads a PNG one row at a time.
struct Rows {
    reader: png::Reader<BufReader<File>>,
    samples: usize,
}

impl Rows {
    /// `None` for anything that can't be read top to bottom as 8-bit Gray, GrayAlpha,
    /// RGB, or RGBA, including files that don't exist or aren't PNGs.
    fn open(path: &Path) -> Option<Rows> {
        let mut decoder = png::Decoder::new(BufReader::new(File::open(path).ok()?));
        decoder.set_transformations(png::Transformations::EXPAND);
        let reader = decoder.read_info().ok()?;

        let samples = match reader.output_color_type() {
            (png::ColorType::Grayscale, png::BitDepth::Eight) => 1,
            (png::ColorType::GrayscaleAlpha, png::BitDepth::Eight) => 2,
            (png::ColorType::Rgb, png::BitDepth::Eight) => 3,
            (png::ColorType::Rgba, png::BitDepth::Eight) => 4,
            _ => return None,
        };
        if reader.info().interlaced || reader.info().is_animated() {
            return None;
        }
        Some(Rows { reader, samples })
    }

    fn dimensions(&self) -> (u32, u32) {
        self.reader.info().size()
    }

    fn next(&mut self) -> Option<Row<'_>> {
        let row = self.reader.next_row().ok()??;
        Some((row.data(), self.samples))
    }

    fn end(&mut self) -> Option<()> {
        self.reader.next_row().ok()?.is_none().then_some(())
    }
}

struct Comparison<'a> {
    width: u32,
    height: u32,
    sums: [f64; 3],
    equal_rows: u32,
    diff_row: Vec<u8>,
    equal_row: Vec<u8>,
    output: Option<&'a Path>,
    writer: Option<png::StreamWriter<'static, BufWriter<File>>>,
}

impl<'a> Comparison<'a> {
    fn new(width: u32, height: u32, output: Option<&'a Path>) -> Self {
        let row_len = if output.is_some() {
            width as usize * 3
        } else {
            0
        };
        Comparison {
            width,
            height,
            sums: [0.; 3],
            equal_rows: 0,
            diff_row: vec![0; row_len],
            equal_row: Vec::new(),
            output,
            writer: None,
        }
    }

    fn add(
        &mut self,
        (before, before_samples): Row,
        (after, after_samples): Row,
    ) -> Result<(), Error> {
        // Fast path: identical raw rows have zero delta on every channel.
        // Adding 0.0 to a non-negative f64 sum is a bit-exact no-op in IEEE-754.
        if before_samples == after_samples && before == after {
            return self.write_equal_row();
        }

        let tables = &*TABLES;
        let differs = if self.output.is_some() {
            Self::diff_row_with_output(
                before,
                before_samples,
                after,
                after_samples,
                &mut self.sums,
                &mut self.diff_row,
                tables,
            )
        } else {
            Self::diff_row_score_only(
                before,
                before_samples,
                after,
                after_samples,
                &mut self.sums,
                tables,
            )
        };

        let Some(path) = self.output else {
            return Ok(());
        };
        if !differs {
            return self.write_equal_row();
        }
        if self.writer.is_none() {
            self.writer = Some(self.start_output(path).ok_or(Error::Write)?);
        }
        match &mut self.writer {
            Some(writer) => writer.write_all(&self.diff_row).map_err(|_| Error::Write),
            None => Ok(()),
        }
    }

    #[inline]
    fn write_equal_row(&mut self) -> Result<(), Error> {
        if self.output.is_none() {
            return Ok(());
        }
        match &mut self.writer {
            Some(writer) => writer.write_all(&self.equal_row).map_err(|_| Error::Write),
            None => {
                self.equal_rows += 1;
                Ok(())
            }
        }
    }

    fn diff_row_score_only(
        before: &[u8],
        before_samples: usize,
        after: &[u8],
        after_samples: usize,
        sums: &mut [f64; 3],
        tables: &Tables,
    ) -> bool {
        let mut differs = false;
        let sq = &tables.squared_error;

        match (before_samples, after_samples) {
            (3, 3) => {
                // Process in 24-byte (8-pixel) blocks to skip unchanged spans via memcmp.
                let mut b_chunks = before.chunks_exact(24);
                let mut a_chunks = after.chunks_exact(24);
                for (bc, ac) in (&mut b_chunks).zip(&mut a_chunks) {
                    if bc == ac {
                        continue;
                    }
                    for (bp, ap) in bc.as_chunks::<3>().0.iter().zip(ac.as_chunks::<3>().0) {
                        for c in 0..3 {
                            let d = bp[c].abs_diff(ap[c]);
                            if d != 0 {
                                differs = true;
                                sums[c] += sq[d as usize];
                            }
                        }
                    }
                }
                for (bp, ap) in b_chunks
                    .remainder()
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(a_chunks.remainder().as_chunks::<3>().0)
                {
                    for c in 0..3 {
                        let d = bp[c].abs_diff(ap[c]);
                        if d != 0 {
                            differs = true;
                            sums[c] += sq[d as usize];
                        }
                    }
                }
            }
            (4, 4) => {
                let mut b_chunks = before.chunks_exact(32);
                let mut a_chunks = after.chunks_exact(32);
                for (bc, ac) in (&mut b_chunks).zip(&mut a_chunks) {
                    if bc == ac {
                        continue;
                    }
                    for (bp, ap) in bc.as_chunks::<4>().0.iter().zip(ac.as_chunks::<4>().0) {
                        for c in 0..3 {
                            let d = bp[c].abs_diff(ap[c]);
                            if d != 0 {
                                differs = true;
                                sums[c] += sq[d as usize];
                            }
                        }
                    }
                }
                for (bp, ap) in b_chunks
                    .remainder()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(a_chunks.remainder().as_chunks::<4>().0)
                {
                    for c in 0..3 {
                        let d = bp[c].abs_diff(ap[c]);
                        if d != 0 {
                            differs = true;
                            sums[c] += sq[d as usize];
                        }
                    }
                }
            }
            _ => {
                for (bp, ap) in before
                    .chunks_exact(before_samples)
                    .zip(after.chunks_exact(after_samples))
                {
                    let br = pixel_rgb(bp, before_samples);
                    let ar = pixel_rgb(ap, after_samples);
                    for c in 0..3 {
                        let d = br[c].abs_diff(ar[c]);
                        if d != 0 {
                            differs = true;
                            sums[c] += sq[d as usize];
                        }
                    }
                }
            }
        }
        differs
    }

    fn diff_row_with_output(
        before: &[u8],
        before_samples: usize,
        after: &[u8],
        after_samples: usize,
        sums: &mut [f64; 3],
        diff_row: &mut [u8],
        tables: &Tables,
    ) -> bool {
        let mut differs = false;
        let sq = &tables.squared_error;
        let colour = &tables.colour;
        let eq_val = colour[0];

        match (before_samples, after_samples) {
            (3, 3) => {
                let mut b_chunks = before.chunks_exact(24);
                let mut a_chunks = after.chunks_exact(24);
                let mut d_chunks = diff_row.chunks_exact_mut(24);
                for ((bc, ac), dc) in (&mut b_chunks).zip(&mut a_chunks).zip(&mut d_chunks) {
                    if bc == ac {
                        dc.fill(eq_val);
                        continue;
                    }
                    for ((bp, ap), dp) in bc
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .zip(ac.as_chunks::<3>().0)
                        .zip(dc.as_chunks_mut::<3>().0)
                    {
                        for c in 0..3 {
                            let d = bp[c].abs_diff(ap[c]);
                            if d != 0 {
                                differs = true;
                                sums[c] += sq[d as usize];
                                dp[c] = colour[d as usize];
                            } else {
                                dp[c] = eq_val;
                            }
                        }
                    }
                }
                for ((bp, ap), dp) in b_chunks
                    .remainder()
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(a_chunks.remainder().as_chunks::<3>().0)
                    .zip(d_chunks.into_remainder().as_chunks_mut::<3>().0)
                {
                    for c in 0..3 {
                        let d = bp[c].abs_diff(ap[c]);
                        if d != 0 {
                            differs = true;
                            sums[c] += sq[d as usize];
                            dp[c] = colour[d as usize];
                        } else {
                            dp[c] = eq_val;
                        }
                    }
                }
            }
            (4, 4) => {
                let mut b_chunks = before.chunks_exact(32);
                let mut a_chunks = after.chunks_exact(32);
                let mut d_chunks = diff_row.chunks_exact_mut(24);
                for ((bc, ac), dc) in (&mut b_chunks).zip(&mut a_chunks).zip(&mut d_chunks) {
                    if bc == ac {
                        dc.fill(eq_val);
                        continue;
                    }
                    for ((bp, ap), dp) in bc
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(ac.as_chunks::<4>().0)
                        .zip(dc.as_chunks_mut::<3>().0)
                    {
                        for c in 0..3 {
                            let d = bp[c].abs_diff(ap[c]);
                            if d != 0 {
                                differs = true;
                                sums[c] += sq[d as usize];
                                dp[c] = colour[d as usize];
                            } else {
                                dp[c] = eq_val;
                            }
                        }
                    }
                }
                for ((bp, ap), dp) in b_chunks
                    .remainder()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(a_chunks.remainder().as_chunks::<4>().0)
                    .zip(d_chunks.into_remainder().as_chunks_mut::<3>().0)
                {
                    for c in 0..3 {
                        let d = bp[c].abs_diff(ap[c]);
                        if d != 0 {
                            differs = true;
                            sums[c] += sq[d as usize];
                            dp[c] = colour[d as usize];
                        } else {
                            dp[c] = eq_val;
                        }
                    }
                }
            }
            _ => {
                for ((bp, ap), dp) in before
                    .chunks_exact(before_samples)
                    .zip(after.chunks_exact(after_samples))
                    .zip(diff_row.as_chunks_mut::<3>().0)
                {
                    let br = pixel_rgb(bp, before_samples);
                    let ar = pixel_rgb(ap, after_samples);
                    for c in 0..3 {
                        let d = br[c].abs_diff(ar[c]);
                        if d != 0 {
                            differs = true;
                            sums[c] += sq[d as usize];
                            dp[c] = colour[d as usize];
                        } else {
                            dp[c] = eq_val;
                        }
                    }
                }
            }
        }
        differs
    }

    /// Matching images leave no file behind, so nothing is written until the first
    /// difference. The equal rows before it are filled in here.
    fn start_output(&mut self, path: &Path) -> Option<png::StreamWriter<'static, BufWriter<File>>> {
        let file = BufWriter::new(File::create(path).ok()?);
        let mut encoder = png::Encoder::new(file, self.width, self.height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        encoder.set_filter(png::Filter::Up);

        let mut writer = encoder.write_header().ok()?.into_stream_writer().ok()?;
        self.equal_row = vec![TABLES.colour[0]; self.diff_row.len()];
        for _ in 0..self.equal_rows {
            writer.write_all(&self.equal_row).ok()?;
        }
        Some(writer)
    }

    fn finish(self) -> Result<Option<f64>, Error> {
        if let Some(writer) = self.writer {
            writer.finish().map_err(|_| Error::Write)?;
        }
        if self.sums == [0.; 3] {
            return Ok(None);
        }

        let pixels = self.width as f64 * self.height as f64;
        let score = self
            .sums
            .iter()
            .map(|sum| 1. - (sum / pixels).sqrt())
            .fold(1., f64::min);
        Ok(Some(score))
    }
}

#[inline]
fn pixel_rgb(px: &[u8], samples: usize) -> [u8; 3] {
    match samples {
        1 | 2 => [px[0], px[0], px[0]],
        _ => [px[0], px[1], px[2]],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, ImageBuffer, Rgb, Rgba};
    use image_compare::Algorithm;
    use std::path::PathBuf;

    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Dir {
            let dir =
                std::env::temp_dir().join(format!("snappy-compare-{}-{name}", std::process::id()));
            fs::create_dir_all(&dir).unwrap();
            Dir(dir)
        }

        fn save(&self, name: &str, image: impl Into<DynamicImage>) -> PathBuf {
            let path = self.0.join(name);
            image.into().save(&path).unwrap();
            path
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn noise(seed: u64, max: u64) -> impl FnMut() -> u8 {
        let mut state = seed | 1;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % max) as u8
        }
    }

    fn assert_matches_image_compare(before: &Path, after: &Path, output: &Path) {
        let old = image_compare::rgb_similarity_structure(
            &Algorithm::RootMeanSquared,
            &open_whole(before).unwrap(),
            &open_whole(after).unwrap(),
        )
        .unwrap();

        let score = compare(before, after, Some(output)).unwrap().unwrap();
        assert_eq!(score.to_bits(), old.score.to_bits());
        assert_eq!(compare(before, after, None), Ok(Some(score)));
        assert!(open_whole(output).unwrap() == old.image.to_color_map().into_rgb8());
    }

    #[test]
    fn agrees_with_image_compare_on_rgb_and_rgba() {
        let dir = Dir::new("oracle");
        for i in 0..60u32 {
            let (width, height) = (1 + i * 7 % 200, 1 + i * 13 % 150);
            let max = [2, 6, 40, 256][i as usize % 4];
            let mut next = noise(i as u64 * 7919 + 3, max);
            let before = RgbImage::from_fn(width, height, |_, _| Rgb(array::from_fn(|_| next())));
            let mut after =
                ImageBuffer::from_fn(width, height, |_, _| Rgba(array::from_fn(|_| next())));
            after.put_pixel(0, 0, Rgba([before[(0, 0)][0] ^ 1, 0, 0, 9]));

            let before = dir.save("before.png", before);
            let after = dir.save("after.png", after);
            assert_matches_image_compare(&before, &after, &dir.0.join("out.png"));
        }
    }

    #[test]
    fn agrees_when_only_the_last_row_differs() {
        let dir = Dir::new("last-row");
        let image = RgbImage::from_pixel(30, 20, Rgb([10, 20, 30]));
        let mut changed = image.clone();
        changed.put_pixel(29, 19, Rgb([10, 25, 30]));

        let before = dir.save("before.png", image);
        let after = dir.save("after.png", changed);
        assert_matches_image_compare(&before, &after, &dir.0.join("out.png"));
    }

    #[test]
    fn agrees_on_images_that_are_read_whole() {
        let dir = Dir::new("whole");
        let mut next = noise(5, 256);
        let grey = image::GrayImage::from_fn(40, 30, |_, _| image::Luma([next()]));
        let deep = ImageBuffer::<Rgb<u16>, Vec<u16>>::from_fn(40, 30, |x, y| {
            Rgb([(x * 1500) as u16, (y * 2000) as u16, 40_000])
        });

        let before = dir.save("before.png", grey);
        let after = dir.save("after.png", deep);
        assert!(Rows::open(&before).is_some());
        assert!(Rows::open(&after).is_none());
        assert_matches_image_compare(&before, &after, &dir.0.join("out.png"));
    }

    #[test]
    fn equal_images_leave_no_output() {
        let dir = Dir::new("equal");
        let path = dir.save("a.png", RgbImage::from_pixel(8, 8, Rgb([1, 2, 3])));
        let output = dir.0.join("out.png");
        assert_eq!(compare(&path, &path, Some(&output)), Ok(None));
        assert!(!output.exists());
    }

    #[test]
    fn a_truncated_image_is_an_error_and_leaves_no_output() {
        let dir = Dir::new("truncated");
        let mut next = noise(11, 256);
        let mut image = || RgbImage::from_fn(200, 200, |_, _| Rgb(array::from_fn(|_| next())));
        let good = dir.save("good.png", image());
        let bad = dir.save("bad.png", image());
        let bytes = fs::read(&bad).unwrap();
        fs::write(&bad, &bytes[..bytes.len() / 2]).unwrap();

        let output = dir.0.join("out.png");
        assert_eq!(compare(&bad, &good, Some(&output)), Err(Error::Baseline));
        assert_eq!(compare(&good, &bad, Some(&output)), Err(Error::Comparison));
        assert!(!output.exists());
    }

    #[test]
    fn reports_missing_files_and_mismatched_sizes() {
        let dir = Dir::new("errors");
        let small = dir.save("small.png", RgbImage::new(4, 4));
        let large = dir.save("large.png", RgbImage::new(4, 5));
        let missing = dir.0.join("missing.png");
        assert_eq!(compare(&missing, &small, None), Err(Error::Baseline));
        assert_eq!(compare(&small, &missing, None), Err(Error::Comparison));
        assert_eq!(compare(&small, &large, None), Err(Error::DimensionMismatch));
    }
}
