# SnappyImageDiff

Elixir wrapper for [image-compare](https://github.com/ChrisRega/image-compare).

## Installation

```elixir
def deps do
  [
    {:snappy_image_diff, "~> 0.6.0"}
  ]
end
```

Precompiled NIFs are downloaded for common targets. Set `FORCE_COMPILE=1` to build
from source, which needs a Rust toolchain and `{:rustler, ">= 0.0.0", optional: true}` in your deps.

## Usage

Compare two PNG files, writing any diff image next to the first:

```elixir
SnappyImageDiff.diff("before.png", "after.png")
#=> {:error, :different, 0.98, "before-diff.png"}

SnappyImageDiff.score("before.png", "after.png")
#=> {:error, :different, 0.98}
```

Find changed regions in two PNG binaries and crop them from both images:

```elixir
{:ok, %{coverage: coverage, regions: regions}} =
  SnappyImageDiff.region_crops(baseline_png, current_png)
```

Each region reports `changed_pixels` and `max_delta`, the largest per-channel
difference (0-255). Pass `enlarge_below: 128` to enlarge crops whose long edge is
shorter than 128px with nearest-neighbour, so small changes stay legible; each
region's `scale` says by how much.

Estimate how far content moved between two PNG binaries:

```elixir
{:ok, %{dx: dx, dy: dy}} = SnappyImageDiff.detect_shift(baseline_png, current_png)
```

A positive `dy` means content moved down. The result is `{:ok, nil}` when the images
are identical or no shift explains the change. Pass `region: %{x: x, y: y, width: w, height: h}`
to check a single region.

Downscale a PNG binary so its long edge fits a limit:

```elixir
{:ok, png} = SnappyImageDiff.fit(png, 1568)
```

See the docs for options and return values.

## Publishing

Bump `@version` in `mix.exs` and merge to `main`. If that version has no tag yet, CI
builds the NIFs, creates the tag and GitHub release, and publishes to Hex.

After a version bump, refresh the local checksum file so that `mix test` can use the
precompiled NIF:

`FORCE_COMPILE=1 mix rustler_precompiled.download SnappyImageDiff --only-local`

## License

SnappyImageDiff is released under the MIT License. See the LICENSE file for further
details.
