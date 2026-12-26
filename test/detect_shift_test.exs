defmodule SnappyImageDiff.DetectShiftTest do
  use ExUnit.Case, async: true

  import SnappyImageDiff.PngHelpers

  test "detects a vertical shift down" do
    base =
      solid(200, 200, {255, 255, 255, 255})
      |> paint({20, 40, 120, 30}, {30, 41, 59, 255})
      |> paint({20, 90, 140, 20}, {79, 70, 229, 255})
      |> to_png()

    curr =
      solid(200, 200, {255, 255, 255, 255})
      |> paint({20, 50, 120, 30}, {30, 41, 59, 255})
      |> paint({20, 100, 140, 20}, {79, 70, 229, 255})
      |> to_png()

    assert {:ok, %{dx: 0, dy: 10, match_ratio: ratio, explained: explained}} =
             SnappyImageDiff.detect_shift(base, curr)

    assert ratio > 0.99
    assert explained > 0.99
  end

  test "detects a horizontal shift" do
    base =
      solid(200, 120, {255, 255, 255, 255})
      |> paint({30, 20, 60, 60}, {16, 185, 129, 255})
      |> to_png()

    curr =
      solid(200, 120, {255, 255, 255, 255})
      |> paint({18, 20, 60, 60}, {16, 185, 129, 255})
      |> to_png()

    assert {:ok, %{dx: -12, dy: 0, match_ratio: ratio}} =
             SnappyImageDiff.detect_shift(base, curr)

    assert ratio > 0.99
  end

  test "detects a partial-page shift below a fixed header" do
    base =
      solid(240, 240, {255, 255, 255, 255})
      |> paint({0, 0, 240, 32}, {15, 23, 42, 255})
      |> paint({20, 60, 180, 30}, {51, 65, 85, 255})
      |> paint({20, 110, 160, 30}, {79, 70, 229, 255})
      |> paint({20, 160, 140, 30}, {14, 165, 233, 255})
      |> to_png()

    curr =
      solid(240, 240, {255, 255, 255, 255})
      |> paint({0, 0, 240, 32}, {15, 23, 42, 255})
      |> paint({20, 74, 180, 30}, {51, 65, 85, 255})
      |> paint({20, 124, 160, 30}, {79, 70, 229, 255})
      |> paint({20, 174, 140, 30}, {14, 165, 233, 255})
      |> to_png()

    assert {:ok, %{dx: 0, dy: 14, match_ratio: ratio}} =
             SnappyImageDiff.detect_shift(base, curr)

    assert ratio > 0.90
  end

  test "detects shift within a specific region" do
    base =
      solid(200, 200, {255, 255, 255, 255})
      |> paint({10, 10, 40, 40}, {220, 38, 38, 255})
      |> paint({100, 100, 60, 30}, {37, 99, 235, 255})
      |> to_png()

    curr =
      solid(200, 200, {255, 255, 255, 255})
      |> paint({10, 10, 40, 40}, {22, 163, 74, 255})
      |> paint({100, 112, 60, 30}, {37, 99, 235, 255})
      |> to_png()

    assert {:ok, %{dx: 0, dy: 12}} =
             SnappyImageDiff.detect_shift(base, curr,
               region: %{x: 90, y: 90, width: 90, height: 70}
             )

    assert {:ok, nil} =
             SnappyImageDiff.detect_shift(base, curr,
               region: %{x: 0, y: 0, width: 60, height: 60}
             )
  end

  test "returns nil for colour-only changes" do
    base =
      solid(200, 200, {255, 255, 255, 255})
      |> paint({40, 40, 100, 40}, {220, 38, 38, 255})
      |> to_png()

    curr =
      solid(200, 200, {255, 255, 255, 255})
      |> paint({40, 40, 100, 40}, {37, 99, 235, 255})
      |> to_png()

    assert {:ok, nil} = SnappyImageDiff.detect_shift(base, curr)
  end

  test "returns nil for identical images and error on dimension mismatch" do
    png = solid(80, 80, {255, 255, 255, 255}) |> to_png()
    other = solid(80, 90, {255, 255, 255, 255}) |> to_png()

    assert {:ok, nil} = SnappyImageDiff.detect_shift(png, png)
    assert {:error, :dimension_mismatch} = SnappyImageDiff.detect_shift(png, other)
    assert {:error, :decode_error} = SnappyImageDiff.detect_shift("bad", png)
  end
end
