defmodule SnappyImageDiff.PngHelpers do
  @moduledoc false

  def dimensions(
        <<137, 80, 78, 71, 13, 10, 26, 10, _::32, "IHDR", width::32, height::32, _::binary>>
      ),
      do: {width, height}

  @doc "A PNG header claiming the given dimensions, with no pixel data."
  def header_only(width, height) do
    ihdr = <<width::32, height::32, 8, 6, 0, 0, 0>>

    <<137, 80, 78, 71, 13, 10, 26, 10>> <>
      chunk("IHDR", ihdr) <> chunk("IEND", <<>>)
  end

  def solid(width, height, {r, g, b, a}) do
    %{width: width, height: height, bg: {r, g, b, a}, rects: []}
  end

  def paint(%{rects: rects} = img, {x0, y0, w, h}, {r, g, b, a}) do
    %{img | rects: rects ++ [{{x0, y0, x0 + w, y0 + h}, {r, g, b, a}}]}
  end

  def to_png(%{width: width, height: height, bg: bg, rects: rects}) do
    rows =
      for y <- 0..(height - 1) do
        pixels =
          for x <- 0..(width - 1), into: <<>> do
            {r, g, b, a} =
              Enum.reduce(rects, bg, fn {{x0, y0, x1, y1}, color}, acc ->
                if x >= x0 and x < x1 and y >= y0 and y < y1, do: color, else: acc
              end)

            <<r, g, b, a>>
          end

        <<0, pixels::binary>>
      end

    ihdr = <<width::32, height::32, 8, 6, 0, 0, 0>>
    idat = :zlib.compress(IO.iodata_to_binary(rows))

    <<137, 80, 78, 71, 13, 10, 26, 10>> <>
      chunk("IHDR", ihdr) <> chunk("IDAT", idat) <> chunk("IEND", <<>>)
  end

  defp chunk(type, data) do
    <<byte_size(data)::32, type::binary, data::binary, :erlang.crc32(type <> data)::32>>
  end
end
