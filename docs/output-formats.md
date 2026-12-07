# Output formats

One OCR pass can produce all three formats. Coordinates are in pixels of the source image.

## ALTO XML

MicroTuzka writes ALTO 4.4 with the same two profiles as TuzkaOCR: `ndk` (default), aimed
at the Czech NDK ingest profile, and `basic`. The structure, identifiers, margins, page
number and provenance follow the same conventions as TuzkaOCR; see
[TuzkaOCR: ALTO XML](https://moravianlibrary.github.io/TuzkaOCR/output-formats/#alto-xml).

What is different in MicroTuzka:

- Provenance names MicroTuzka and its own model files (`dec-crayon-v1.onnx`,
  `rec-chalk-v1.onnx`).
- When the page is resized for layout analysis, a `preOperation` step records the scale
  factor.
- Word boxes are fitted to each word's ink, with about one pixel of padding.
- The language is the configured tag (default `ces`); it is not detected.
- There is no page rotation, no line roles, no character-level confidence and no
  alternative readings.
- `FONTSTYLE` is omitted, because there is no font-style classifier and ALTO has no
  "unknown" value.
- Lines carry rectangles only; polygons and baselines are in the PAGE XML.

For NDK ingest set the agency, and set the DPI or page width when your images record no
resolution; see [Configuration](configuration.md#alto-output). Output is checked against
the ALTO 4.4 schema and the NDK profile: with those set, the only remaining findings are
the missing `FONTSTYLE`.

## Plain text

UTF-8 text in reading order, one detected line per line, with a blank line between text
blocks. Printed hyphens and line breaks are kept. An empty page gives an empty line.

## PAGE XML

[PAGE](https://github.com/PRImA-Research-Lab/PAGE-XML) in the 2019-07-15 schema, with the
same structure as TuzkaOCR's; see
[TuzkaOCR: PAGE XML](https://moravianlibrary.github.io/TuzkaOCR/output-formats/#page-xml).
Unlike ALTO, it keeps the detected line geometry: each `TextLine` carries its polygon and
baseline. Words carry a rectangle, and lines and words a 0–1 confidence in `TextEquiv/@conf`.

What is different in MicroTuzka:

- `Creator` is `MicroTuzka <version>`, and the `layout` and `recognition` metadata items name
  MicroTuzka's model files.
- Every region has the type `paragraph`, and lines carry no `structure` tag, because there
  are no line roles.
- `primaryLanguage` comes from the configured language tag (default `ces`, written as
  `Czech`); it is not detected. Czech, German, English, Slovak, Polish and Latin are
  recognised; for any other tag the attribute is left out.

As in TuzkaOCR, PAGE XML is not part of `fmt=multi`. The DPI, agency and ALTO profile
settings do not affect it.
