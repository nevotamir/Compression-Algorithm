# Compression Algorithm: project context

Course bonus project for HUJI *Elements of Information Theory* (2026-27).
Goal: the smallest possible compressed output on the four course sample files.

## Task
- Lossless compressor for arbitrary byte files, written in Python.
- `src/encode.py` must define `encode(data: bytes) -> bytes`.
- `src/decode.py` must define `decode(encoded: bytes) -> bytes`.
- `decode(encode(x)) == x` for every input of length 0 to 2^20 bytes (1 MiB), including empty input.
- The decoder runs in a fresh process and gets only the encoded bytes. No shared state, no side files.
- Helper modules are allowed if `encode.py` / `decode.py` import them (they must ship in the zip).

## Limits and scoring
- Speed: encoding plus decoding a 66 KB file must take at most 5 s on a modern laptop.
- Score: `len(encode(data))` in bytes on `Samp1.bin`..`Samp4.bin` (from the course Moodle). Smaller is better.
- Sample files go in `data/` (git-ignored); they are not in the repo yet.

## Submission
- `project.zip` with `encode.py`, `decode.py` and `lengths.txt` at the top level (plus any helper modules).
- `lengths.txt`: compressed lengths of Samp1..Samp4 as `a,b,c,d`, no spaces.
- Groups of up to 3. AI tools are allowed, but the team must be able to explain the algorithm.
- Deadline: **2026-12-21 23:59**, no extensions. Top teams present for 8-9 minutes.

## Open questions
- Whether third-party libraries (numpy, zstandard, ...) or stdlib `lzma`/`zlib`/`bz2` are allowed is not stated. Until confirmed, keep `encode.py`/`decode.py` pure stdlib and do not rely on built-in compressors for the final submission.

## Coding conventions
- Follow [coding_conventions.md](coding_conventions.md): every `.py` file starts from the header template there (docstring with Author / Date / Description, then `Imports` / `Constants` / `Classes` / `Functions` banners).

## Architecture (src/)
- `encode.py`: strips the course .mat header if it matches `mat_template` (stores only the ~5 differing timestamp bytes), `analysis.choose_plan` picks a plan for the body, `factory.pack` writes it into the header (1 byte if it is a preset), raw fallback if not smaller.
- `decode.py`: `factory.unpack` rebuilds the plan from the header (preset number, or codec/transform ids + params), undoes it and puts the .mat header back.
- `presets.py`: the plan per data kind (text / words / image / jpeg) and the preset list (append only: it is part of the format).
- `mat_template.py`: built-in 192-byte .mat header template (length fields filled from the input size).
- `analysis.py`: preprocessing. Detects the .mat wrapper, then text / 16-bit words / 8-bit image (width) / JPEG (TIFF with JPEG tiles -> JpegCodec) / binary, and returns candidate plans; several candidates are compared on a 4 KB probe (run with 2^18-slot CM tables, which is about twice as fast and ranks them the same).
- `factory.py`: `Plan` (transforms + codec), registries `CODECS`/`TRANSFORMS`, container format.
- `codec_base.py`: `Codec` and `Transform` interfaces. New codec/transform = subclass, new id, register in `factory.py`.
- `cm_codec.py`: bitwise context-mixing coder; contexts are lists of atoms (ORDER, BYTE, POS, WORD, GRAD, AVG, MATCH, QBYTE, MEAN, TICK, EXTRAP, GRADQ; (WORD, 1) = the current word together with the word before it; TICK = drift of big-endian 16-bit values around a clock grid of period P, found by `analysis._clock_period`, used by `presets.tree_tick_plan2` on Samp2; EXTRAP = coarse linear extrapolation 2*b[d]-b[2d], GRADQ = coarse W+N-NW, both used by `presets.image_plan4` on Samp4) chosen per file, optional APM/SSE stage (`apm` = rate | order << 4), per-plan counter schedule (`counter_rate` = (slope, base) in tenths: the n-th update moves a slot by 1/(slope*n+base)). The model runs in a kernel generated per context list (`build_kernel`: loops unrolled, hashing + range coder inlined, compiled with exec at run time); `tests/test_cm_kernel.py` checks it is bit-identical to the plain reference loop. About 0.2 s per context per direction on 64 KB, so plans use <= 5 contexts, 6 for English text, where the trees per previous byte make each one cheaper (time budget agreed with Nevo: <= 3.5 s per sample encode+decode in the cloud; worst is Samp1 ~3.4 s on 3.13). Samp2 and Samp4 are within ~0.3% of what more contexts can give (checked 12/2026: extra contexts, zero-run and zero-mask atoms, counter and mixer settings all move them by < 0.3%), and the Samp3 coefficients are coded below their static per-position entropy, so further gains there need a different kind of model, not more contexts.
- `tree_cm.py` (codec 3, used for text and 16-bit words): context mixing over a Huffman tree built from the input's byte counts (~5.3 binary decisions per byte on Samp1 instead of 8, so ~35% less work per context). Contexts reuse cm_codec atoms; each is DIRECT (adaptive counter), INDIRECT (8-bit history -> adaptive probability) or BOTH (`context_modes`, 2 bits per context). Direct match model (expected byte's code bits, confidence per match length), mixer = weight set by (node, match state) + optional set by previous byte (`previous_byte_mixer`), mixer update skipped for well-predicted bits (`skip_threshold`), optional 2 APMs, code lengths coded in the payload. Optional primer (`primer.py`, made-up wiki-style English / 2006 Wikipedia XML pages, up to ~57 KB) trains the model before coding; the analyzer uses it for English text. `primer` param = PRIMERS index | PRIMER_FAST (16): fast primer trains only the context tables (no mixing/coding, ~2x faster per byte) except its last PRIMER_TAIL = 4 KB. `tests/test_tree_cm.py`. `TreeContextMixCodec2` (codec 7, not used by the analyzer: ~12% slower for 176 bytes on Samp1): the same model with one Huffman tree per previous byte (`context_trees`): bytes that follow the previous byte at least `pair_minimum` times in the primer get their own place (weight `pair_weight` x count + order-0 weight), all other bytes share one order-0-shaped subtree; mixer weight sets are chosen by the most likely byte under a node and its distance. ~4.4 decisions per byte on Samp1 instead of 5.3 at the same size, which pays for a sixth context, the word pair (`presets.tree_text_plan2`). Giving every byte a place by its primer count needs fewer decisions still but costs ~100 bytes (rarely visited deep nodes predict badly).
- `jpeg_codec.py` (codec 2): lossless JPEG recompression. Cuts baseline JPEG scans out (`jpeg_format.py`: parse, Huffman decode/encode, verified bit-exact, truncated scans keep leftover bits), codes DCT coefficients with `jpeg_model.py` (CM with neighbour-block contexts and Lepton-style edge/DC prediction, extrapolating the two pixel rows on each side of the block border), and the remaining bytes with an inner ContextMixCodec. `JpegCodec2` (codec 4) = same container with coefficient model version 2 (extra (position, non-zero count) context for magnitudes, neighbour-sign contexts for interior signs); `JpegCodec3` (5) = model version 3; `JpegCodec3Counts` (6) = plus the TIFF byte-count table coded as numbers. `JpegCodec4` (codec 8, the one the analyzer uses) also leaves out what the rest of the file determines: the Huffman tables of a complete scan when they are exactly libjpeg's optimized tables for its symbol counts (`jpeg_format.optimal_table`; they are zeroed in the remaining bytes and recomputed from the decoded coefficients; true for the complete tile of Samp3, not for the truncated one), and quantization tables that are the JPEG standard's tables scaled to a quality 1..100 (`pack_quant_tables`: stored as the quality). Both are checked at encode time by running the decoder's steps, and skipped if they do not reproduce the bytes.
- `tiff_transform.py` (transform 3): TIFF tile/strip offsets -> offset - previous offset - previous count (zeros for contiguous tiles).
- `transforms.py`: Delta(stride), LaneSplit(width). `rangecoder.py`: binary arithmetic coder. `bitio.py`: varints.
- Code must stay Python 3.8 compatible and stdlib only.
- Tests: `uv run python -m unittest discover -s tests`. Sizes and times: `uv run python scripts/report_sizes.py [--lengths]`.
- Space saved per sample (original, compressed, bytes and % saved, total): `uv run python tests/test_compression.py`. Also runs in the unittest suite and fails if a sample does not round-trip or grows.
- Timing profile per sample and per stage (analyze, plan probes, transforms, codec, pack): `uv run python tests/test_timings.py [--fine] [--repeat N] [--cprofile]`. Also runs in the unittest suite and fails if any sample's encode+decode reaches 5 s.
- General-file benchmark: `uv run python scripts/make_corpus.py [--download] [--silesia]` fills `data/corpus/` (generated edge cases and file types, files from the Python install, damaged samples; `--download` adds Canterbury/Calgary/artificial/large, cut to 1 MiB plus 64 KB slices). Then `uv run python scripts/benchmark.py [--max-size N] [--filter T] [--samples] [--csv F] [--md F]`: fresh process per encode/decode with timeout, size/bpb/times/round trip, zlib/bz2/lzma sizes as reference only, flags crashes, mismatches, SLOW (>5 s at <=66 KB) and GREW. `tests/test_general_files.py` runs the generated set at 1/64 scale.
- Augmented dataset (`tests/augment_dataset.py`): ~350 seeded variants of the samples (slices 0 B..1 MiB, re-wrapped .mat headers, truncations, shifts, bit flips, noise, image crops/flips, a standalone JPEG cut from Samp3 plus corrupted scans, concatenations, 1 MiB repeats, random data). Benchmark: `uv run python scripts/augment_bench.py [--no-large] [--group G] [--match S] [--csv F] [--dump DIR] [--list]`: encode and decode each run in their own process; flags ROUNDTRIP, SLOW (limit 5 s up to 66 KB, scaled by size above), HANG, GREW. Full run ~20 min; `--no-large` ~8 min. `tests/test_augmented.py` round-trips the items <= 4 KB in the unittest suite.
- Runtime variation over repeated runs (min/median/mean/max/stdev per sample, worst run vs 5 s): `uv run python scripts/runtime_loop.py [-n N] [--fresh] [--runs] [--csv F]`. `--fresh` runs each encode and decode in a new process, like the grader.

## Dev setup
- Python 3.12 managed by [uv](https://docs.astral.sh/uv/): `uv sync`, then `uv run python ...`.
- Full requirements: course PDF `compression_project_guidelines.pdf` (not in repo).
