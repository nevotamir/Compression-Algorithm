# Coding conventions

Conventions for all Python code in this repository. Section 1 is the team's
required file template. Everything after it is a **suggestion** added when this
document was written; adopt, change or drop those as the team decides.

## 1. File header template (required)

Every `.py` file starts from this template, copied exactly:

```python
"""
Author: Nevo Tamir & other contributers in the future
Date:   30/09/2026

Description: 
"""

# ---- Imports ---- #


# ---- Constants ---- #


# ---- Classes ---- #


# ---- Functions ---- #
```

How to fill it in:

- **Module docstring.** The file opens with a triple-quoted docstring holding
  three fields, in this order:
  - `Author:` who wrote the file. Add your name when you make a substantial
    contribution.
  - `Date:` in `DD/MM/YYYY` format, aligned with the `Author:` value.
  - `Description:` what the module does and why it exists, in one or more
    lines. Leave a blank line between `Date:` and `Description:`.
- **Section banners.** After the docstring come four banners, always in this
  order and written exactly as `# ---- <Name> ---- #`:
  1. `Imports`: every `import` statement.
  2. `Constants`: module-level constants.
  3. `Classes`: class definitions.
  4. `Functions`: module-level functions.
- Code goes under the banner it belongs to. Keep a banner even if its section
  is empty, so every file has the same shape.

## 2. Suggested conventions

These are proposals, not yet agreed by the team.

### Environment and dependencies

- **Standard library only** in anything `encode.py` or `decode.py` imports.
  The grading machine is unknown, so avoid any dependency that might not be
  installed there (numpy, numba and the like).
- **Never call an existing compression library or algorithm** (`zlib`,
  `lzma`, `bz2`, `gzip`, `zipfile`, `zstandard`, ...) in submitted code. They
  are fine in throwaway scripts used only to compare results.
- **Stay compatible with Python 3.8+**, even though development uses 3.12, in
  case the grader runs an older interpreter. In practice: no `match`
  statements, no `X | Y` union types at runtime, and add
  `from __future__ import annotations` if you use `list[int]`-style hints.

### Style

- Follow [PEP 8](https://peps.python.org/pep-0008/): 4-space indentation,
  lines up to 100 characters.
- Naming: `snake_case` for functions and variables, `PascalCase` for classes,
  `UPPER_SNAKE_CASE` for constants (which go under the Constants banner).
- Add type hints to every function signature, e.g.
  `def encode(data: bytes) -> bytes:`.
- Give every public function and class a short docstring: what it does, its
  arguments and what it returns. The team has to be able to explain the
  algorithm, so explain the *why* of non-obvious steps in comments.
- Imports: standard library only, one per line, alphabetical. No wildcard
  imports (`from x import *`).

### Correctness and speed

- `decode(encode(x)) == x` must hold for every input from 0 to 2^20 bytes,
  including empty input. Test the empty input, a single byte, random bytes
  and all four sample files after any change to the codec.
- The decoder gets only the encoded bytes. Anything it needs (lengths, model
  parameters, flags) must be written into the encoded stream.
- No global mutable state, file I/O, randomness without a fixed seed, or
  network access inside `encode`/`decode`.
- Keep encode plus decode of a 66 KB file well under the 5 s limit (aim for
  about half of it locally), since the grader's laptop may be slower.

### Git workflow

- Branches are named after the person doing the work:
  `<name>/<short-description>`, e.g. `nevo/arithmetic-coder`. Never use a
  `claude/` prefix.
- All changes reach `main` through a pull request.
- Write commit messages in the imperative mood, e.g. "Add context-mixing
  model".
