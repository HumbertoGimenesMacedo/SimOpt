# Changelog

All notable changes to SimOpt. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [semantic versioning](https://semver.org/).

## [Unreleased]

### Changed

- C++23 (GCC ≥ 14, Clang ≥ 18, MSVC ≥ 19.37): `std::print` and `std::format` for messages and
  descriptions, ranges in the configuration layer. The optimization path is bit-for-bit
  unchanged (checked by `experiments/regression.py` on the 24 validation runs).
- `--out` accepts any directory name (it is passed to the configuration as a JSON string).

### Added

- `experiments/regression.py`: bit-for-bit regression of the optimization path.

## [2.0.0] — 2026-12-05

A complete rewrite, consistent with the thesis and the article. The methods are unchanged.

### Added

- Layered C++17 library (`core`, `linalg`, `problems`, `oracle`, `optim`, `app`) and the `simopt`
  command line (`run`, `resolve`, `check-gradient`, `defaults`).
- Certified tolerance controller: γ from the exact constants of the gradient-error bound, so
  H.12 holds at every iteration.
- `thesis` and `recommended` presets; JSON configurations with validation and suggestions for
  unknown keys; versioned run directories with the resolved configuration, build and exact
  final gradient.
- Seventeen parameter studies (`experiments/`, documented in `docs/PARAMETERS.md`) and the
  validation of `recommended` against `thesis` (up to 29× faster).
- `simopt-analysis` Python package: readers, LaTeX-typeset figures, animations, sweeps.
- CMake presets `release`, `native`, `x86-64-v3`, `debug` (sanitizers); Catch2 unit, contract
  and theory tests; continuous integration on Linux and Windows.
- Citation metadata (`CITATION.cff`), contributing guide, code of conduct and security policy.

### Changed

- Deterministic, work-based split of the tolerance between the state and adjoint solvers, so
  runs are reproducible bit for bit.

## [1.x] — thesis code

The code used to produce the results of the thesis, kept for reference in [`legacy/`](legacy).

[2.0.0]: https://github.com/HumbertoGimenesMacedo/sim-opt/releases/tag/v2.0.0
