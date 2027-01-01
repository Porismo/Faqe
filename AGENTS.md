# AGENTS.md

Mandatory instructions for AI coding agents and automated contributors working in this repository.

## Project Overview

FAQE is a standalone Rust (`#![forbid(unsafe_code)]`) classical solver suite with 17 tasks—11 benchmarked against archived quantum hardware results and 6 universal engines (`qubo`, `ilp`, `sat`, `chemistry`, `circuit`, `hamiltonian`)—exposed uniformly via Rust library API, CLI (`faqe`), and MCP server (`faqe-mcp`). All solvers run offline, deterministically from explicit seeds, with zero external solver crate dependencies (using only standard utility/math crates such as `nalgebra`, plus macOS `wgpu` Metal and frozen RCS `pulp` archive replay) and independent proof checking in [`verification/proof.py`](verification/proof.py).

## Performance Canon

This repository is governed by the single **Porismo Performance Canon** at <https://github.com/Porismo/Perf-Canon>. Every change that adds, modifies, or optimizes a solver, parser, or mathematical kernel MUST follow <https://github.com/Porismo/Perf-Canon> and [`docs/adding-algorithms.md`](docs/adding-algorithms.md). Read both before writing code. Do not copy, paraphrase, or maintain competing local performance doctrines, rubrics, or law lists in this repository.

**Declared Substrate & Domain Profiles:**

- **Exactness & Search:** `Exact-First + Bounded-Tolerance` (tractable exact fast paths run first; stochastic heuristics run only after exact paths fail; discrete decisions exact; continuous outputs verified against explicit numerical tolerances).
- **Substrate & Safety:** `Safe-Rust Flat-Arena` (`#![forbid(unsafe_code)]`, zero explicit SIMD intrinsics, flat SoA/CSR arenas, zero `HashMap`/`Vec<Vec<T>>` in hot loops, gold-standard `[profile.release]` with `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`, `#![no_std]` Kani kernels).
- **Concurrency & Cadence:** `Single-Threaded Core` (pinned `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`; no brute-force parallelism hiding algorithmic waste).
- **Verification:** `Kani + Stdlib Oracle` (`#![no_std]` Kani `0.68.0` contracts + zero-import Python stdlib answer checker in `verification/proof.py`).

## Contracts, Proofs & Kani Compatibility

Every task maintains three synchronized artifacts plus independent verification:

- `docs/algorithms/<task>.md` — exact six-section spec (`Inputs`, `Guarantees`, `Invariant`, `Termination`, `Storage`, `Evidence`).
- `src/faqe/native/kernels/<task>.rs` — `#![no_std]`, `#![forbid(unsafe_code)]`, allocation-free hot kernel imported by the production solver.
- `verification/contracts/<task>.rs` — `#![no_std]` contract with an executable `#[test] fn oracle()` and `#[kani::proof]` harnesses with unwinding assertions enabled.
- `verification/proof.py` — independent Python standard-library verifier (no FAQE imports).

**Kani `0.68.0` (`nightly-2026-08-21`) hygiene:** Inside `src/faqe/native/kernels/*.rs` and `verification/contracts/*.rs`, avoid newer Rust-only stdlib methods (`is_multiple_of`, `isolate_lowest_one`, `as_chunks`, `midpoint`, `div_ceil`), avoid wide symbolic divisions/128-bit multiplies, and keep loop unwind bounds tight so the full 17-contract Kani CI job completes cleanly well within timeout.

## Required Verification Before Pushing

Run and pass all of the following before pushing or opening a PR:

```sh
cargo fmt --all --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --release --locked
cargo build --release --locked
ruff check tests verification && ruff format --check tests verification
python3 verification/perf_canon.py
python3 -m pytest -q
python3 verification/claims.py
python3 verification/universal_bench.py --candidate target/release/faqe --rounds 1
```

For any solver or parser performance change, snapshot the unmodified baseline binary first and run randomized paired benchmarks (single-threaded):

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 verification/universal_bench.py \
  --baseline /path/to/faqe_baseline \
  --candidate target/release/faqe \
  --rounds 7
```

Before releasing or merging substantial solver changes, also dispatch and verify the full GitHub Actions workflow (`gh workflow run test.yml --ref <branch>`), which runs all Kani `0.68.0` proofs and the Linux + macOS paired standalone release audits.

## Repository & Git Rules

- Keep `#![forbid(unsafe_code)]` everywhere; do not add new external solver dependencies or SIMD intrinsics (`std::arch`/`core::arch`/`#[target_feature]`/`pulp` outside frozen `rust/circuits/archive/`); preserve the gold-standard `[profile.release]` (`lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`) in `Cargo.toml`.
- Never commit `.venv`, `uv.lock`, temporary benchmark outputs, or downloaded caches into the repository.
- Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) pull request titles and fill out `.github/pull_request_template.md` with paired benchmark and canon compliance evidence.
- Branch `main` is protected by `Protect Main` requiring an approving review from someone other than the last pusher; never attempt to bypass branch protections.
