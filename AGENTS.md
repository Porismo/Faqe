# AGENTS.md

Mandatory instructions for AI coding agents and automated contributors working in this repository.

## Project Overview

FAQE is a standalone Rust (`#![forbid(unsafe_code)]`) classical solver suite with 17 tasks—11 benchmarked against archived quantum hardware results and 6 universal engines (`qubo`, `ilp`, `sat`, `chemistry`, `circuit`, `hamiltonian`)—exposed uniformly via Rust library API, CLI (`faqe`), and MCP server (`faqe-mcp`). All solvers run offline, deterministically from explicit seeds, with zero external solver crate dependencies (using only standard utility/math crates such as `nalgebra`, plus macOS `wgpu` Metal and frozen RCS `pulp` archive replay) and independent proof checking in [`verification/proof.py`](verification/proof.py).

## Declared Performance Canon Profiles

FAQE adopts the **Four-Tier Performance Canon** in [docs/performance-doctrine.md](docs/performance-doctrine.md) under these four Substrate & Domain Profiles:

- **Exactness & Search:** `Exact-First + Bounded-Tolerance` (tractable exact fast paths run first; stochastic heuristics run only after exact paths fail; discrete decisions exact; continuous outputs verified against explicit numerical tolerances).
- **Substrate & Safety:** `Safe-Rust Flat-Arena` (`#![forbid(unsafe_code)]`, zero explicit SIMD intrinsics, flat SoA/CSR arenas, zero `HashMap`/`Vec<Vec<T>>` in hot loops, gold-standard `[profile.release]` with `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`, `#![no_std]` Kani kernels).
- **Concurrency & Cadence:** `Single-Threaded Core` (pinned `OMP/OPENBLAS/VECLIB=1`; no brute-force parallelism hiding algorithmic waste).
- **Verification:** `Kani + Stdlib Oracle` (`#![no_std]` Kani `0.68.0` contracts + zero-import Python stdlib answer checker in `verification/proof.py`).

## Mandatory Performance Canon & Doctrine

**Every change that adds, modifies, or optimizes a solver, parser, or mathematical kernel MUST follow the Four-Tier Performance Canon in [docs/performance-doctrine.md](docs/performance-doctrine.md) and [docs/adding-algorithms.md](docs/adding-algorithms.md). Read both documents in full before writing code.**

Work moves *upward* from **Tier 3 (baseline floor)** to **Tier 0 (dissolving the hot path entirely)**, anchored by **Law 0 (immutable soundness & independent verification)**:

- **Tier 0 — Dissolve the Hot Path (The Goal):** Replace traversal, search, and repeated computation with addresses-as-data bijections, exact `O(1)` lookup tables (`j_mat`/`jk_mat`, signed Heat-Bath tables, Walsh–Hadamard spectra), backward causal light-cones, single-pass real multi-time spectral expansions, and exact `i128`-certified node-LP pruning.
- **Tier 1 — Collapse & Quotient Before Search:** Factorize connected components, $\alpha \otimes \beta$ string tensor products, $\mathbb{F}_2$ affine subspaces, and `x_mask`/Heisenberg `dim/4` coalesced passes (Law 1); dispatch tractable fast paths (`exact::qubo`, 2-SAT SCC, Horn, submodular QPBO roof duality, Clifford, real even-$Y$ Hamiltonians) ahead of heuristics (Law 2); exhaust fixed-point dimension-preserving reductions (`linear_persist`, `tighten_coeff`, `reduced_cost_fix`, autarkies) before branching (Law 3).
- **Tier 2 — Amortize & Adapt Across Regimes:** Maintain $O(\text{deg})$ or $O(\mathrm{nnz}(\Delta))$ incremental state (sparse LU/eta updates, `O(m)` diagonal basis setup, dirty-row queues, `missing_xor` gains, incremental CSR assembly, warm-start Olsen Davidson, periodic numerical rebasing, and adaptive sparse/dense or static-probe/node-LP crossover) (Law 4); use order-elevated spectral & inequality-screened operators (Law 7) and shape-matched numerical primitives (thin QR without truncation, Chan R-SVD, Hermitian Gram + `tql2`, allocation-free `i128` rounding) (Law 8).
- **Tier 3 — Execute the Residual Hot Path (The Baseline Floor):** Use portable 64-way vertical `u64` bit-slicing, SWAR transposes, packed `u32` literals, and division-free bit ops with **no hand-written SIMD** (Law 5); eliminate `HashMap`, `BTreeMap`, `Vec<Vec<T>>`, and per-node/per-step/per-shot heap allocations via flat SoA/CSR arenas and streaming parsers (Law 6); ship with gold-standard release codegen (`lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`).
- **Verification & Hardware Truth (Laws 9–10):** Preserve or strictly tighten [`verification/proof.py`](verification/proof.py) certificates, prove hot mathematical invariants in `#![no_std]` Kani `0.68.0` contracts (Law 9), and verify performance changes with randomized paired single-threaded benchmarks (`>= 7` rounds, reporting wall time, CPU time, peak RSS, and proof/answer parity) (Law 10).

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
python3 verification/doctrine.py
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
- Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) pull request titles and fill out `.github/pull_request_template.md` with paired benchmark and doctrine compliance evidence.
- Branch `main` is protected by `Protect Main` requiring an approving review from someone other than the last pusher; never attempt to bypass branch protections.
