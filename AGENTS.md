# AGENTS.md

Mandatory instructions for AI coding agents and automated contributors working in this repository.

## Project Overview

FAQE is a standalone Rust (`#![forbid(unsafe_code)]`) classical solver suite with 17 tasks—11 benchmarked against archived quantum hardware results and 6 universal engines (`qubo`, `ilp`, `sat`, `chemistry`, `circuit`, `hamiltonian`)—exposed uniformly via Rust library API, CLI (`faqe`), and MCP server (`faqe-mcp`). All solvers run offline, deterministically from explicit seeds, with zero external solver crate dependencies and independent proof checking in [`verification/proof.py`](verification/proof.py).

## Mandatory Performance Doctrine

**Every change that adds, modifies, or optimizes a solver, parser, or mathematical kernel MUST follow the [FAQE Performance Doctrine](docs/performance-doctrine.md) and [Adding Algorithms](docs/adding-algorithms.md). Read both documents in full before writing code.**

Non-negotiable doctrinal requirements:

1. **Everything fully decomposed & factorized:** Split into connected components, $\alpha \otimes \beta$ string tensor products, $\mathbb{F}_2$ affine subspaces, causal light-cones, or Walsh–Hadamard / flip-mask coalesced passes before general search or eigensolvers.
2. **Tractable fast paths before heuristics:** Recognize and dispatch polynomial / bounded-treewidth / symmetry subclasses (exact treewidth, 2-SAT SCC, Horn, submodular roof duality, Clifford, real even-$Y$ Hamiltonians) ahead of metaheuristics or dense complex fallbacks.
3. **Fixed-point kernelization & persistency:** Exhaust dimension-preserving reductions (`linear_persist`, QPBO strong persistency, Bradley–Hammer–Wolsey `tighten_coeff`, Crowder–Johnson–Padberg `reduced_cost_fix`) before branching.
4. **Incremental & rank-1 evolution:** Maintain $O(\text{deg})$ or $O(\mathrm{nnz}(\Delta))$ updates (sparse LU/eta updates, incremental `min_lhs` + dirty-row queues, `missing_xor` gains, incremental CSR assembly, warm-start Davidson); never recompute $O(m \cdot n)$ or $O(N_{\text{det}}^2)$ state from scratch.
5. **Bit-slicing & word-level parallelism:** Use 64-way vertical bit-slicing, SWAR transposes, packed `u32` literals, and division-free combinatorial bit ops (`next_combination`) instead of bit-by-bit loops or hash lookups.
6. **Flat arenas & zero-allocation hot loops:** Eliminate `HashMap`, `BTreeMap`, `Vec<Vec<T>>`, and per-node / per-step / per-trial heap allocations inside hot loops. Use flat SoA/CSR arenas and streaming parsers.
7. **Spectral & inequality-screened operators:** Prefer exponentially convergent spectral propagators (Chebyshev + Miller Bessel), merged symplectic steps, causal light-cones, and inequality screening over low-order brute-force loops.
8. **Shape-matched numerical & arithmetic hygiene:** Use thin QR for canonicalization (never full SVD when no truncation occurs), hoist trig/reciprocals, and avoid heap `BigInt` on `i128`-representable exact rounding fast paths.
9. **Mine 1960s–1980s literature first:** Before micro-tuning, check whether an overlooked classic algorithm removes an asymptotic factor or memory bottleneck cleanly in safe, dependency-free Rust.
10. **Proof-preserving kernels & hardware-truth paired gating:** Preserve or strictly tighten [`verification/proof.py`](verification/proof.py) certificates, prove hot mathematical invariants in `#![no_std]` Kani contracts, and verify every speedup with randomized paired runs (`>= 7` rounds, single-threaded, reporting wall time, CPU time, peak RSS, and proof/answer parity) with zero regressions.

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

- Keep `#![forbid(unsafe_code)]` everywhere; do not add new external solver dependencies to `Cargo.toml` or enable `lto = "thin"`.
- Never commit `.venv`, `uv.lock`, temporary benchmark outputs, or downloaded caches into the repository.
- Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) pull request titles and fill out `.github/pull_request_template.md` with paired benchmark and doctrine compliance evidence.
- Branch `main` is protected by `Protect Main` requiring an approving review from someone other than the last pusher; never attempt to bypass branch protections.
