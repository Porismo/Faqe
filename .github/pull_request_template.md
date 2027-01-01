## Algorithm changes

For a new or revised solver, link the completed [algorithm template](https://github.com/Porismo/Faqe/blob/main/docs/adding-algorithms.md), verify compliance with the [Porismo Performance Canon](https://github.com/Porismo/Perf-Canon) (and FAQE's declared profiles in [AGENTS.md](https://github.com/Porismo/Faqe/blob/main/AGENTS.md)), and attach its evidence. Omit this section for unrelated changes.

- [ ] Compliant with the [Porismo Performance Canon](https://github.com/Porismo/Perf-Canon) and FAQE's declared profiles in [AGENTS.md](https://github.com/Porismo/Faqe/blob/main/AGENTS.md)

- [ ] Mathematical specification with preconditions, postconditions, invariants and termination bounds
- [ ] Portable safe Rust kernel with fixed storage and no allocation
- [ ] Independent oracle, Kani proofs of production code and explicit proof limits
- [ ] Frozen benchmark, independent control, hardware scope and failure cases
- [ ] Profile, factorization, reuse, stopping rule and memory limits
- [ ] Paired quality, timing and peak memory results with regressions disclosed
- [ ] Standalone executable, API, CLI and agent checks
