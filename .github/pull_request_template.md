## Algorithm changes

For a new or revised solver, link the completed [algorithm template](https://github.com/Porismo/Faqe/blob/main/docs/adding-algorithms.md), verify compliance with the [Performance Doctrine](https://github.com/Porismo/Faqe/blob/main/docs/performance-doctrine.md), and attach its evidence. Omit this section for unrelated changes.

- [ ] Compliant with the Four-Tier Performance Canon (Tiers 0–3, Law 0, and declared profiles) in [Performance Doctrine](https://github.com/Porismo/Faqe/blob/main/docs/performance-doctrine.md)

- [ ] Mathematical specification with preconditions, postconditions, invariants and termination bounds
- [ ] Portable safe Rust kernel with fixed storage and no allocation
- [ ] Independent oracle, Kani proofs of production code and explicit proof limits
- [ ] Frozen benchmark, independent control, hardware scope and failure cases
- [ ] Profile, factorization, reuse, stopping rule and memory limits
- [ ] Paired quality, timing and peak memory results with regressions disclosed
- [ ] Standalone executable, API, CLI and agent checks
