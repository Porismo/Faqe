"""Automated CI gate enforcing Porismo/Perf-Canon compliance and Kani 0.68.0 hygiene.

Checks run in seconds with only the Python standard library (zero flake, zero timing noise):
1. Every Markdown relative link in root docs, AGENTS.md, .github/*.md, and docs/**/*.md resolves.
2. AGENTS.md binds https://github.com/Porismo/Perf-Canon, declares FAQE's four profiles, and
   links docs/adding-algorithms.md; no competing local canon/doctrine/rubric file exists.
3. Cargo.toml enforces the gold-standard release profile (lto = "fat", codegen-units = 1, strip = "symbols").
4. `#![forbid(unsafe_code)]` holds in rust/lib.rs and every #![no_std] kernel and contract; no SIMD
   intrinsics (`std::arch`, `core::arch`, `#[target_feature]`) or non-archive `pulp` imports appear.
5. No Rust-1.100-only stdlib methods incompatible with Kani 0.68.0 (nightly-2026-08-21)
   appear in src/faqe/native/kernels/*.rs or verification/contracts/*.rs.
6. No `#[allow(clippy::too_many_arguments)]` debt remains in rust/.
7. Every registered task in rust/lib.rs has its 3 required deliverables (spec, kernel, contract).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

KANI_FORBIDDEN_METHODS = (
    "is_multiple_of",
    "isolate_lowest_one",
    "as_chunks",
    "midpoint",
    "div_ceil",
)


def check_markdown_links() -> list[str]:
    errors: list[str] = []
    files = [
        *ROOT.glob("*.md"),
        *(ROOT / "docs").rglob("*.md"),
        *(ROOT / ".github").glob("*.md"),
    ]
    for md in sorted(files):
        text = md.read_text(encoding="utf-8")
        for match in re.finditer(r"\[[^\]]*\]\(([^)#\s]+)", text):
            target = match.group(1)
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md.parent / target).resolve()
            if not resolved.exists():
                errors.append(f"Broken link in {md.relative_to(ROOT)}: {target}")
    return errors


def check_agents_and_canon() -> list[str]:
    errors: list[str] = []
    for competing in (
        "docs/performance-doctrine.md",
        "docs/performance-rubric.md",
        "docs/performance-canon.md",
    ):
        if (ROOT / competing).exists():
            errors.append(
                f"Competing local canon file {competing} must not exist; "
                "reference https://github.com/Porismo/Perf-Canon in AGENTS.md instead"
            )
    agents = ROOT / "AGENTS.md"
    if not agents.exists():
        errors.append("Missing AGENTS.md")
    else:
        text = agents.read_text(encoding="utf-8")
        for req in (
            "https://github.com/Porismo/Perf-Canon",
            "docs/adding-algorithms.md",
            "Exact-First + Bounded-Tolerance",
            "Safe-Rust Flat-Arena",
            "Single-Threaded Core",
            "Kani + Stdlib Oracle",
            "verification/perf_canon.py",
        ):
            if req not in text:
                errors.append(f"AGENTS.md must reference {req}")
    for doc in ("CONTRIBUTING.md", "docs/README.md"):
        doc_path = ROOT / doc
        if not doc_path.exists():
            errors.append(f"Missing {doc}")
        elif "https://github.com/Porismo/Perf-Canon" not in doc_path.read_text(
            encoding="utf-8"
        ):
            errors.append(f"{doc} must link https://github.com/Porismo/Perf-Canon")
    return errors


def check_release_profile() -> list[str]:
    errors: list[str] = []
    cargo = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    match = re.search(r"\[profile\.release\](.*?)(?:\n\[|\Z)", cargo, re.DOTALL)
    if not match:
        return ["Cargo.toml missing [profile.release] section"]
    section = match.group(1)
    for key, pattern in (
        ('lto = "fat"', r'^\s*lto\s*=\s*"fat"\s*$'),
        ("codegen-units = 1", r"^\s*codegen-units\s*=\s*1\s*$"),
        ('strip = "symbols"', r'^\s*strip\s*=\s*"symbols"\s*$'),
    ):
        if not re.search(pattern, section, re.MULTILINE):
            errors.append(f"Cargo.toml [profile.release] must set {key}")
    return errors


def check_kani_and_safety_hygiene() -> list[str]:
    errors: list[str] = []
    for entry in ("rust/lib.rs", "rust/main.rs", "rust/mcp.rs"):
        entry_rs = (ROOT / entry).read_text(encoding="utf-8")
        if "#![forbid(unsafe_code)]" not in entry_rs:
            errors.append(f"{entry} missing #![forbid(unsafe_code)]")

    kernel_dir = ROOT / "src/faqe/native/kernels"
    contract_dir = ROOT / "verification/contracts"
    for path in sorted([*kernel_dir.glob("*.rs"), *contract_dir.glob("*.rs")]):
        text = path.read_text(encoding="utf-8")
        if "#![forbid(unsafe_code)]" not in text:
            errors.append(f"{path.relative_to(ROOT)} missing #![forbid(unsafe_code)]")
        for bad in KANI_FORBIDDEN_METHODS:
            if re.search(rf"\.{bad}\s*\(", text):
                errors.append(
                    f"{path.relative_to(ROOT)} uses .{bad}() (incompatible with Kani 0.68.0)"
                )
        if re.search(r"\b(std|core)::arch\b|target_feature", text):
            errors.append(
                f"{path.relative_to(ROOT)} uses SIMD/arch intrinsics (excluded by Canon)"
            )

    archive_root = (ROOT / "rust/circuits/archive").resolve()
    for rs in sorted((ROOT / "rust").rglob("*.rs")):
        text = rs.read_text(encoding="utf-8")
        if "clippy::too_many_arguments" in text:
            errors.append(
                f"{rs.relative_to(ROOT)} carries #[allow(clippy::too_many_arguments)]"
            )
        if re.search(r"\bunsafe\s*(\{|fn\b|impl\b|trait\b)", text):
            errors.append(f"{rs.relative_to(ROOT)} contains unsafe code")
        if re.search(r"\b(std|core)::arch\b|target_feature", text):
            errors.append(
                f"{rs.relative_to(ROOT)} uses SIMD/arch intrinsics (excluded by Canon)"
            )
        in_archive = archive_root in rs.resolve().parents
        if not in_archive and re.search(r"\bpulp::", text):
            errors.append(
                f"{rs.relative_to(ROOT)} imports pulp SIMD outside frozen RCS archive"
            )
    return errors


def check_deliverables() -> list[str]:
    errors: list[str] = []
    lib_rs = (ROOT / "rust/lib.rs").read_text(encoding="utf-8")
    match = re.search(
        r"pub const TASKS:\s*\[&str;\s*\d+\]\s*=\s*\[(.*?)\];",
        lib_rs,
        re.DOTALL,
    )
    if not match:
        return ["Could not parse TASKS array from rust/lib.rs"]
    tasks = re.findall(r'"([a-z0-9_]+)"', match.group(1))
    if not tasks:
        return ["Empty TASKS list in rust/lib.rs"]
    for task in tasks:
        for path in (
            ROOT / f"docs/algorithms/{task}.md",
            ROOT / f"src/faqe/native/kernels/{task}.rs",
            ROOT / f"verification/contracts/{task}.rs",
        ):
            if not path.exists():
                errors.append(
                    f"Task '{task}' missing deliverable {path.relative_to(ROOT)}"
                )
    return errors


def main() -> int:
    errors = [
        *check_markdown_links(),
        *check_agents_and_canon(),
        *check_release_profile(),
        *check_kani_and_safety_hygiene(),
        *check_deliverables(),
    ]
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    print("FAQE Four-Tier Performance Canon & Kani hygiene checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
