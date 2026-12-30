//! Universal OpenQASM 2.0 and Pauli-observable circuit simulator with automatic 4-tier
//! routing elevated across every tier:
//! - Tier 1 (Stabilizer <= 512q): Shooman (1960) / Batcher (1974) 64-way vertical
//!   bit-sliced Clifford tableau, Eklundh (1972) SWAR transpose, 64-way phase popcount,
//!   and one-time canonical F_2 affine-subspace sampling (`O(n^2/64)` per shot, zero cloning).
//! - Tier 2 (Statevector <= 20q): Peephole gate fusion (`CX; Rz; CX -> Rzz`, 1q fusion),
//!   branchless strided 2q loops, specialized sparse/diagonal kernels, batched Born probs.
//! - Tier 3 (Sparse Pauli Propagation <= 512q): Backward causal light-cone support mask,
//!   zero-hash in-place flat-Vec Clifford updates, active-word FxHash, hoisted `sin_cos`,
//!   and `O(T)` `select_nth_unstable_by` truncation.
//! - Tier 4 (1D MPS <= 128q): Qubit-to-site permutation tracking (halving SWAP SVDs),
//!   direct `theta` assembly, and single-norm observable evaluation.
//!
//! See docs/algorithms/circuit.md and docs/performance-doctrine.md.
use crate::kernels::circuit::{
    conjugate_cx, conjugate_cz, conjugate_h, conjugate_s, conjugate_sdg, pauli_mul_phase,
    pauli_mul_phase_word, symplectic_anticommute, transpose_64x64, word_cx, word_cz, word_h,
    word_s, word_sdg,
};
use crate::random::Pcg;
use anyhow::{bail, ensure, Context, Result};
use nalgebra::{Complex, DMatrix};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, PI};
use std::hash::{BuildHasherDefault, Hasher};

const MAX_QUBITS: usize = 512;
const MAX_STATEVECTOR_QUBITS: usize = 20;
const MAX_MPS_QUBITS: usize = 128;
const MAX_GATES: usize = 100_000;
const MAX_OBSERVABLE_TERMS: usize = 100_000;
const WORDS: usize = 8; // 8 * 64 = 512 qubits

type C64 = Complex<f64>;

/// Fast deterministic FxHash for compact active-word Pauli keys.
#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517cc1b727220a95);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
    }
}

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PauliTerm {
    pub coeff: f64,
    pub pauli: String,
}

#[derive(Copy, Clone, Debug)]
pub(crate) enum Op {
    H(usize),
    S(usize),
    Sdg(usize),
    X(usize),
    Y(usize),
    Z(usize),
    Cx(usize, usize),
    Cz(usize, usize),
    Swap(usize, usize),
    Rx(usize, f64),
    Ry(usize, f64),
    Rz(usize, f64),
    Rxx(usize, usize, f64),
    Ryy(usize, usize, f64),
    Rzz(usize, usize, f64),
}

#[derive(Clone)]
pub(crate) struct Circuit {
    pub(crate) n: usize,
    pub(crate) ops: Vec<Op>,
    pub(crate) is_clifford: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PauliBits {
    pub(crate) x: [u64; WORDS],
    pub(crate) z: [u64; WORDS],
}

impl PauliBits {
    pub(crate) const IDENTITY: Self = Self {
        x: [0; WORDS],
        z: [0; WORDS],
    };

    #[inline]
    pub(crate) fn get(&self, q: usize) -> (bool, bool) {
        let w = q >> 6;
        let b = 1u64 << (q & 63);
        ((self.x[w] & b) != 0, (self.z[w] & b) != 0)
    }

    #[inline]
    pub(crate) fn set(&mut self, q: usize, x: bool, z: bool) {
        let w = q >> 6;
        let b = 1u64 << (q & 63);
        if x {
            self.x[w] |= b;
        } else {
            self.x[w] &= !b;
        }
        if z {
            self.z[w] |= b;
        } else {
            self.z[w] &= !b;
        }
    }

    #[inline]
    pub(crate) fn anticommutes(&self, other: &Self, words: usize) -> bool {
        let mut odd = false;
        for w in 0..words {
            odd ^= symplectic_anticommute(self.x[w], self.z[w], other.x[w], other.z[w]);
        }
        odd
    }

    #[inline]
    pub(crate) fn is_diagonal(&self, words: usize) -> bool {
        self.x[..words].iter().all(|&w| w == 0)
    }
}

/// Compact active-word key for `FxHashMap` in Sparse Pauli Propagation (hashes only active
/// 64-bit words for `n <= 64` or `n <= 128` instead of all 128 bytes).
#[derive(Copy, Clone, PartialEq, Eq)]
struct CompactPauli<const W: usize> {
    x: [u64; W],
    z: [u64; W],
}

impl<const W: usize> std::hash::Hash for CompactPauli<W> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        for i in 0..W {
            state.write_u64(self.x[i]);
            state.write_u64(self.z[i]);
        }
    }
}

/// Parse a Pauli string such as `"Z0 Z1"`, `"X0 Y3"`, `"I"`, or dense `"ZZII"`.
pub(crate) fn parse_pauli(n: usize, s: &str) -> Result<PauliBits> {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed == "I" {
        return Ok(PauliBits::IDENTITY);
    }
    let mut bits = PauliBits::IDENTITY;
    let mut it = trimmed.split_whitespace();
    let first = it.next().unwrap();
    let second = it.next();
    if second.is_none()
        && first.len() == n
        && first
            .bytes()
            .all(|b| matches!(b, b'I' | b'X' | b'Y' | b'Z' | b'i' | b'x' | b'y' | b'z'))
    {
        for (q, ch) in first.bytes().enumerate() {
            match ch.to_ascii_uppercase() {
                b'I' => {}
                b'X' => bits.set(q, true, false),
                b'Z' => bits.set(q, false, true),
                b'Y' => bits.set(q, true, true),
                _ => unreachable!(),
            }
        }
        return Ok(bits);
    }
    for tok in std::iter::once(first).chain(second).chain(it) {
        let bytes = tok.as_bytes();
        ensure!(!bytes.is_empty(), "empty Pauli token");
        let op = bytes[0].to_ascii_uppercase();
        if op == b'I' && bytes.len() == 1 {
            continue;
        }
        ensure!(bytes.len() >= 2, "invalid Pauli token '{tok}'");
        let q: usize = tok[1..]
            .parse()
            .with_context(|| format!("invalid qubit in '{tok}'"))?;
        ensure!(q < n, "Pauli qubit {q} out of range for n={n}");
        let (x, z) = match op {
            b'I' => (false, false),
            b'X' => (true, false),
            b'Z' => (false, true),
            b'Y' => (true, true),
            _ => bail!("unknown Pauli operator in '{tok}'"),
        };
        let (ox, oz) = bits.get(q);
        ensure!(!ox && !oz, "duplicate qubit {q} in Pauli string '{s}'");
        bits.set(q, x, z);
    }
    Ok(bits)
}

/// Recursive-descent arithmetic expression parser for OpenQASM 2.0 angles.
struct ExprParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ExprParser<'a> {
    fn parse(s: &'a str) -> Result<f64> {
        let mut p = Self {
            bytes: s.as_bytes(),
            pos: 0,
        };
        let val = p.expr()?;
        p.skip_ws();
        ensure!(
            p.pos == p.bytes.len(),
            "trailing tokens in angle expression '{s}'"
        );
        ensure!(val.is_finite(), "non-finite angle");
        Ok(val)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn expr(&mut self) -> Result<f64> {
        let mut lhs = self.term()?;
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                break;
            }
            match self.bytes[self.pos] {
                b'+' => {
                    self.pos += 1;
                    lhs += self.term()?;
                }
                b'-' => {
                    self.pos += 1;
                    lhs -= self.term()?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn term(&mut self) -> Result<f64> {
        let mut lhs = self.unary()?;
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                break;
            }
            match self.bytes[self.pos] {
                b'*' => {
                    self.pos += 1;
                    lhs *= self.unary()?;
                }
                b'/' => {
                    self.pos += 1;
                    let rhs = self.unary()?;
                    ensure!(rhs != 0.0, "division by zero in angle");
                    lhs /= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn unary(&mut self) -> Result<f64> {
        self.skip_ws();
        ensure!(
            self.pos < self.bytes.len(),
            "unexpected end of angle expression"
        );
        match self.bytes[self.pos] {
            b'+' => {
                self.pos += 1;
                self.unary()
            }
            b'-' => {
                self.pos += 1;
                Ok(-self.unary()?)
            }
            _ => self.atom(),
        }
    }

    fn atom(&mut self) -> Result<f64> {
        self.skip_ws();
        ensure!(self.pos < self.bytes.len(), "expected number or '('");
        if self.bytes[self.pos] == b'(' {
            self.pos += 1;
            let val = self.expr()?;
            self.skip_ws();
            ensure!(
                self.pos < self.bytes.len() && self.bytes[self.pos] == b')',
                "unclosed '(' in angle"
            );
            self.pos += 1;
            return Ok(val);
        }
        if self.bytes[self.pos..].starts_with(b"pi") || self.bytes[self.pos..].starts_with(b"PI") {
            self.pos += 2;
            return Ok(PI);
        }
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || b == b'.' {
                self.pos += 1;
            } else if (b == b'e' || b == b'E') && self.pos > start {
                self.pos += 1;
                if self.pos < self.bytes.len()
                    && (self.bytes[self.pos] == b'+' || self.bytes[self.pos] == b'-')
                {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
        ensure!(self.pos > start, "invalid angle token");
        let s = std::str::from_utf8(&self.bytes[start..self.pos])?;
        s.parse::<f64>()
            .with_context(|| format!("invalid float '{s}'"))
    }
}

#[inline]
fn quarter_turn(theta: f64) -> Option<u8> {
    let q = theta / FRAC_PI_2;
    let r = q.round();
    if (q - r).abs() < 1e-11 {
        Some((r as i64).rem_euclid(4) as u8)
    } else {
        None
    }
}

fn push_rz(ops: &mut Vec<Op>, q: usize, theta: f64, is_clifford: &mut bool) {
    if let Some(k) = quarter_turn(theta) {
        match k {
            0 => {}
            1 => ops.push(Op::S(q)),
            2 => ops.push(Op::Z(q)),
            3 => ops.push(Op::Sdg(q)),
            _ => unreachable!(),
        }
    } else {
        *is_clifford = false;
        ops.push(Op::Rz(q, theta));
    }
}

fn push_rx(ops: &mut Vec<Op>, q: usize, theta: f64, is_clifford: &mut bool) {
    if let Some(k) = quarter_turn(theta) {
        match k {
            0 => {}
            1 => {
                ops.push(Op::H(q));
                ops.push(Op::S(q));
                ops.push(Op::H(q));
            }
            2 => ops.push(Op::X(q)),
            3 => {
                ops.push(Op::H(q));
                ops.push(Op::Sdg(q));
                ops.push(Op::H(q));
            }
            _ => unreachable!(),
        }
    } else {
        *is_clifford = false;
        ops.push(Op::Rx(q, theta));
    }
}

fn push_ry(ops: &mut Vec<Op>, q: usize, theta: f64, is_clifford: &mut bool) {
    if let Some(k) = quarter_turn(theta) {
        match k {
            0 => {}
            1 => {
                ops.push(Op::Sdg(q));
                ops.push(Op::H(q));
                ops.push(Op::S(q));
                ops.push(Op::H(q));
                ops.push(Op::S(q));
            }
            2 => ops.push(Op::Y(q)),
            3 => {
                ops.push(Op::Sdg(q));
                ops.push(Op::H(q));
                ops.push(Op::Sdg(q));
                ops.push(Op::H(q));
                ops.push(Op::S(q));
            }
            _ => unreachable!(),
        }
    } else {
        *is_clifford = false;
        ops.push(Op::Ry(q, theta));
    }
}

/// Streaming zero-copy OpenQASM 2.0 parser (zero per-gate Vec allocations; skips comments
/// without cloning the input string unless `//` comments are present).
pub(crate) fn parse_qasm(qasm: &str) -> Result<Circuit> {
    ensure!(qasm.len() <= (16 << 20), "QASM program too large");
    let cleaned_owned: String;
    let src: &str = if qasm.contains("//") {
        let mut buf = String::with_capacity(qasm.len());
        for line in qasm.lines() {
            buf.push_str(line.split("//").next().unwrap_or(""));
            buf.push('\n');
        }
        cleaned_owned = buf;
        &cleaned_owned
    } else {
        qasm
    };

    let mut qregs: HashMap<&str, (usize, usize)> = HashMap::new();
    let mut n_qubits = 0usize;
    let mut ops: Vec<Op> = Vec::with_capacity((src.len() / 16).min(MAX_GATES));
    let mut is_clifford = true;

    let resolve_qubit = |tok: &str, qregs: &HashMap<&str, (usize, usize)>| -> Result<usize> {
        let tok = tok.trim();
        let (name, rest) = tok
            .split_once('[')
            .with_context(|| format!("expected register[index], got '{tok}'"))?;
        let idx_str = rest
            .strip_suffix(']')
            .with_context(|| format!("missing ']' in '{tok}'"))?;
        let idx: usize = idx_str.trim().parse()?;
        let &(base, size) = qregs
            .get(name.trim())
            .with_context(|| format!("unknown qreg '{name}'"))?;
        ensure!(
            idx < size,
            "qubit index {idx} out of range for '{name}[{size}]'"
        );
        Ok(base + idx)
    };

    for raw_stmt in src.split(';') {
        let stmt = raw_stmt.trim();
        if stmt.is_empty()
            || stmt.starts_with("OPENQASM")
            || stmt.starts_with("include ")
            || stmt.starts_with("creg ")
            || stmt.starts_with("barrier")
            || stmt.starts_with("measure ")
        {
            continue;
        }
        if let Some(rest) = stmt.strip_prefix("qreg ") {
            let rest = rest.trim();
            let (name, sz_rest) = rest.split_once('[').context("expected qreg name[size]")?;
            let sz_str = sz_rest.strip_suffix(']').context("missing ']' in qreg")?;
            let sz: usize = sz_str.trim().parse()?;
            ensure!(
                sz >= 1 && n_qubits + sz <= MAX_QUBITS,
                "qubit count out of range (1..=512)"
            );
            let reg_name = name.trim();
            ensure!(!qregs.contains_key(reg_name), "duplicate qreg '{reg_name}'");
            qregs.insert(reg_name, (n_qubits, sz));
            n_qubits += sz;
            continue;
        }
        if stmt.starts_with("if") || stmt.starts_with("reset ") || stmt.starts_with("gate ") {
            bail!("unsupported OpenQASM statement: '{stmt}'");
        }

        let (head, arg_str) = if let Some(lp) = stmt.find('(') {
            let rp = stmt[lp..]
                .find(')')
                .map(|o| lp + o)
                .context("unclosed '(' in gate parameters")?;
            (&stmt[..=rp], stmt[rp + 1..].trim())
        } else {
            let sp = stmt
                .find(char::is_whitespace)
                .with_context(|| format!("missing operands in '{stmt}'"))?;
            (&stmt[..sp], stmt[sp..].trim())
        };

        let mut params = [0.0f64; 3];
        let mut n_params = 0usize;
        let gate_name = if let Some(lp) = head.find('(') {
            let inner = head[lp + 1..head.len() - 1].trim();
            if !inner.is_empty() {
                for p_tok in inner.split(',') {
                    ensure!(n_params < 3, "too many gate parameters");
                    params[n_params] = ExprParser::parse(p_tok)?;
                    n_params += 1;
                }
            }
            head[..lp].trim()
        } else {
            head.trim()
        };

        let mut qubits = [0usize; 3];
        let mut n_q = 0usize;
        for tok in arg_str.split(',') {
            ensure!(n_q < 3, "too many gate qubits");
            qubits[n_q] = resolve_qubit(tok, &qregs)?;
            n_q += 1;
        }

        ensure!(ops.len() < MAX_GATES, "too many gates (limit {MAX_GATES})");
        let mut low_buf = [0u8; 16];
        let gbytes = gate_name.as_bytes();
        ensure!(gbytes.len() <= 16, "unsupported gate '{gate_name}'");
        for (dst, &b) in low_buf.iter_mut().zip(gbytes) {
            *dst = b.to_ascii_lowercase();
        }
        let g_low = std::str::from_utf8(&low_buf[..gbytes.len()])?;
        match g_low {
            "id" => ensure!(n_q == 1 && n_params == 0, "id takes 1 qubit"),
            "h" => {
                ensure!(n_q == 1 && n_params == 0, "h takes 1 qubit");
                ops.push(Op::H(qubits[0]));
            }
            "x" => {
                ensure!(n_q == 1 && n_params == 0, "x takes 1 qubit");
                ops.push(Op::X(qubits[0]));
            }
            "y" => {
                ensure!(n_q == 1 && n_params == 0, "y takes 1 qubit");
                ops.push(Op::Y(qubits[0]));
            }
            "z" => {
                ensure!(n_q == 1 && n_params == 0, "z takes 1 qubit");
                ops.push(Op::Z(qubits[0]));
            }
            "s" => {
                ensure!(n_q == 1 && n_params == 0, "s takes 1 qubit");
                ops.push(Op::S(qubits[0]));
            }
            "sdg" => {
                ensure!(n_q == 1 && n_params == 0, "sdg takes 1 qubit");
                ops.push(Op::Sdg(qubits[0]));
            }
            "t" => {
                ensure!(n_q == 1 && n_params == 0, "t takes 1 qubit");
                push_rz(&mut ops, qubits[0], FRAC_PI_4, &mut is_clifford);
            }
            "tdg" => {
                ensure!(n_q == 1 && n_params == 0, "tdg takes 1 qubit");
                push_rz(&mut ops, qubits[0], -FRAC_PI_4, &mut is_clifford);
            }
            "sx" => {
                ensure!(n_q == 1 && n_params == 0, "sx takes 1 qubit");
                push_rx(&mut ops, qubits[0], FRAC_PI_2, &mut is_clifford);
            }
            "sxdg" => {
                ensure!(n_q == 1 && n_params == 0, "sxdg takes 1 qubit");
                push_rx(&mut ops, qubits[0], -FRAC_PI_2, &mut is_clifford);
            }
            "rx" => {
                ensure!(n_q == 1 && n_params == 1, "rx(theta) takes 1 qubit");
                push_rx(&mut ops, qubits[0], params[0], &mut is_clifford);
            }
            "ry" => {
                ensure!(n_q == 1 && n_params == 1, "ry(theta) takes 1 qubit");
                push_ry(&mut ops, qubits[0], params[0], &mut is_clifford);
            }
            "rz" | "u1" | "p" => {
                ensure!(
                    n_q == 1 && n_params == 1,
                    "{gate_name}(theta) takes 1 qubit"
                );
                push_rz(&mut ops, qubits[0], params[0], &mut is_clifford);
            }
            "u2" => {
                ensure!(n_q == 1 && n_params == 2, "u2(phi, lam) takes 1 qubit");
                push_rz(&mut ops, qubits[0], params[1], &mut is_clifford);
                push_ry(&mut ops, qubits[0], FRAC_PI_2, &mut is_clifford);
                push_rz(&mut ops, qubits[0], params[0], &mut is_clifford);
            }
            "u3" | "u" => {
                ensure!(
                    n_q == 1 && n_params == 3,
                    "u3(theta, phi, lam) takes 1 qubit"
                );
                push_rz(&mut ops, qubits[0], params[2], &mut is_clifford);
                push_ry(&mut ops, qubits[0], params[0], &mut is_clifford);
                push_rz(&mut ops, qubits[0], params[1], &mut is_clifford);
            }
            "cx" => {
                ensure!(
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 0,
                    "invalid cx"
                );
                ops.push(Op::Cx(qubits[0], qubits[1]));
            }
            "cz" => {
                ensure!(
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 0,
                    "invalid cz"
                );
                ops.push(Op::Cz(qubits[0], qubits[1]));
            }
            "cy" => {
                ensure!(
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 0,
                    "invalid cy"
                );
                ops.push(Op::Sdg(qubits[1]));
                ops.push(Op::Cx(qubits[0], qubits[1]));
                ops.push(Op::S(qubits[1]));
            }
            "swap" => {
                ensure!(
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 0,
                    "invalid swap"
                );
                ops.push(Op::Swap(qubits[0], qubits[1]));
            }
            "rzz" => {
                ensure!(
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 1,
                    "invalid rzz"
                );
                if let Some(k) = quarter_turn(params[0]) {
                    if k != 0 {
                        ops.push(Op::Cx(qubits[0], qubits[1]));
                        push_rz(&mut ops, qubits[1], params[0], &mut is_clifford);
                        ops.push(Op::Cx(qubits[0], qubits[1]));
                    }
                } else {
                    is_clifford = false;
                    ops.push(Op::Rzz(qubits[0], qubits[1], params[0]));
                }
            }
            "rxx" => {
                ensure!(
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 1,
                    "invalid rxx"
                );
                if let Some(k) = quarter_turn(params[0]) {
                    if k != 0 {
                        ops.push(Op::H(qubits[0]));
                        ops.push(Op::H(qubits[1]));
                        ops.push(Op::Cx(qubits[0], qubits[1]));
                        push_rz(&mut ops, qubits[1], params[0], &mut is_clifford);
                        ops.push(Op::Cx(qubits[0], qubits[1]));
                        ops.push(Op::H(qubits[0]));
                        ops.push(Op::H(qubits[1]));
                    }
                } else {
                    is_clifford = false;
                    ops.push(Op::Rxx(qubits[0], qubits[1], params[0]));
                }
            }
            "ryy" => {
                ensure!(
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 1,
                    "invalid ryy"
                );
                if let Some(k) = quarter_turn(params[0]) {
                    if k != 0 {
                        ops.push(Op::Sdg(qubits[0]));
                        ops.push(Op::Sdg(qubits[1]));
                        ops.push(Op::H(qubits[0]));
                        ops.push(Op::H(qubits[1]));
                        ops.push(Op::Cx(qubits[0], qubits[1]));
                        push_rz(&mut ops, qubits[1], params[0], &mut is_clifford);
                        ops.push(Op::Cx(qubits[0], qubits[1]));
                        ops.push(Op::H(qubits[0]));
                        ops.push(Op::H(qubits[1]));
                        ops.push(Op::S(qubits[0]));
                        ops.push(Op::S(qubits[1]));
                    }
                } else {
                    is_clifford = false;
                    ops.push(Op::Ryy(qubits[0], qubits[1], params[0]));
                }
            }
            "cp" | "cu1" => {
                ensure!(
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 1,
                    "invalid cp"
                );
                let half = 0.5 * params[0];
                push_rz(&mut ops, qubits[0], half, &mut is_clifford);
                push_rz(&mut ops, qubits[1], half, &mut is_clifford);
                ops.push(Op::Cx(qubits[0], qubits[1]));
                push_rz(&mut ops, qubits[1], -half, &mut is_clifford);
                ops.push(Op::Cx(qubits[0], qubits[1]));
            }
            "crz" => {
                ensure!(
                    n_q == 2 && qubits[0] != qubits[1] && n_params == 1,
                    "invalid crz"
                );
                let half = 0.5 * params[0];
                push_rz(&mut ops, qubits[1], half, &mut is_clifford);
                ops.push(Op::Cx(qubits[0], qubits[1]));
                push_rz(&mut ops, qubits[1], -half, &mut is_clifford);
                ops.push(Op::Cx(qubits[0], qubits[1]));
            }
            "ccx" => {
                ensure!(
                    n_q == 3
                        && qubits[0] != qubits[1]
                        && qubits[1] != qubits[2]
                        && qubits[0] != qubits[2]
                        && n_params == 0,
                    "invalid ccx"
                );
                let (a, b, c) = (qubits[0], qubits[1], qubits[2]);
                ops.push(Op::H(c));
                ops.push(Op::Cx(b, c));
                push_rz(&mut ops, c, -FRAC_PI_4, &mut is_clifford);
                ops.push(Op::Cx(a, c));
                push_rz(&mut ops, c, FRAC_PI_4, &mut is_clifford);
                ops.push(Op::Cx(b, c));
                push_rz(&mut ops, c, -FRAC_PI_4, &mut is_clifford);
                ops.push(Op::Cx(a, c));
                push_rz(&mut ops, b, FRAC_PI_4, &mut is_clifford);
                push_rz(&mut ops, c, FRAC_PI_4, &mut is_clifford);
                ops.push(Op::H(c));
                ops.push(Op::Cx(a, b));
                push_rz(&mut ops, a, FRAC_PI_4, &mut is_clifford);
                push_rz(&mut ops, b, -FRAC_PI_4, &mut is_clifford);
                ops.push(Op::Cx(a, b));
            }
            other => bail!("unsupported gate '{other}'"),
        }
    }

    ensure!(n_qubits >= 1, "QASM circuit must declare at least one qreg");
    Ok(Circuit {
        n: n_qubits,
        ops,
        is_clifford,
    })
}

// ===== TIER 1: SHOOMAN (1960) / BATCHER (1974) BIT-SLICED STABILIZER TABLEAU =====

/// Vertically bit-sliced Clifford tableau (`64` rows processed per ALU instruction).
struct VerticalTableau {
    n: usize,
    r_words: usize,
    /// `x_col[q * r_words + w]`: X bits of qubit `q` across rows `64*w .. 64*w + 64`.
    x_col: Vec<u64>,
    z_col: Vec<u64>,
    /// Sign bits across rows `0..2n` (`1` = `-1`, `0` = `+1`).
    signs: Vec<u64>,
}

impl VerticalTableau {
    fn new(n: usize) -> Self {
        let r_words = (2 * n).div_ceil(64);
        let mut x_col = vec![0u64; n * r_words];
        let mut z_col = vec![0u64; n * r_words];
        for i in 0..n {
            // Destabilizer row i has X_i; stabilizer row n + i has Z_i.
            x_col[i * r_words + (i >> 6)] |= 1u64 << (i & 63);
            let sr = n + i;
            z_col[i * r_words + (sr >> 6)] |= 1u64 << (sr & 63);
        }
        Self {
            n,
            r_words,
            x_col,
            z_col,
            signs: vec![0u64; r_words],
        }
    }

    #[inline]
    fn apply_clifford(&mut self, op: Op) -> Result<()> {
        let rw = self.r_words;
        match op {
            Op::H(q) => {
                let off = q * rw;
                for w in 0..rw {
                    word_h(
                        &mut self.x_col[off + w],
                        &mut self.z_col[off + w],
                        &mut self.signs[w],
                    );
                }
            }
            Op::S(q) => {
                let off = q * rw;
                for w in 0..rw {
                    word_s(
                        self.x_col[off + w],
                        &mut self.z_col[off + w],
                        &mut self.signs[w],
                    );
                }
            }
            Op::Sdg(q) => {
                let off = q * rw;
                for w in 0..rw {
                    word_sdg(
                        self.x_col[off + w],
                        &mut self.z_col[off + w],
                        &mut self.signs[w],
                    );
                }
            }
            Op::X(q) => {
                let off = q * rw;
                for w in 0..rw {
                    self.signs[w] ^= self.z_col[off + w];
                }
            }
            Op::Z(q) => {
                let off = q * rw;
                for w in 0..rw {
                    self.signs[w] ^= self.x_col[off + w];
                }
            }
            Op::Y(q) => {
                let off = q * rw;
                for w in 0..rw {
                    self.signs[w] ^= self.x_col[off + w] ^ self.z_col[off + w];
                }
            }
            Op::Cx(c, t) => {
                let oc = c * rw;
                let ot = t * rw;
                for w in 0..rw {
                    let xc = self.x_col[oc + w];
                    let zt = self.z_col[ot + w];
                    let mut zc = self.z_col[oc + w];
                    let mut xt = self.x_col[ot + w];
                    word_cx(xc, &mut zc, &mut xt, zt, &mut self.signs[w]);
                    self.z_col[oc + w] = zc;
                    self.x_col[ot + w] = xt;
                }
            }
            Op::Cz(a, b) => {
                let oa = a * rw;
                let ob = b * rw;
                for w in 0..rw {
                    let xa = self.x_col[oa + w];
                    let xb = self.x_col[ob + w];
                    let mut za = self.z_col[oa + w];
                    let mut zb = self.z_col[ob + w];
                    word_cz(xa, &mut za, xb, &mut zb, &mut self.signs[w]);
                    self.z_col[oa + w] = za;
                    self.z_col[ob + w] = zb;
                }
            }
            Op::Swap(a, b) => {
                let oa = a * rw;
                let ob = b * rw;
                for w in 0..rw {
                    self.x_col.swap(oa + w, ob + w);
                    self.z_col.swap(oa + w, ob + w);
                }
            }
            _ => bail!("non-Clifford op passed to stabilizer backend"),
        }
        Ok(())
    }

    /// Dual-orientation Batcher (1974) + Eklundh (1972) SWAR transpose from vertical
    /// columns (`n x r_words`) to horizontal row form (`2n x q_words`).
    fn to_horizontal(&self) -> HorizontalTableau {
        let n = self.n;
        let q_words = n.div_ceil(64);
        let r_words = self.r_words;
        let mut rows = vec![PauliBits::IDENTITY; 2 * n];
        let mut signs = vec![false; 2 * n];
        for r in 0..(2 * n) {
            signs[r] = ((self.signs[r >> 6] >> (r & 63)) & 1) != 0;
        }

        let mut block_x = [0u64; 64];
        let mut block_z = [0u64; 64];
        for qb in 0..q_words {
            let q_start = qb * 64;
            let q_len = (n - q_start).min(64);
            for rb in 0..r_words {
                let r_start = rb * 64;
                let r_len = (2 * n - r_start).min(64);
                block_x.fill(0);
                block_z.fill(0);
                for qi in 0..q_len {
                    let q = q_start + qi;
                    block_x[qi] = self.x_col[q * r_words + rb];
                    block_z[qi] = self.z_col[q * r_words + rb];
                }
                transpose_64x64(&mut block_x);
                transpose_64x64(&mut block_z);
                for ri in 0..r_len {
                    rows[r_start + ri].x[qb] = block_x[ri];
                    rows[r_start + ri].z[qb] = block_z[ri];
                }
            }
        }
        HorizontalTableau {
            n,
            words: q_words,
            rows,
            signs,
        }
    }
}

struct HorizontalTableau {
    n: usize,
    words: usize,
    rows: Vec<PauliBits>,
    signs: Vec<bool>,
}

impl HorizontalTableau {
    #[inline]
    fn rowmul_slice(
        words: usize,
        dst: &mut PauliBits,
        dst_sign: &mut bool,
        src: &PauliBits,
        src_sign: bool,
    ) {
        let mut phase: u32 = if src_sign { 2 } else { 0 } + if *dst_sign { 2 } else { 0 };
        for w in 0..words {
            phase += pauli_mul_phase_word(src.x[w], src.z[w], dst.x[w], dst.z[w]);
            dst.x[w] ^= src.x[w];
            dst.z[w] ^= src.z[w];
        }
        *dst_sign = (phase & 2) != 0;
    }

    /// Exact expectation value `<psi | P | psi> in {-1, 0, +1}` using 64-way phase popcount.
    fn expectation_pauli(&self, p: &PauliBits) -> f64 {
        for i in 0..self.n {
            if self.rows[self.n + i].anticommutes(p, self.words) {
                return 0.0;
            }
        }
        let mut acc = PauliBits::IDENTITY;
        let mut phase: u32 = 0;
        for i in 0..self.n {
            if self.rows[i].anticommutes(p, self.words) {
                let s = self.n + i;
                if self.signs[s] {
                    phase += 2;
                }
                for w in 0..self.words {
                    phase += pauli_mul_phase_word(
                        acc.x[w],
                        acc.z[w],
                        self.rows[s].x[w],
                        self.rows[s].z[w],
                    );
                    acc.x[w] ^= self.rows[s].x[w];
                    acc.z[w] ^= self.rows[s].z[w];
                }
            }
        }
        debug_assert_eq!(acc, *p);
        if (phase & 2) != 0 {
            -1.0
        } else {
            1.0
        }
    }

    /// One-time canonical F_2 Gaussian elimination of the stabilizer group into an exact
    /// affine support subspace `x_0 + span(G_x[0..rank])`, enabling `O(n^2/64)` multi-shot
    /// sampling with ZERO per-shot tableau cloning!
    fn sample_shots(&self, shots: usize, seed: u64) -> BTreeMap<String, usize> {
        let n = self.n;
        let words = self.words;
        let mut s_rows: Vec<PauliBits> = self.rows[n..2 * n].to_vec();
        let mut s_signs: Vec<bool> = self.signs[n..2 * n].to_vec();

        // 1. Reduce X-block of stabilizers via exact 64-way rowmul (preserving pure-Z signs).
        let mut rank = 0usize;
        for q in 0..n {
            let piv = (rank..n).find(|&r| s_rows[r].get(q).0);
            if let Some(p) = piv {
                s_rows.swap(rank, p);
                s_signs.swap(rank, p);
                let src = s_rows[rank];
                let src_sign = s_signs[rank];
                for r in 0..n {
                    if r != rank && s_rows[r].get(q).0 {
                        Self::rowmul_slice(words, &mut s_rows[r], &mut s_signs[r], &src, src_sign);
                    }
                }
                rank += 1;
            }
        }

        // 2. Solve `Z * x_0 = s_signs[rank..n] (mod 2)` over F_2 via RREF for one coset shift `x_0`.
        let nz = n - rank;
        let mut z_mat: Vec<[u64; WORDS]> = (rank..n).map(|r| s_rows[r].z).collect();
        let mut rhs: Vec<bool> = s_signs[rank..n].to_vec();
        let mut piv_col: Vec<usize> = Vec::with_capacity(nz);
        let mut z_rank = 0usize;
        for q in 0..n {
            let w = q >> 6;
            let bit = 1u64 << (q & 63);
            let piv = (z_rank..nz).find(|&r| (z_mat[r][w] & bit) != 0);
            if let Some(p) = piv {
                z_mat.swap(z_rank, p);
                rhs.swap(z_rank, p);
                let prow = z_mat[z_rank];
                let prhs = rhs[z_rank];
                for r in 0..nz {
                    if r != z_rank && (z_mat[r][w] & bit) != 0 {
                        for k in 0..words {
                            z_mat[r][k] ^= prow[k];
                        }
                        rhs[r] ^= prhs;
                    }
                }
                piv_col.push(q);
                z_rank += 1;
            }
        }
        let mut x0 = [0u64; WORDS];
        for r in 0..z_rank {
            if rhs[r] {
                let q = piv_col[r];
                x0[q >> 6] |= 1u64 << (q & 63);
            }
        }

        // 3. Extract X-basis generators `G_x[0..rank]` and sample `shots` bitstrings in O(rank * words)!
        let gens: Vec<[u64; WORDS]> = (0..rank).map(|r| s_rows[r].x).collect();
        let mut rng = Pcg::new(seed);
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut buf = vec![b'0'; n];
        for _ in 0..shots {
            let mut x = x0;
            for g in &gens {
                if rng.uniform() < 0.5 {
                    for w in 0..words {
                        x[w] ^= g[w];
                    }
                }
            }
            for q in 0..n {
                buf[q] = if ((x[q >> 6] >> (q & 63)) & 1) != 0 {
                    b'1'
                } else {
                    b'0'
                };
            }
            let s = std::str::from_utf8(&buf).unwrap();
            if let Some(cnt) = counts.get_mut(s) {
                *cnt += 1;
            } else {
                counts.insert(s.to_owned(), 1);
            }
        }
        counts
    }
}

fn run_stabilizer(
    circuit: &Circuit,
    obs: Option<&[(f64, PauliBits)]>,
    shots: usize,
    seed: u64,
) -> Result<Value> {
    ensure!(
        circuit.is_clifford,
        "stabilizer backend requires a Clifford circuit"
    );
    let mut vtab = VerticalTableau::new(circuit.n);
    for &op in &circuit.ops {
        vtab.apply_clifford(op)?;
    }
    let htab = vtab.to_horizontal();
    let expectation = obs.map(|terms| {
        terms
            .iter()
            .map(|(c, p)| c * htab.expectation_pauli(p))
            .sum::<f64>()
    });
    let counts = htab.sample_shots(shots, seed);
    Ok(json!({
        "n": circuit.n,
        "gates": circuit.ops.len(),
        "method": "stabilizer",
        "expectation": expectation,
        "error_bound": 0.0,
        "counts": counts,
    }))
}

// ===== TIER 2: EXACT STATEVECTOR WITH PEEPHOLE FUSION & SPECIALIZED KERNELS =====

fn mul_2x2(b: [[C64; 2]; 2], a: [[C64; 2]; 2]) -> [[C64; 2]; 2] {
    [
        [
            b[0][0] * a[0][0] + b[0][1] * a[1][0],
            b[0][0] * a[0][1] + b[0][1] * a[1][1],
        ],
        [
            b[1][0] * a[0][0] + b[1][1] * a[1][0],
            b[1][0] * a[0][1] + b[1][1] * a[1][1],
        ],
    ]
}

fn gate_1q_matrix(op: Op) -> Option<(usize, [[C64; 2]; 2])> {
    let z = C64::new(0.0, 0.0);
    let o = C64::new(1.0, 0.0);
    let i = C64::new(0.0, 1.0);
    let s2 = FRAC_1_SQRT_2;
    Some(match op {
        Op::H(q) => (
            q,
            [
                [C64::new(s2, 0.0), C64::new(s2, 0.0)],
                [C64::new(s2, 0.0), C64::new(-s2, 0.0)],
            ],
        ),
        Op::X(q) => (q, [[z, o], [o, z]]),
        Op::Y(q) => (q, [[z, -i], [i, z]]),
        Op::Z(q) => (q, [[o, z], [z, -o]]),
        Op::S(q) => (q, [[o, z], [z, i]]),
        Op::Sdg(q) => (q, [[o, z], [z, -i]]),
        Op::Rx(q, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            (
                q,
                [
                    [C64::new(c, 0.0), C64::new(0.0, -s)],
                    [C64::new(0.0, -s), C64::new(c, 0.0)],
                ],
            )
        }
        Op::Ry(q, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            (
                q,
                [
                    [C64::new(c, 0.0), C64::new(-s, 0.0)],
                    [C64::new(s, 0.0), C64::new(c, 0.0)],
                ],
            )
        }
        Op::Rz(q, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            (q, [[C64::new(c, -s), z], [z, C64::new(c, s)]])
        }
        _ => return None,
    })
}

fn gate_2q_matrix(op: Op) -> Option<(usize, usize, [[C64; 4]; 4])> {
    let z = C64::new(0.0, 0.0);
    let o = C64::new(1.0, 0.0);
    let mut m = [[z; 4]; 4];
    Some(match op {
        Op::Cx(a, b) => {
            m[0][0] = o;
            m[1][1] = o;
            m[2][3] = o;
            m[3][2] = o;
            (a, b, m)
        }
        Op::Cz(a, b) => {
            m[0][0] = o;
            m[1][1] = o;
            m[2][2] = o;
            m[3][3] = -o;
            (a, b, m)
        }
        Op::Swap(a, b) => {
            m[0][0] = o;
            m[1][2] = o;
            m[2][1] = o;
            m[3][3] = o;
            (a, b, m)
        }
        Op::Rzz(a, b, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let em = C64::new(c, -s);
            let ep = C64::new(c, s);
            m[0][0] = em;
            m[1][1] = ep;
            m[2][2] = ep;
            m[3][3] = em;
            (a, b, m)
        }
        Op::Rxx(a, b, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let rc = C64::new(c, 0.0);
            let is = C64::new(0.0, -s);
            m[0][0] = rc;
            m[0][3] = is;
            m[1][1] = rc;
            m[1][2] = is;
            m[2][1] = is;
            m[2][2] = rc;
            m[3][0] = is;
            m[3][3] = rc;
            (a, b, m)
        }
        Op::Ryy(a, b, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let rc = C64::new(c, 0.0);
            let pis = C64::new(0.0, s);
            let mis = C64::new(0.0, -s);
            m[0][0] = rc;
            m[0][3] = pis;
            m[1][1] = rc;
            m[1][2] = mis;
            m[2][1] = mis;
            m[2][2] = rc;
            m[3][0] = pis;
            m[3][3] = rc;
            (a, b, m)
        }
        _ => return None,
    })
}

#[inline]
fn apply_1q_mat(state: &mut [C64], q: usize, u: [[C64; 2]; 2]) {
    let bit = 1usize << q;
    let step = bit << 1;
    let (u00, u01, u10, u11) = (u[0][0], u[0][1], u[1][0], u[1][1]);
    for base in (0..state.len()).step_by(step) {
        let (lo, hi) = state[base..base + step].split_at_mut(bit);
        for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
            let v0 = *a0;
            let v1 = *a1;
            *a0 = u00 * v0 + u01 * v1;
            *a1 = u10 * v0 + u11 * v1;
        }
    }
}

#[inline]
fn apply_1q_fast(state: &mut [C64], op: Op) {
    match op {
        Op::H(q) => {
            let bit = 1usize << q;
            let step = bit << 1;
            for base in (0..state.len()).step_by(step) {
                let (lo, hi) = state[base..base + step].split_at_mut(bit);
                for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                    let v0 = *a0;
                    let v1 = *a1;
                    *a0 = (v0 + v1) * FRAC_1_SQRT_2;
                    *a1 = (v0 - v1) * FRAC_1_SQRT_2;
                }
            }
        }
        Op::X(q) => {
            let bit = 1usize << q;
            let step = bit << 1;
            for base in (0..state.len()).step_by(step) {
                let (lo, hi) = state[base..base + step].split_at_mut(bit);
                lo.swap_with_slice(hi);
            }
        }
        Op::Z(q) => {
            let bit = 1usize << q;
            let step = bit << 1;
            for base in (0..state.len()).step_by(step) {
                for a1 in &mut state[base + bit..base + step] {
                    *a1 = -*a1;
                }
            }
        }
        Op::S(q) => {
            let bit = 1usize << q;
            let step = bit << 1;
            for base in (0..state.len()).step_by(step) {
                for a1 in &mut state[base + bit..base + step] {
                    *a1 = C64::new(-a1.im, a1.re);
                }
            }
        }
        Op::Sdg(q) => {
            let bit = 1usize << q;
            let step = bit << 1;
            for base in (0..state.len()).step_by(step) {
                for a1 in &mut state[base + bit..base + step] {
                    *a1 = C64::new(a1.im, -a1.re);
                }
            }
        }
        Op::Rz(q, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let em = C64::new(c, -s);
            let ep = C64::new(c, s);
            let bit = 1usize << q;
            let step = bit << 1;
            for base in (0..state.len()).step_by(step) {
                let (lo, hi) = state[base..base + step].split_at_mut(bit);
                for a0 in lo {
                    *a0 *= em;
                }
                for a1 in hi {
                    *a1 *= ep;
                }
            }
        }
        Op::Rx(q, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let bit = 1usize << q;
            let step = bit << 1;
            for base in (0..state.len()).step_by(step) {
                let (lo, hi) = state[base..base + step].split_at_mut(bit);
                for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                    let v0 = *a0;
                    let v1 = *a1;
                    *a0 = C64::new(c * v0.re + s * v1.im, c * v0.im - s * v1.re);
                    *a1 = C64::new(c * v1.re + s * v0.im, c * v1.im - s * v0.re);
                }
            }
        }
        Op::Ry(q, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let bit = 1usize << q;
            let step = bit << 1;
            for base in (0..state.len()).step_by(step) {
                let (lo, hi) = state[base..base + step].split_at_mut(bit);
                for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                    let v0 = *a0;
                    let v1 = *a1;
                    *a0 = v0 * c - v1 * s;
                    *a1 = v0 * s + v1 * c;
                }
            }
        }
        _ => {
            if let Some((q, u)) = gate_1q_matrix(op) {
                apply_1q_mat(state, q, u);
            }
        }
    }
}

/// Branchless strided 2-qubit gate application (zero wasted iterations — visits each
/// 4-tuple `(i00, i01, i10, i11)` exactly once!).
#[inline]
fn apply_2q_fast(state: &mut [C64], op: Op) {
    let dim = state.len();
    match op {
        Op::Cx(c, t) => {
            let (lo, hi) = if c < t { (c, t) } else { (t, c) };
            let lo_b = 1usize << lo;
            let hi_b = 1usize << hi;
            let cb = 1usize << c;
            let tb = 1usize << t;
            for b_hi in (0..dim).step_by(hi_b << 1) {
                for b_lo in (b_hi..b_hi + hi_b).step_by(lo_b << 1) {
                    for off in 0..lo_b {
                        let i10 = (b_lo + off) | cb;
                        state.swap(i10, i10 | tb);
                    }
                }
            }
        }
        Op::Cz(a, b) => {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let lo_b = 1usize << lo;
            let hi_b = 1usize << hi;
            let mask = lo_b | hi_b;
            for b_hi in (0..dim).step_by(hi_b << 1) {
                for b_lo in (b_hi..b_hi + hi_b).step_by(lo_b << 1) {
                    for off in 0..lo_b {
                        let idx = (b_lo + off) | mask;
                        state[idx] = -state[idx];
                    }
                }
            }
        }
        Op::Swap(a, b) => {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let lo_b = 1usize << lo;
            let hi_b = 1usize << hi;
            for b_hi in (0..dim).step_by(hi_b << 1) {
                for b_lo in (b_hi..b_hi + hi_b).step_by(lo_b << 1) {
                    for off in 0..lo_b {
                        let i00 = b_lo + off;
                        state.swap(i00 | lo_b, i00 | hi_b);
                    }
                }
            }
        }
        Op::Rzz(a, b, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let em = C64::new(c, -s);
            let ep = C64::new(c, s);
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let lo_b = 1usize << lo;
            let hi_b = 1usize << hi;
            for b_hi in (0..dim).step_by(hi_b << 1) {
                for b_lo in (b_hi..b_hi + hi_b).step_by(lo_b << 1) {
                    for off in 0..lo_b {
                        let i00 = b_lo + off;
                        state[i00] *= em;
                        state[i00 | lo_b] *= ep;
                        state[i00 | hi_b] *= ep;
                        state[i00 | lo_b | hi_b] *= em;
                    }
                }
            }
        }
        Op::Rxx(a, b, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let lo_b = 1usize << lo;
            let hi_b = 1usize << hi;
            for b_hi in (0..dim).step_by(hi_b << 1) {
                for b_lo in (b_hi..b_hi + hi_b).step_by(lo_b << 1) {
                    for off in 0..lo_b {
                        let i00 = b_lo + off;
                        let i01 = i00 | lo_b;
                        let i10 = i00 | hi_b;
                        let i11 = i01 | hi_b;
                        let (v00, v01, v10, v11) = (state[i00], state[i01], state[i10], state[i11]);
                        state[i00] = C64::new(c * v00.re + s * v11.im, c * v00.im - s * v11.re);
                        state[i11] = C64::new(c * v11.re + s * v00.im, c * v11.im - s * v00.re);
                        state[i01] = C64::new(c * v01.re + s * v10.im, c * v01.im - s * v10.re);
                        state[i10] = C64::new(c * v10.re + s * v01.im, c * v10.im - s * v01.re);
                    }
                }
            }
        }
        Op::Ryy(a, b, t) => {
            let (s, c) = (0.5 * t).sin_cos();
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let lo_b = 1usize << lo;
            let hi_b = 1usize << hi;
            for b_hi in (0..dim).step_by(hi_b << 1) {
                for b_lo in (b_hi..b_hi + hi_b).step_by(lo_b << 1) {
                    for off in 0..lo_b {
                        let i00 = b_lo + off;
                        let i01 = i00 | lo_b;
                        let i10 = i00 | hi_b;
                        let i11 = i01 | hi_b;
                        let (v00, v01, v10, v11) = (state[i00], state[i01], state[i10], state[i11]);
                        state[i00] = C64::new(c * v00.re - s * v11.im, c * v00.im + s * v11.re);
                        state[i11] = C64::new(c * v11.re - s * v00.im, c * v11.im + s * v00.re);
                        state[i01] = C64::new(c * v01.re + s * v10.im, c * v01.im - s * v10.re);
                        state[i10] = C64::new(c * v10.re + s * v01.im, c * v10.im - s * v01.re);
                    }
                }
            }
        }
        _ => {}
    }
}

enum FusedOp {
    Single(Op),
    Fused1q(usize, [[C64; 2]; 2]),
    Two(Op),
}

/// Peephole circuit optimizer for statevector execution:
/// - Fuses `CX(c, t); Rz(t, theta); CX(c, t)` into a single diagonal `Rzz(c, t, theta)`!
/// - Fuses consecutive 1-qubit gates on the same qubit into a single 2x2 unitary.
fn fuse_ops_for_statevector(n: usize, ops: &[Op]) -> Vec<FusedOp> {
    // Pass 1: peephole `CX(c, t); Rz/Z/S/Sdg(t); CX(c, t) -> Rzz(c, t, theta)`
    let mut pass1: Vec<Op> = Vec::with_capacity(ops.len());
    let mut i = 0usize;
    while i < ops.len() {
        if i + 2 < ops.len() {
            if let (Op::Cx(c1, t1), mid, Op::Cx(c2, t2)) = (ops[i], ops[i + 1], ops[i + 2]) {
                if c1 == c2 && t1 == t2 {
                    let angle = match mid {
                        Op::Rz(q, th) if q == t1 => Some(th),
                        Op::Z(q) if q == t1 => Some(PI),
                        Op::S(q) if q == t1 => Some(FRAC_PI_2),
                        Op::Sdg(q) if q == t1 => Some(-FRAC_PI_2),
                        _ => None,
                    };
                    if let Some(th) = angle {
                        pass1.push(Op::Rzz(c1, t1, th));
                        i += 3;
                        continue;
                    }
                }
            }
        }
        pass1.push(ops[i]);
        i += 1;
    }

    // Pass 2: defer and fuse adjacent 1q gates per qubit until a 2q gate touches that qubit.
    type Pending1q = Option<(Op, [[C64; 2]; 2], usize)>;
    let mut pending: Vec<Pending1q> = vec![None; n];
    let mut out = Vec::with_capacity(pass1.len());
    let flush = |q: usize, pending: &mut [Pending1q], out: &mut Vec<FusedOp>| {
        if let Some((first_op, mat, count)) = pending[q].take() {
            if count == 1 {
                out.push(FusedOp::Single(first_op));
            } else {
                out.push(FusedOp::Fused1q(q, mat));
            }
        }
    };
    for op in pass1 {
        if let Some((q, m)) = gate_1q_matrix(op) {
            match pending[q] {
                None => pending[q] = Some((op, m, 1)),
                Some((first_op, cur, cnt)) => {
                    pending[q] = Some((first_op, mul_2x2(m, cur), cnt + 1));
                }
            }
        } else {
            let (a, b) = match op {
                Op::Cx(a, b)
                | Op::Cz(a, b)
                | Op::Swap(a, b)
                | Op::Rxx(a, b, _)
                | Op::Ryy(a, b, _)
                | Op::Rzz(a, b, _) => (a, b),
                _ => unreachable!(),
            };
            flush(a, &mut pending, &mut out);
            flush(b, &mut pending, &mut out);
            out.push(FusedOp::Two(op));
        }
    }
    for q in 0..n {
        flush(q, &mut pending, &mut out);
    }
    out
}

fn statevector_expect_pauli(state: &[C64], probs: &[f64], p: &PauliBits) -> f64 {
    let xm = p.x[0] as usize;
    let zm = p.z[0] as usize;
    if xm == 0 {
        if zm == 0 {
            return probs.iter().sum();
        }
        let mut sum = 0.0;
        for (ket, &pr) in probs.iter().enumerate() {
            if (ket & zm).count_ones() & 1 == 0 {
                sum += pr;
            } else {
                sum -= pr;
            }
        }
        return sum;
    }
    let y_cnt = (xm & zm).count_ones();
    let mut sum = 0.0;
    // Pair `(ket, bra = ket ^ xm)` once each (`ket < bra`), halving work!
    for ket in 0..state.len() {
        let bra = ket ^ xm;
        if ket > bra {
            continue;
        }
        let prod = state[bra].conj() * state[ket];
        let z_parity = (ket & zm).count_ones();
        let val = match (y_cnt + 2 * z_parity) & 3 {
            0 => prod.re,
            1 => -prod.im,
            2 => -prod.re,
            _ => prod.im,
        };
        sum += 2.0 * val;
    }
    sum
}

fn run_statevector(
    circuit: &Circuit,
    obs: Option<&[(f64, PauliBits)]>,
    shots: usize,
    seed: u64,
) -> Result<Value> {
    ensure!(
        circuit.n <= MAX_STATEVECTOR_QUBITS,
        "statevector backend supports at most {MAX_STATEVECTOR_QUBITS} qubits"
    );
    let dim = 1usize << circuit.n;
    let mut state = vec![C64::new(0.0, 0.0); dim];
    state[0] = C64::new(1.0, 0.0);
    let fused = fuse_ops_for_statevector(circuit.n, &circuit.ops);
    for fop in fused {
        match fop {
            FusedOp::Single(op) => apply_1q_fast(&mut state, op),
            FusedOp::Fused1q(q, u) => apply_1q_mat(&mut state, q, u),
            FusedOp::Two(op) => apply_2q_fast(&mut state, op),
        }
    }

    // Compute Born probabilities ONCE and reuse for BOTH diagonal observables AND CDF sampling.
    let mut probs = Vec::with_capacity(dim);
    let mut cdf = Vec::with_capacity(dim);
    let mut acc = 0.0;
    for amp in &state {
        let pr = amp.norm_sqr();
        probs.push(pr);
        acc += pr;
        cdf.push(acc);
    }

    let expectation = obs.map(|terms| {
        terms
            .iter()
            .map(|(c, p)| c * statevector_expect_pauli(&state, &probs, p))
            .sum::<f64>()
    });

    let mut rng = Pcg::new(seed);
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut buf = vec![b'0'; circuit.n];
    for _ in 0..shots {
        let r = rng.uniform() * acc;
        let idx = cdf.partition_point(|&c| c < r).min(dim - 1);
        for (q, byte) in buf.iter_mut().enumerate() {
            *byte = if (idx >> q) & 1 == 1 { b'1' } else { b'0' };
        }
        let s = std::str::from_utf8(&buf).unwrap();
        if let Some(cnt) = counts.get_mut(s) {
            *cnt += 1;
        } else {
            counts.insert(s.to_owned(), 1);
        }
    }

    Ok(json!({
        "n": circuit.n,
        "gates": circuit.ops.len(),
        "method": "statevector",
        "expectation": expectation,
        "error_bound": 0.0,
        "counts": counts,
    }))
}

// ===== TIER 3: SPARSE PAULI PROPAGATION (CAUSAL LIGHT-CONE + IN-PLACE CLIFFORDS) =====

#[inline]
fn support_has(sup: &[u64; WORDS], q: usize) -> bool {
    (sup[q >> 6] & (1u64 << (q & 63))) != 0
}

#[inline]
fn support_set(sup: &mut [u64; WORDS], q: usize) {
    sup[q >> 6] |= 1u64 << (q & 63);
}

#[inline]
fn rotate_pauli_1q_precomp(
    p: &PauliBits,
    q: usize,
    gx: bool,
    gz: bool,
    sin_t: f64,
    cos_t: f64,
) -> Option<(PauliBits, f64, f64)> {
    let (px, pz) = p.get(q);
    if !((gx && pz) ^ (gz && px)) {
        return None;
    }
    let mut next = *p;
    let phase = (1 + pauli_mul_phase(gx, gz, px, pz)) & 3;
    next.set(q, gx ^ px, gz ^ pz);
    let sign = if phase == 2 { -1.0 } else { 1.0 };
    Some((next, cos_t, sign * sin_t))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn rotate_pauli_2q_precomp(
    p: &PauliBits,
    a: usize,
    gax: bool,
    gaz: bool,
    b: usize,
    gbx: bool,
    gbz: bool,
    sin_t: f64,
    cos_t: f64,
) -> Option<(PauliBits, f64, f64)> {
    let (pax, paz) = p.get(a);
    let (pbx, pbz) = p.get(b);
    let anti = ((gax && paz) ^ (gaz && pax)) ^ ((gbx && pbz) ^ (gbz && pbx));
    if !anti {
        return None;
    }
    let mut next = *p;
    let phase = (1 + pauli_mul_phase(gax, gaz, pax, paz) + pauli_mul_phase(gbx, gbz, pbx, pbz)) & 3;
    next.set(a, gax ^ pax, gaz ^ paz);
    next.set(b, gbx ^ pbx, gbz ^ pbz);
    let sign = if phase == 2 { -1.0 } else { 1.0 };
    Some((next, cos_t, sign * sin_t))
}

/// Generic active-word Sparse Pauli Propagation loop (`W = 1` for `<= 64` qubits,
/// `W = 2` for `<= 128`, `W = 8` for `<= 512`).
fn run_pauli_w<const W: usize>(
    circuit: &Circuit,
    obs: &[(f64, PauliBits)],
    truncation: f64,
    max_terms: usize,
) -> (f64, f64, usize) {
    let mut combine: FxHashMap<CompactPauli<W>, f64> = FxHashMap::default();
    let to_key = |p: &PauliBits| -> CompactPauli<W> {
        let mut x = [0u64; W];
        let mut z = [0u64; W];
        x.copy_from_slice(&p.x[..W]);
        z.copy_from_slice(&p.z[..W]);
        CompactPauli { x, z }
    };
    let from_key = |k: CompactPauli<W>| -> PauliBits {
        let mut p = PauliBits::IDENTITY;
        p.x[..W].copy_from_slice(&k.x);
        p.z[..W].copy_from_slice(&k.z);
        p
    };

    for &(c, p) in obs {
        *combine.entry(to_key(&p)).or_insert(0.0) += c;
    }
    let mut terms: Vec<(PauliBits, f64)> = combine
        .drain()
        .filter(|&(_, c)| c.abs() > 0.0)
        .map(|(k, c)| (from_key(k), c))
        .collect();
    let mut support = [0u64; WORDS];
    for (p, _) in &terms {
        for w in 0..W {
            support[w] |= p.x[w] | p.z[w];
        }
    }
    let mut discarded_l1 = 0.0f64;

    for &op in circuit.ops.iter().rev() {
        // Fast backward causal light-cone gate skip in O(1)!
        match op {
            Op::H(q)
            | Op::S(q)
            | Op::Sdg(q)
            | Op::X(q)
            | Op::Y(q)
            | Op::Z(q)
            | Op::Rx(q, _)
            | Op::Ry(q, _)
            | Op::Rz(q, _) => {
                if !support_has(&support, q) {
                    continue;
                }
            }
            Op::Cx(a, b)
            | Op::Cz(a, b)
            | Op::Swap(a, b)
            | Op::Rxx(a, b, _)
            | Op::Ryy(a, b, _)
            | Op::Rzz(a, b, _) => {
                if !support_has(&support, a) && !support_has(&support, b) {
                    continue;
                }
            }
        }

        // Bijective Clifford & Pauli gates update `terms` 100% IN PLACE (zero hashing!).
        match op {
            Op::H(q) => {
                for (p, c) in &mut terms {
                    let (x, z) = p.get(q);
                    let (nx, nz, flip) = conjugate_h(x, z);
                    p.set(q, nx, nz);
                    if flip {
                        *c = -*c;
                    }
                }
                continue;
            }
            Op::S(q) => {
                for (p, c) in &mut terms {
                    let (x, z) = p.get(q);
                    let (nx, nz, flip) = conjugate_sdg(x, z);
                    p.set(q, nx, nz);
                    if flip {
                        *c = -*c;
                    }
                }
                continue;
            }
            Op::Sdg(q) => {
                for (p, c) in &mut terms {
                    let (x, z) = p.get(q);
                    let (nx, nz, flip) = conjugate_s(x, z);
                    p.set(q, nx, nz);
                    if flip {
                        *c = -*c;
                    }
                }
                continue;
            }
            Op::X(q) => {
                for (p, c) in &mut terms {
                    if p.get(q).1 {
                        *c = -*c;
                    }
                }
                continue;
            }
            Op::Z(q) => {
                for (p, c) in &mut terms {
                    if p.get(q).0 {
                        *c = -*c;
                    }
                }
                continue;
            }
            Op::Y(q) => {
                for (p, c) in &mut terms {
                    let (x, z) = p.get(q);
                    if x ^ z {
                        *c = -*c;
                    }
                }
                continue;
            }
            Op::Cx(a, b) => {
                for (p, c) in &mut terms {
                    let (xa, za) = p.get(a);
                    let (xb, zb) = p.get(b);
                    let (nxa, nza, nxb, nzb, flip) = conjugate_cx(xa, za, xb, zb);
                    p.set(a, nxa, nza);
                    p.set(b, nxb, nzb);
                    if flip {
                        *c = -*c;
                    }
                }
                support_set(&mut support, a);
                support_set(&mut support, b);
                continue;
            }
            Op::Cz(a, b) => {
                for (p, c) in &mut terms {
                    let (xa, za) = p.get(a);
                    let (xb, zb) = p.get(b);
                    let (nxa, nza, nxb, nzb, flip) = conjugate_cz(xa, za, xb, zb);
                    p.set(a, nxa, nza);
                    p.set(b, nxb, nzb);
                    if flip {
                        *c = -*c;
                    }
                }
                support_set(&mut support, a);
                support_set(&mut support, b);
                continue;
            }
            Op::Swap(a, b) => {
                for (p, _) in &mut terms {
                    let pa = p.get(a);
                    let pb = p.get(b);
                    p.set(a, pb.0, pb.1);
                    p.set(b, pa.0, pa.1);
                }
                support_set(&mut support, a);
                support_set(&mut support, b);
                continue;
            }
            _ => {}
        }

        // Non-Clifford rotations: hoist sin_cos ONCE and combine in reusable active-word FxHashMap.
        combine.clear();
        combine.reserve(terms.len() * 2);
        match op {
            Op::Rx(q, t) => {
                let (s, co) = t.sin_cos();
                for &(p, c) in &terms {
                    if let Some((qb, w0, w1)) = rotate_pauli_1q_precomp(&p, q, true, false, s, co) {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c * w0;
                        *combine.entry(to_key(&qb)).or_insert(0.0) += c * w1;
                    } else {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c;
                    }
                }
            }
            Op::Ry(q, t) => {
                let (s, co) = t.sin_cos();
                for &(p, c) in &terms {
                    if let Some((qb, w0, w1)) = rotate_pauli_1q_precomp(&p, q, true, true, s, co) {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c * w0;
                        *combine.entry(to_key(&qb)).or_insert(0.0) += c * w1;
                    } else {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c;
                    }
                }
            }
            Op::Rz(q, t) => {
                let (s, co) = t.sin_cos();
                for &(p, c) in &terms {
                    if let Some((qb, w0, w1)) = rotate_pauli_1q_precomp(&p, q, false, true, s, co) {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c * w0;
                        *combine.entry(to_key(&qb)).or_insert(0.0) += c * w1;
                    } else {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c;
                    }
                }
            }
            Op::Rxx(a, b, t) => {
                let (s, co) = t.sin_cos();
                support_set(&mut support, a);
                support_set(&mut support, b);
                for &(p, c) in &terms {
                    if let Some((qb, w0, w1)) =
                        rotate_pauli_2q_precomp(&p, a, true, false, b, true, false, s, co)
                    {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c * w0;
                        *combine.entry(to_key(&qb)).or_insert(0.0) += c * w1;
                    } else {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c;
                    }
                }
            }
            Op::Ryy(a, b, t) => {
                let (s, co) = t.sin_cos();
                support_set(&mut support, a);
                support_set(&mut support, b);
                for &(p, c) in &terms {
                    if let Some((qb, w0, w1)) =
                        rotate_pauli_2q_precomp(&p, a, true, true, b, true, true, s, co)
                    {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c * w0;
                        *combine.entry(to_key(&qb)).or_insert(0.0) += c * w1;
                    } else {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c;
                    }
                }
            }
            Op::Rzz(a, b, t) => {
                let (s, co) = t.sin_cos();
                support_set(&mut support, a);
                support_set(&mut support, b);
                for &(p, c) in &terms {
                    if let Some((qb, w0, w1)) =
                        rotate_pauli_2q_precomp(&p, a, false, true, b, false, true, s, co)
                    {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c * w0;
                        *combine.entry(to_key(&qb)).or_insert(0.0) += c * w1;
                    } else {
                        *combine.entry(to_key(&p)).or_insert(0.0) += c;
                    }
                }
            }
            _ => unreachable!(),
        }

        terms.clear();
        for (k, c) in combine.drain() {
            let a = c.abs();
            if a < truncation {
                discarded_l1 += a;
            } else {
                terms.push((from_key(k), c));
            }
        }
        if terms.len() > max_terms {
            // O(T) selection instead of O(T log T) full sort.
            terms.select_nth_unstable_by(max_terms, |a, b| b.1.abs().total_cmp(&a.1.abs()));
            for &(_, c) in &terms[max_terms..] {
                discarded_l1 += c.abs();
            }
            terms.truncate(max_terms);
        }
    }

    let expectation: f64 = terms
        .iter()
        .filter(|(p, _)| p.is_diagonal(W))
        .map(|&(_, c)| c)
        .sum();
    (expectation, discarded_l1, terms.len())
}

fn run_pauli(
    circuit: &Circuit,
    obs: Option<&[(f64, PauliBits)]>,
    truncation: f64,
    max_terms: usize,
) -> Result<Value> {
    let obs = obs.context("pauli backend requires an observable")?;
    let (expectation, discarded_l1, retained) = if circuit.n <= 64 {
        run_pauli_w::<1>(circuit, obs, truncation, max_terms)
    } else if circuit.n <= 128 {
        run_pauli_w::<2>(circuit, obs, truncation, max_terms)
    } else {
        run_pauli_w::<8>(circuit, obs, truncation, max_terms)
    };

    Ok(json!({
        "n": circuit.n,
        "gates": circuit.ops.len(),
        "method": "pauli",
        "expectation": expectation,
        "error_bound": discarded_l1,
        "terms_retained": retained,
        "counts": null,
    }))
}

// ===== TIER 4: 1D MATRIX PRODUCT STATE (PERMUTATION-TRACKED + DIRECT THETA) =====

#[derive(Clone)]
pub(crate) struct Site {
    pub(crate) chi_l: usize,
    pub(crate) chi_r: usize,
    /// Two matrices `[s=0, s=1]`, each `chi_l x chi_r`.
    pub(crate) data: [DMatrix<C64>; 2],
}

pub(crate) struct Mps {
    pub(crate) sites: Vec<Site>,
    pub(crate) max_bond: usize,
    pub(crate) discarded_weight: f64,
    /// Logical qubit `q` currently resides at physical MPS site `q2s[q]`.
    q2s: Vec<usize>,
    /// Physical MPS site `s` currently holds logical qubit `s2q[s]`.
    s2q: Vec<usize>,
}

impl Mps {
    pub(crate) fn product_zero(n: usize, max_bond: usize) -> Self {
        let mut sites = Vec::with_capacity(n);
        for _ in 0..n {
            sites.push(Site {
                chi_l: 1,
                chi_r: 1,
                data: [
                    DMatrix::from_element(1, 1, C64::new(1.0, 0.0)),
                    DMatrix::from_element(1, 1, C64::new(0.0, 0.0)),
                ],
            });
        }
        Self {
            sites,
            max_bond,
            discarded_weight: 0.0,
            q2s: (0..n).collect(),
            s2q: (0..n).collect(),
        }
    }

    pub(crate) fn apply_1q(&mut self, q: usize, u: [[C64; 2]; 2]) {
        let site_idx = self.q2s[q];
        let s = &mut self.sites[site_idx];
        let a0 = &s.data[0];
        let a1 = &s.data[1];
        let b0 = a0 * u[0][0] + a1 * u[0][1];
        let b1 = a0 * u[1][0] + a1 * u[1][1];
        s.data = [b0, b1];
    }

    /// Apply a 2-qubit unitary `u` to adjacent physical sites `(i, i+1)` and SVD-truncate.
    /// Accumulates directly into `theta` (eliminating 4 intermediate `DMatrix` allocations).
    pub(crate) fn apply_adjacent_2q(&mut self, i: usize, u: [[C64; 4]; 4]) {
        let chi_l = self.sites[i].chi_l;
        let chi_r = self.sites[i + 1].chi_r;

        let t00 = &self.sites[i].data[0] * &self.sites[i + 1].data[0];
        let t01 = &self.sites[i].data[0] * &self.sites[i + 1].data[1];
        let t10 = &self.sites[i].data[1] * &self.sites[i + 1].data[0];
        let t11 = &self.sites[i].data[1] * &self.sites[i + 1].data[1];
        let raw = [&t00, &t01, &t10, &t11];

        let mut theta = DMatrix::<C64>::zeros(2 * chi_l, 2 * chi_r);
        for (out_idx, row) in u.iter().enumerate() {
            let s0 = out_idx >> 1;
            let s1 = out_idx & 1;
            let r_off = s0 * chi_l;
            let c_off = s1 * chi_r;
            for (in_idx, &coeff) in row.iter().enumerate() {
                if coeff.norm_sqr() > 0.0 {
                    let src = raw[in_idx];
                    for c in 0..chi_r {
                        for r in 0..chi_l {
                            theta[(r_off + r, c_off + c)] += src[(r, c)] * coeff;
                        }
                    }
                }
            }
        }

        let svd = theta.svd(true, true);
        let u_mat = svd.u.expect("SVD computes U");
        let vt_mat = svd.v_t.expect("SVD computes V^T");
        let svals = &svd.singular_values;

        let mut keep = 0usize;
        for &sv in svals.iter() {
            if sv > 1e-13 && keep < self.max_bond {
                keep += 1;
            }
        }
        keep = keep.max(1);
        for &sv in svals.iter().skip(keep) {
            self.discarded_weight += sv * sv;
        }
        let kept_norm: f64 = svals.iter().take(keep).map(|s| s * s).sum::<f64>().sqrt();
        let inv_norm = if kept_norm > 1e-15 {
            1.0 / kept_norm
        } else {
            1.0
        };

        let mut l0 = DMatrix::<C64>::zeros(chi_l, keep);
        let mut l1 = DMatrix::<C64>::zeros(chi_l, keep);
        let mut r0 = DMatrix::<C64>::zeros(keep, chi_r);
        let mut r1 = DMatrix::<C64>::zeros(keep, chi_r);
        for k in 0..keep {
            let sq = (svals[k] * inv_norm).sqrt();
            for r in 0..chi_l {
                l0[(r, k)] = u_mat[(r, k)] * sq;
                l1[(r, k)] = u_mat[(chi_l + r, k)] * sq;
            }
            for c in 0..chi_r {
                r0[(k, c)] = vt_mat[(k, c)] * sq;
                r1[(k, c)] = vt_mat[(k, chi_r + c)] * sq;
            }
        }
        self.sites[i] = Site {
            chi_l,
            chi_r: keep,
            data: [l0, l1],
        };
        self.sites[i + 1] = Site {
            chi_l: keep,
            chi_r,
            data: [r0, r1],
        };
    }

    fn swap_physical(&mut self, i: usize, swap_m: [[C64; 4]; 4]) {
        self.apply_adjacent_2q(i, swap_m);
        let qa = self.s2q[i];
        let qb = self.s2q[i + 1];
        self.s2q.swap(i, i + 1);
        self.q2s[qa] = i + 1;
        self.q2s[qb] = i;
    }

    /// Apply 2-qubit gate on logical qubits `(a, b)` using permutation tracking: moves the
    /// two qubits adjacent WITHOUT swapping back (halving O(chi^3) SWAP SVDs!).
    pub(crate) fn apply_2q(&mut self, a: usize, b: usize, u: [[C64; 4]; 4]) {
        let sa = self.q2s[a];
        let sb = self.q2s[b];
        let (lo, hi, swapped) = if sa < sb {
            (sa, sb, false)
        } else {
            (sb, sa, true)
        };
        let eff_u = if swapped {
            let perm = [0, 2, 1, 3];
            let mut m = [[C64::new(0.0, 0.0); 4]; 4];
            for r in 0..4 {
                for c in 0..4 {
                    m[perm[r]][perm[c]] = u[r][c];
                }
            }
            m
        } else {
            u
        };
        if hi > lo + 1 {
            let (_, _, swap_m) = gate_2q_matrix(Op::Swap(0, 1)).unwrap();
            // Meet in the middle to minimize total bond swaps.
            let mid = (lo + hi) / 2;
            for k in lo..mid {
                self.swap_physical(k, swap_m);
            }
            for k in (mid + 1..hi).rev() {
                self.swap_physical(k, swap_m);
            }
            self.apply_adjacent_2q(mid, eff_u);
        } else {
            self.apply_adjacent_2q(lo, eff_u);
        }
    }

    /// Bring the MPS into exact right-canonical form via Householder QR from right to left
    /// and normalize site 0. Afterwards every site `q >= 1` satisfies
    /// `sum_s B_q[s] B_q[s]^dagger = I`, so sampling uses `O(chi)` norm checks (`v.norm_squared()`)
    /// and local Pauli expectations truncate at `last_active_site`.
    pub(crate) fn right_canonicalize(&mut self) {
        let n = self.sites.len();
        for q in (1..n).rev() {
            let chi_l = self.sites[q].chi_l;
            let chi_r = self.sites[q].chi_r;
            let mut mh = DMatrix::<C64>::zeros(2 * chi_r, chi_l);
            for r in 0..chi_l {
                for c in 0..chi_r {
                    mh[(c, r)] = self.sites[q].data[0][(r, c)].conj();
                    mh[(chi_r + c, r)] = self.sites[q].data[1][(r, c)].conj();
                }
            }
            let qr = mh.qr();
            let q_mat = qr.q();
            let r_mat = qr.r();
            let keep = q_mat.ncols().min(self.max_bond).max(1);
            let rh = r_mat.rows(0, keep).adjoint();
            let mut r0 = DMatrix::<C64>::zeros(keep, chi_r);
            let mut r1 = DMatrix::<C64>::zeros(keep, chi_r);
            for k in 0..keep {
                for c in 0..chi_r {
                    r0[(k, c)] = q_mat[(c, k)].conj();
                    r1[(k, c)] = q_mat[(chi_r + c, k)].conj();
                }
            }
            self.sites[q] = Site {
                chi_l: keep,
                chi_r,
                data: [r0, r1],
            };
            let p0 = &self.sites[q - 1].data[0] * &rh;
            let p1 = &self.sites[q - 1].data[1] * &rh;
            self.sites[q - 1].chi_r = keep;
            self.sites[q - 1].data = [p0, p1];
        }
        let nrm0 =
            (self.sites[0].data[0].norm_squared() + self.sites[0].data[1].norm_squared()).sqrt();
        if nrm0 > 1e-15 {
            self.sites[0].data[0] /= C64::new(nrm0, 0.0);
            self.sites[0].data[1] /= C64::new(nrm0, 0.0);
        }
    }

    /// Evaluate `<psi | P | psi>` on a right-canonical normalized MPS, stopping at the
    /// rightmost active physical site (all trailing sites contract to `I`!).
    fn expectation_pauli_rc(&self, p: &PauliBits) -> f64 {
        let mut last_active = None;
        for site_idx in (0..self.sites.len()).rev() {
            let (px, pz) = p.get(self.s2q[site_idx]);
            if px || pz {
                last_active = Some(site_idx);
                break;
            }
        }
        let Some(end) = last_active else {
            return 1.0;
        };
        let mut env = DMatrix::from_element(1, 1, C64::new(1.0, 0.0));
        for site_idx in 0..=end {
            let site = &self.sites[site_idx];
            let (px, pz) = p.get(self.s2q[site_idx]);
            let mut next_env = DMatrix::<C64>::zeros(site.chi_r, site.chi_r);
            match (px, pz) {
                (false, false) => {
                    next_env += site.data[0].adjoint() * &env * &site.data[0];
                    next_env += site.data[1].adjoint() * &env * &site.data[1];
                }
                (false, true) => {
                    next_env += site.data[0].adjoint() * &env * &site.data[0];
                    next_env -= site.data[1].adjoint() * &env * &site.data[1];
                }
                (true, false) => {
                    next_env += site.data[0].adjoint() * &env * &site.data[1];
                    next_env += site.data[1].adjoint() * &env * &site.data[0];
                }
                (true, true) => {
                    next_env +=
                        (site.data[0].adjoint() * &env * &site.data[1]) * C64::new(0.0, -1.0);
                    next_env +=
                        (site.data[1].adjoint() * &env * &site.data[0]) * C64::new(0.0, 1.0);
                }
            }
            env = next_env;
        }
        // Remaining sites `end+1..n` are right-canonical, so their right environment is `I`: trace(env)!
        let mut tr = 0.0;
        for k in 0..env.nrows() {
            tr += env[(k, k)].re;
        }
        tr
    }

    /// Evaluate a sum of Pauli observables after right-canonicalizing once.
    pub(crate) fn expectation_sum(&mut self, terms: &[(f64, PauliBits)]) -> f64 {
        self.right_canonicalize();
        terms
            .iter()
            .map(|(c, p)| c * self.expectation_pauli_rc(p))
            .sum()
    }

    /// Exact conditional left-to-right Z-basis Born sampling on a right-canonical MPS
    /// (`O(chi)` per site per shot since every right environment is `I`!).
    fn sample_shots_rc(&self, shots: usize, seed: u64) -> BTreeMap<String, usize> {
        let n = self.sites.len();
        let mut rng = Pcg::new(seed);
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut logical_bits = vec![b'0'; n];
        for _ in 0..shots {
            let mut left = DMatrix::from_element(1, 1, C64::new(1.0, 0.0));
            for site_idx in 0..n {
                let s = &self.sites[site_idx];
                let v0 = &left * &s.data[0];
                let v1 = &left * &s.data[1];
                let p0 = v0.norm_squared();
                let p1 = v1.norm_squared();
                let tot = p0 + p1;
                let logical_q = self.s2q[site_idx];
                if tot > 0.0 && rng.uniform() * tot < p0 {
                    logical_bits[logical_q] = b'0';
                    left = v0 / C64::new(p0.sqrt().max(1e-15), 0.0);
                } else {
                    logical_bits[logical_q] = b'1';
                    left = v1 / C64::new(p1.sqrt().max(1e-15), 0.0);
                }
            }
            let s = std::str::from_utf8(&logical_bits).unwrap();
            if let Some(cnt) = counts.get_mut(s) {
                *cnt += 1;
            } else {
                counts.insert(s.to_owned(), 1);
            }
        }
        counts
    }
}

fn run_mps(
    circuit: &Circuit,
    obs: Option<&[(f64, PauliBits)]>,
    shots: usize,
    seed: u64,
    max_bond: usize,
) -> Result<Value> {
    ensure!(
        circuit.n <= MAX_MPS_QUBITS,
        "mps backend supports at most {MAX_MPS_QUBITS} qubits"
    );
    let mut mps = Mps::product_zero(circuit.n, max_bond);
    for &op in &circuit.ops {
        if let Some((q, u)) = gate_1q_matrix(op) {
            mps.apply_1q(q, u);
        } else if let Some((a, b, u)) = gate_2q_matrix(op) {
            mps.apply_2q(a, b, u);
        }
    }
    mps.right_canonicalize();
    let expectation = obs.map(|terms| {
        terms
            .iter()
            .map(|(c, p)| c * mps.expectation_pauli_rc(p))
            .sum::<f64>()
    });
    let counts = mps.sample_shots_rc(shots, seed);
    let l1_obs = obs
        .map(|t| t.iter().map(|(c, _)| c.abs()).sum::<f64>())
        .unwrap_or(1.0);
    let err = 2.0 * l1_obs * mps.discarded_weight.sqrt();

    Ok(json!({
        "n": circuit.n,
        "gates": circuit.ops.len(),
        "method": "mps",
        "expectation": expectation,
        "error_bound": err,
        "max_bond": max_bond,
        "counts": counts,
    }))
}

#[allow(clippy::too_many_arguments)]
pub fn solve(
    qasm: &str,
    observable: Option<&[PauliTerm]>,
    shots: usize,
    seed: u64,
    method: &str,
    truncation: f64,
    max_terms: usize,
    max_bond: usize,
) -> Result<Value> {
    ensure!((1..=4096).contains(&shots), "invalid shot count");
    ensure!(
        truncation.is_finite() && (0.0..=1.0).contains(&truncation),
        "truncation must be in [0, 1]"
    );
    ensure!((1..=262_144).contains(&max_terms), "invalid max_terms");
    ensure!((1..=256).contains(&max_bond), "invalid max_bond");

    let circuit = parse_qasm(qasm)?;
    let parsed_obs: Option<Vec<(f64, PauliBits)>> = match observable {
        None => None,
        Some(terms) => {
            ensure!(
                !terms.is_empty() && terms.len() <= MAX_OBSERVABLE_TERMS,
                "invalid observable term count"
            );
            let mut out = Vec::with_capacity(terms.len());
            for t in terms {
                ensure!(
                    t.coeff.is_finite() && t.coeff.abs() <= 1e100,
                    "invalid observable coefficient"
                );
                out.push((t.coeff, parse_pauli(circuit.n, &t.pauli)?));
            }
            Some(out)
        }
    };

    let chosen = match method {
        "auto" => {
            if circuit.is_clifford {
                "stabilizer"
            } else if circuit.n <= MAX_STATEVECTOR_QUBITS {
                "statevector"
            } else if parsed_obs.is_some() {
                "pauli"
            } else if circuit.n <= MAX_MPS_QUBITS {
                "mps"
            } else {
                bail!("non-Clifford circuits above {MAX_MPS_QUBITS} qubits require an observable for Sparse Pauli Propagation")
            }
        }
        "stabilizer" | "statevector" | "pauli" | "mps" => method,
        _ => bail!("method must be auto, stabilizer, statevector, pauli or mps"),
    };

    match chosen {
        "stabilizer" => run_stabilizer(&circuit, parsed_obs.as_deref(), shots, seed),
        "statevector" => run_statevector(&circuit, parsed_obs.as_deref(), shots, seed),
        "pauli" => run_pauli(&circuit, parsed_obs.as_deref(), truncation, max_terms),
        "mps" => run_mps(&circuit, parsed_obs.as_deref(), shots, seed, max_bond),
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_backends_agree_on_bell_and_non_clifford() {
        let ghz = "OPENQASM 2.0;\nqreg q[3];\nh q[0];\ncx q[0], q[1];\ncx q[1], q[2];\n";
        let obs = vec![
            PauliTerm {
                coeff: 1.0,
                pauli: "X0 X1 X2".into(),
            },
            PauliTerm {
                coeff: 0.5,
                pauli: "Z0 Z2".into(),
            },
        ];
        for m in ["auto", "stabilizer", "statevector", "pauli", "mps"] {
            let out = solve(ghz, Some(&obs), 50, 7, m, 1e-6, 1024, 16).unwrap();
            if m == "auto" {
                assert_eq!(out["method"], "stabilizer");
            }
            let e = out["expectation"].as_f64().unwrap();
            assert!((e - 1.5).abs() < 1e-10, "method {m}: got {e}");
        }

        // Verify stabilizer canonical sampling support on X0 |GHZ> = (|100> + |011>)/sqrt(2).
        let xghz = "OPENQASM 2.0;\nqreg q[3];\nh q[0];\ncx q[0], q[1];\ncx q[1], q[2];\nx q[0];\n";
        let out_x = solve(xghz, None, 200, 11, "stabilizer", 1e-6, 1024, 16).unwrap();
        let counts = out_x["counts"].as_object().unwrap();
        assert_eq!(counts.len(), 2);
        assert!(counts.contains_key("100") && counts.contains_key("011"));

        // Non-Clifford 5-qubit QAOA-like circuit: statevector, pauli (exact), and mps agree!
        let qaoa = "\
OPENQASM 2.0;
qreg q[5];
h q[0]; h q[1]; h q[2]; h q[3]; h q[4];
rzz(0.7) q[0], q[1];
rzz(-0.4) q[1], q[2];
rzz(0.9) q[2], q[3];
rzz(0.5) q[3], q[4];
rx(0.6) q[0]; rx(0.6) q[1]; rx(0.6) q[2]; rx(0.6) q[3]; rx(0.6) q[4];
ry(0.3) q[1]; rz(0.8) q[3];
cx q[0], q[2];
";
        let obs2 = vec![
            PauliTerm {
                coeff: 1.2,
                pauli: "Z0 Z1".into(),
            },
            PauliTerm {
                coeff: -0.7,
                pauli: "X2 Y3".into(),
            },
            PauliTerm {
                coeff: 0.4,
                pauli: "Z4".into(),
            },
        ];
        let sv = solve(qaoa, Some(&obs2), 50, 1, "statevector", 1e-12, 16384, 32).unwrap();
        let pp = solve(qaoa, Some(&obs2), 50, 1, "pauli", 1e-12, 16384, 32).unwrap();
        let mps = solve(qaoa, Some(&obs2), 50, 1, "mps", 1e-12, 16384, 32).unwrap();
        let e_sv = sv["expectation"].as_f64().unwrap();
        let e_pp = pp["expectation"].as_f64().unwrap();
        let e_mps = mps["expectation"].as_f64().unwrap();
        assert!((e_sv - e_pp).abs() < 1e-10, "sv={e_sv} vs pauli={e_pp}");
        assert!((e_sv - e_mps).abs() < 1e-10, "sv={e_sv} vs mps={e_mps}");
    }

    #[test]
    fn large_100_qubit_clifford_and_pauli_propagation() {
        let mut qasm = String::from("OPENQASM 2.0;\nqreg q[100];\nh q[0];\n");
        for i in 0..99 {
            qasm.push_str(&format!("cx q[{i}], q[{}];\n", i + 1));
        }
        let obs = vec![PauliTerm {
            coeff: 1.0,
            pauli: "Z0 Z99".into(),
        }];
        let out = solve(&qasm, Some(&obs), 16, 42, "auto", 1e-4, 4096, 16).unwrap();
        assert_eq!(out["method"], "stabilizer");
        assert!((out["expectation"].as_f64().unwrap() - 1.0).abs() < 1e-12);

        let mut q50 = String::from("OPENQASM 2.0;\nqreg q[50];\n");
        for i in 0..50 {
            q50.push_str(&format!("rx(0.3) q[{i}];\n"));
        }
        for i in 0..49 {
            q50.push_str(&format!("rzz(0.2) q[{i}], q[{}];\n", i + 1));
        }
        let obs50 = vec![PauliTerm {
            coeff: 1.0,
            pauli: "Z25".into(),
        }];
        let out50 = solve(&q50, Some(&obs50), 16, 0, "auto", 1e-6, 4096, 16).unwrap();
        assert_eq!(out50["method"], "pauli");
        assert!(out50["error_bound"].as_f64().unwrap() <= 1e-5);
    }
}
