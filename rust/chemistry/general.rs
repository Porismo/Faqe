//! General 64-orbital FCIDUMP Quantum Chemistry engine featuring:
//! - Full 64-orbital flat 8-fold symmetric dense ERI storage (zero HashMap lookups)
//! - Knowles-Handy (1984) / Olsen et al. (1988) alpha-beta string-factorized matrix-free
//!   Direct FCI (eliminating O(N_det^2) Slater-Condon scans)
//! - Incremental (n-1)-mask excitation-indexed SoA CSR Selected CI (HCI)
//! - Sparse O(nnz(ERI)) signed Heat-Bath lookup tables (zero redundant ham.element calls)
//! - Warm-start Olsen (1990) orthogonalized Davidson eigensolver with preallocated scratch
//! - Zero-allocation streaming FCIDUMP parser and division-free Gosper enumeration.
//!
//! See docs/algorithms/chemistry.md and docs/performance-doctrine.md.
use crate::kernels::chemistry::{double_phase, excitation_degree, next_combination, single_phase};
use anyhow::{bail, ensure, Context, Result};
use nalgebra::DMatrix;
use serde_json::{json, Value};
use std::collections::HashMap;

const MAX_ORBS: usize = 64;
const MAX_DETS: usize = 65_536;
const DIRECT_FCI_CAP: u128 = 4096;
const PT2_EXT_CAP: usize = 200_000;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Det {
    alpha: u64,
    beta: u64,
}

pub(crate) struct Hamiltonian {
    pub(crate) norb: usize,
    pub(crate) nelec: usize,
    pub(crate) ms2: isize,
    pub(crate) core: f64,
    h1: Vec<f64>,
    /// Full 8-fold symmetric dense ERI table up to 64 orbitals (<= 17.3 MiB at norb=64).
    eri: Vec<f64>,
    /// Recorded canonical nonzero ERI tuples `(p, q, r, s)` for O(nnz) table builds.
    nonzero_keys: Vec<(u8, u8, u8, u8)>,
}

#[inline]
fn pair_idx(p: usize, q: usize) -> usize {
    let (lo, hi) = if p <= q { (p, q) } else { (q, p) };
    ((hi * (hi + 1)) >> 1) + lo
}

#[inline]
fn eri_key(p: usize, q: usize, r: usize, s: usize) -> usize {
    let pq = pair_idx(p, q);
    let rs = pair_idx(r, s);
    let (lo, hi) = if pq <= rs { (pq, rs) } else { (rs, pq) };
    ((hi * (hi + 1)) >> 1) + lo
}

impl Hamiltonian {
    fn new(norb: usize, nelec: usize, ms2: isize, core: f64) -> Result<Self> {
        ensure!((2..=MAX_ORBS).contains(&norb), "norb must be in 2..=64");
        ensure!(nelec >= 1 && nelec <= 2 * norb, "invalid electron count");
        let n_tot = nelec as isize;
        ensure!(
            ms2.abs() <= n_tot && (n_tot + ms2) % 2 == 0,
            "invalid spin projection ms2"
        );
        let na = ((n_tot + ms2) / 2) as usize;
        let nb = ((n_tot - ms2) / 2) as usize;
        ensure!(na <= norb && nb <= norb, "electrons exceed orbital count");
        ensure!(
            core.is_finite() && core.abs() <= 1e12,
            "invalid core energy"
        );

        let np = (norb * (norb + 1)) >> 1;
        let eri_len = (np * (np + 1)) >> 1;
        Ok(Self {
            norb,
            nelec,
            ms2,
            core,
            h1: vec![0.0; norb * norb],
            eri: vec![0.0; eri_len],
            nonzero_keys: Vec::new(),
        })
    }

    fn n_alpha(&self) -> usize {
        ((self.nelec as isize + self.ms2) / 2) as usize
    }

    fn n_beta(&self) -> usize {
        ((self.nelec as isize - self.ms2) / 2) as usize
    }

    #[inline]
    fn h(&self, p: usize, q: usize) -> f64 {
        self.h1[p * self.norb + q]
    }

    fn set_h(&mut self, p: usize, q: usize, val: f64) {
        self.h1[p * self.norb + q] = val;
        self.h1[q * self.norb + p] = val;
    }

    #[inline]
    fn v(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        self.eri[eri_key(p, q, r, s)]
    }

    fn set_v(&mut self, p: usize, q: usize, r: usize, s: usize, val: f64) {
        let key = eri_key(p, q, r, s);
        let prev = self.eri[key];
        self.eri[key] = val;
        if prev == 0.0 && val.abs() > 1e-13 {
            let (p0, q0) = if p >= q { (p, q) } else { (q, p) };
            let (r0, s0) = if r >= s { (r, s) } else { (s, r) };
            if pair_idx(p0, q0) >= pair_idx(r0, s0) {
                self.nonzero_keys
                    .push((p0 as u8, q0 as u8, r0 as u8, s0 as u8));
            } else {
                self.nonzero_keys
                    .push((r0 as u8, s0 as u8, p0 as u8, q0 as u8));
            }
        }
    }

    fn diag(&self, d: Det) -> f64 {
        let mut e = self.core;
        let mut a_bits = d.alpha;
        while a_bits != 0 {
            let p = a_bits.trailing_zeros() as usize;
            a_bits &= a_bits - 1;
            e += self.h(p, p);
            let mut a2 = a_bits;
            while a2 != 0 {
                let q = a2.trailing_zeros() as usize;
                a2 &= a2 - 1;
                e += self.v(p, p, q, q) - self.v(p, q, q, p);
            }
            let mut b2 = d.beta;
            while b2 != 0 {
                let q = b2.trailing_zeros() as usize;
                b2 &= b2 - 1;
                e += self.v(p, p, q, q);
            }
        }
        let mut b_bits = d.beta;
        while b_bits != 0 {
            let p = b_bits.trailing_zeros() as usize;
            b_bits &= b_bits - 1;
            e += self.h(p, p);
            let mut b2 = b_bits;
            while b2 != 0 {
                let q = b2.trailing_zeros() as usize;
                b2 &= b2 - 1;
                e += self.v(p, p, q, q) - self.v(p, q, q, p);
            }
        }
        e
    }

    /// Direct alpha single-excitation matrix element `<det | H | det(i -> a)_alpha>`.
    #[inline]
    fn single_alpha(&self, det: Det, i: usize, a: usize) -> f64 {
        let p = single_phase(det.alpha, i as u32, a as u32) as f64;
        let mut val = self.h(a, i);
        let mut common = det.alpha ^ (1u64 << i);
        while common != 0 {
            let r = common.trailing_zeros() as usize;
            common &= common - 1;
            val += self.v(a, i, r, r) - self.v(a, r, r, i);
        }
        let mut b_occ = det.beta;
        while b_occ != 0 {
            let r = b_occ.trailing_zeros() as usize;
            b_occ &= b_occ - 1;
            val += self.v(a, i, r, r);
        }
        p * val
    }

    /// Direct beta single-excitation matrix element `<det | H | det(i -> a)_beta>`.
    #[inline]
    fn single_beta(&self, det: Det, i: usize, a: usize) -> f64 {
        let p = single_phase(det.beta, i as u32, a as u32) as f64;
        let mut val = self.h(a, i);
        let mut common = det.beta ^ (1u64 << i);
        while common != 0 {
            let r = common.trailing_zeros() as usize;
            common &= common - 1;
            val += self.v(a, i, r, r) - self.v(a, r, r, i);
        }
        let mut a_occ = det.alpha;
        while a_occ != 0 {
            let r = a_occ.trailing_zeros() as usize;
            a_occ &= a_occ - 1;
            val += self.v(a, i, r, r);
        }
        p * val
    }

    fn element(&self, bra: Det, ket: Det) -> f64 {
        let da = excitation_degree(bra.alpha, ket.alpha);
        let db = excitation_degree(bra.beta, ket.beta);
        if da > 2 || db > 2 || da + db > 2 {
            return 0.0;
        }
        match (da, db) {
            (0, 0) => self.diag(bra),
            (1, 0) => {
                let i = (bra.alpha & !ket.alpha).trailing_zeros() as usize;
                let a = (ket.alpha & !bra.alpha).trailing_zeros() as usize;
                self.single_alpha(bra, i, a)
            }
            (0, 1) => {
                let i = (bra.beta & !ket.beta).trailing_zeros() as usize;
                let a = (ket.beta & !bra.beta).trailing_zeros() as usize;
                self.single_beta(bra, i, a)
            }
            (2, 0) => {
                let mut from = bra.alpha & !ket.alpha;
                let i1 = from.trailing_zeros();
                from &= from - 1;
                let i2 = from.trailing_zeros();
                let mut to = ket.alpha & !bra.alpha;
                let a1 = to.trailing_zeros();
                to &= to - 1;
                let a2 = to.trailing_zeros();
                let p = double_phase(bra.alpha, i1, i2, a1, a2) as f64;
                p * (self.v(a1 as usize, i1 as usize, a2 as usize, i2 as usize)
                    - self.v(a1 as usize, i2 as usize, a2 as usize, i1 as usize))
            }
            (0, 2) => {
                let mut from = bra.beta & !ket.beta;
                let i1 = from.trailing_zeros();
                from &= from - 1;
                let i2 = from.trailing_zeros();
                let mut to = ket.beta & !bra.beta;
                let a1 = to.trailing_zeros();
                to &= to - 1;
                let a2 = to.trailing_zeros();
                let p = double_phase(bra.beta, i1, i2, a1, a2) as f64;
                p * (self.v(a1 as usize, i1 as usize, a2 as usize, i2 as usize)
                    - self.v(a1 as usize, i2 as usize, a2 as usize, i1 as usize))
            }
            (1, 1) => {
                let ia = (bra.alpha & !ket.alpha).trailing_zeros();
                let aa = (ket.alpha & !bra.alpha).trailing_zeros();
                let ib = (bra.beta & !ket.beta).trailing_zeros();
                let ab = (ket.beta & !bra.beta).trailing_zeros();
                let p = (single_phase(bra.alpha, ia, aa) * single_phase(bra.beta, ib, ab)) as f64;
                p * self.v(aa as usize, ia as usize, ab as usize, ib as usize)
            }
            _ => 0.0,
        }
    }
}

/// Zero-allocation Fortran float parser (supports `D`/`d` exponents using a stack buffer).
#[inline]
fn parse_fortran_f64(tok: &str) -> Result<f64> {
    if !tok.as_bytes().iter().any(|&b| b == b'D' || b == b'd') {
        return tok.parse::<f64>().context("invalid FCIDUMP float");
    }
    let bytes = tok.as_bytes();
    ensure!(bytes.len() <= 64, "FCIDUMP float token too long");
    let mut buf = [0u8; 64];
    for (dst, &src) in buf.iter_mut().zip(bytes) {
        *dst = if src == b'D' || src == b'd' {
            b'E'
        } else {
            src
        };
    }
    std::str::from_utf8(&buf[..bytes.len()])
        .context("invalid UTF-8")?
        .parse::<f64>()
        .context("invalid FCIDUMP float")
}

/// Zero-allocation streaming FCIDUMP parser.
pub(crate) fn parse_fcidump(text: &str) -> Result<Hamiltonian> {
    let end_pos = text
        .find("&END")
        .or_else(|| text.find("&end"))
        .or_else(|| text.find('/'))
        .context("missing FCIDUMP header terminator (&END or /)")?;
    let header_upper = text[..end_pos].to_ascii_uppercase();
    let body = if text[end_pos..].starts_with("&END") || text[end_pos..].starts_with("&end") {
        &text[end_pos + 4..]
    } else {
        &text[end_pos + 1..]
    };

    let parse_int_key = |key: &str| -> Option<isize> {
        let pos = header_upper.find(key)?;
        let rest = &header_upper[pos + key.len()..];
        let token = rest
            .trim_start()
            .split(|c: char| c == ',' || c.is_whitespace() || c == '/')
            .next()?;
        token.parse::<isize>().ok()
    };

    let norb = parse_int_key("NORB=").context("missing NORB in FCIDUMP")?;
    let nelec = parse_int_key("NELEC=").context("missing NELEC in FCIDUMP")?;
    let ms2 = parse_int_key("MS2=").unwrap_or(0);
    ensure!(norb >= 2 && nelec >= 1, "invalid NORB or NELEC in FCIDUMP");

    let mut ham = Hamiltonian::new(norb as usize, nelec as usize, ms2, 0.0)?;
    for line in body.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('!') || line.starts_with('#') {
            continue;
        }
        let mut fields = line.split_whitespace();
        let val_str = fields.next().context("missing integral value")?;
        let val = parse_fortran_f64(val_str)?;
        ensure!(
            val.is_finite() && val.abs() <= 1e12,
            "invalid FCIDUMP integral"
        );
        let p: usize = fields.next().context("missing FCIDUMP p")?.parse()?;
        let q: usize = fields.next().context("missing FCIDUMP q")?.parse()?;
        let r: usize = fields.next().context("missing FCIDUMP r")?.parse()?;
        let s: usize = fields.next().context("missing FCIDUMP s")?.parse()?;
        ensure!(
            fields.next().is_none()
                && p <= ham.norb
                && q <= ham.norb
                && r <= ham.norb
                && s <= ham.norb,
            "invalid FCIDUMP indices"
        );
        match (p, q, r, s) {
            (0, 0, 0, 0) => ham.core = val,
            (p, q, 0, 0) if p > 0 && q > 0 => ham.set_h(p - 1, q - 1, val),
            (p, q, r, s) if p > 0 && q > 0 && r > 0 && s > 0 => {
                ham.set_v(p - 1, q - 1, r - 1, s - 1, val)
            }
            _ => bail!("invalid FCIDUMP index tuple"),
        }
    }
    Ok(ham)
}

fn binom_u128(n: usize, k: usize) -> u128 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut res = 1u128;
    for i in 0..k {
        res = res
            .saturating_mul((n - i) as u128)
            .checked_div((i + 1) as u128)
            .unwrap_or(u128::MAX);
    }
    res
}

fn all_strings(norb: usize, nelec: usize) -> Vec<u64> {
    if nelec == 0 {
        return vec![0];
    }
    let mut out = Vec::with_capacity(binom_u128(norb, nelec) as usize);
    let mut mask: u64 = (1u64 << nelec) - 1;
    let limit = if norb == 64 {
        u64::MAX
    } else {
        (1u64 << norb) - 1
    };
    while mask != 0 {
        out.push(mask);
        mask = next_combination(mask, limit);
    }
    out
}

// ======= PREALLOCATED WARM-START OLSEN (1990) ORTHOGONALIZED DAVIDSON =======

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

/// Matrix-free restarted Davidson with Olsen (1990) exact orthogonalized Newton correction
/// (`t = D^{-1}(-r + (<c, D^{-1}r>/<c, D^{-1}c>) c)`), warm-start support, and preallocated
/// flat scratch buffers (zero per-iteration `DVector` heap allocations).
fn davidson_solve(
    m: usize,
    diag: &[f64],
    warm_start: Option<&[f64]>,
    mut apply: impl FnMut(&[f64], &mut [f64]),
) -> (f64, Vec<f64>, bool) {
    let max_sub = 20.min(m);
    let mut basis: Vec<Vec<f64>> = (0..max_sub).map(|_| vec![0.0; m]).collect();
    let mut images: Vec<Vec<f64>> = (0..max_sub).map(|_| vec![0.0; m]).collect();
    let mut trial = vec![0.0; m];
    let mut ritz = vec![0.0; m];
    let mut res = vec![0.0; m];
    let mut h_sub = DMatrix::<f64>::zeros(max_sub, max_sub);

    let init_idx = diag
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0);

    if let Some(ws) = warm_start {
        let len = ws.len().min(m);
        trial[..len].copy_from_slice(&ws[..len]);
        let nrm = dot_f64(&trial, &trial).sqrt();
        if nrm > 1e-12 {
            for v in &mut trial {
                *v /= nrm;
            }
        } else {
            trial.fill(0.0);
            trial[init_idx] = 1.0;
        }
    } else {
        trial[init_idx] = 1.0;
    }

    let mut sub_k = 0usize;
    let mut last_e = diag[init_idx];
    let mut last_x = trial.clone();

    for _iter in 0..160 {
        for _ in 0..2 {
            for b in &basis[..sub_k] {
                let p = dot_f64(&trial, b);
                for (t, &bi) in trial.iter_mut().zip(b) {
                    *t -= p * bi;
                }
            }
        }
        let nrm = dot_f64(&trial, &trial).sqrt();
        if nrm <= 1e-14 {
            return (last_e, last_x, true);
        }
        let inv_nrm = 1.0 / nrm;
        for (dst, &src) in basis[sub_k].iter_mut().zip(&trial) {
            *dst = src * inv_nrm;
        }
        apply(&basis[sub_k], &mut images[sub_k]);

        for r in 0..=sub_k {
            let d = dot_f64(&basis[r], &images[sub_k]);
            h_sub[(sub_k, r)] = d;
            h_sub[(r, sub_k)] = d;
        }
        let cur_dim = sub_k + 1;
        let eig = h_sub
            .view((0, 0), (cur_dim, cur_dim))
            .into_owned()
            .symmetric_eigen();
        let (idx, e) = eig.eigenvalues.argmin();

        ritz.fill(0.0);
        res.fill(0.0);
        for i in 0..cur_dim {
            let c = eig.eigenvectors[(i, idx)];
            for ((rx, rs), (&bi, &hi)) in ritz
                .iter_mut()
                .zip(res.iter_mut())
                .zip(basis[i].iter().zip(&images[i]))
            {
                *rx += c * bi;
                *rs += c * hi;
            }
        }
        let mut res_norm2 = 0.0;
        for (rs, &rx) in res.iter_mut().zip(&ritz) {
            *rs -= e * rx;
            res_norm2 += *rs * *rs;
        }
        last_e = e;
        last_x.copy_from_slice(&ritz);
        if res_norm2 < 1e-16 {
            return (last_e, last_x, true);
        }

        if cur_dim == max_sub {
            // Thick restart keeping lowest 2 Ritz vectors when available.
            let keep = if cur_dim >= 2 { 2 } else { 1 };
            let mut order: Vec<usize> = (0..cur_dim).collect();
            order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
            let mut new_b: Vec<Vec<f64>> = vec![vec![0.0; m]; keep];
            let mut new_i: Vec<Vec<f64>> = vec![vec![0.0; m]; keep];
            for (slot, &ev_idx) in order[..keep].iter().enumerate() {
                for j in 0..cur_dim {
                    let c = eig.eigenvectors[(j, ev_idx)];
                    for ((nb, ni), (&bj, &hj)) in new_b[slot]
                        .iter_mut()
                        .zip(new_i[slot].iter_mut())
                        .zip(basis[j].iter().zip(&images[j]))
                    {
                        *nb += c * bj;
                        *ni += c * hj;
                    }
                }
            }
            for slot in 0..keep {
                basis[slot].copy_from_slice(&new_b[slot]);
                images[slot].copy_from_slice(&new_i[slot]);
            }
            for r in 0..keep {
                for c_col in 0..=r {
                    let d = dot_f64(&basis[r], &images[c_col]);
                    h_sub[(r, c_col)] = d;
                    h_sub[(c_col, r)] = d;
                }
            }
            sub_k = keep;
        } else {
            sub_k = cur_dim;
        }

        // Olsen (1990) exact orthogonalized Newton correction:
        // t_i = (-(r_i) + alpha * c_i) / d_i, where alpha = <c, D^{-1} r> / <c, D^{-1} c>.
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..m {
            let d_raw = diag[i] - e;
            let inv_d = if d_raw.abs() < 0.05 {
                if d_raw >= 0.0 {
                    20.0
                } else {
                    -20.0
                }
            } else {
                1.0 / d_raw
            };
            let ci = ritz[i];
            num += ci * res[i] * inv_d;
            den += ci * ci * inv_d;
            trial[i] = inv_d;
        }
        let alpha = if den.abs() > 1e-14 { num / den } else { 0.0 };
        for i in 0..m {
            let inv_d = trial[i];
            trial[i] = (-res[i] + alpha * ritz[i]) * inv_d;
        }
    }
    (last_e, last_x, false)
}

// ===== KNOWLES-HANDY (1984) / OLSEN (1988) STRING-FACTORIZED DIRECT FCI =====

struct SparseSpinOp {
    ptr: Vec<usize>,
    col: Vec<u32>,
    val: Vec<f64>,
}

fn build_same_spin_op(ham: &Hamiltonian, strs: &[u64]) -> SparseSpinOp {
    let n_str = strs.len();
    let norb = ham.norb;
    let mut str_idx: HashMap<u64, u32> = HashMap::with_capacity(n_str * 2);
    for (i, &s) in strs.iter().enumerate() {
        str_idx.insert(s, i as u32);
    }
    let mut ptr = Vec::with_capacity(n_str + 1);
    let mut col = Vec::new();
    let mut val = Vec::new();
    ptr.push(0);

    let mut occ = [0usize; 64];
    for &si in strs {
        let mut n_occ = 0usize;
        let mut bits = si;
        while bits != 0 {
            occ[n_occ] = bits.trailing_zeros() as usize;
            n_occ += 1;
            bits &= bits - 1;
        }
        // Single excitations (pure same-spin 1-body + same-spin 2-body)
        for &i in &occ[..n_occ] {
            let base = si ^ (1u64 << i);
            for a in 0..norb {
                if (si >> a) & 1 != 0 {
                    continue;
                }
                let sj = base | (1u64 << a);
                if let Some(&j_idx) = str_idx.get(&sj) {
                    let mut hval = ham.h(a, i);
                    for &r in &occ[..n_occ] {
                        if r != i {
                            hval += ham.v(a, i, r, r) - ham.v(a, r, r, i);
                        }
                    }
                    if hval.abs() > 1e-13 {
                        let ph = single_phase(si, i as u32, a as u32) as f64;
                        col.push(j_idx);
                        val.push(ph * hval);
                    }
                }
            }
        }
        // Same-spin double excitations
        for x in 0..n_occ {
            let i1 = occ[x];
            for &i2 in &occ[(x + 1)..n_occ] {
                let base = si ^ (1u64 << i1) ^ (1u64 << i2);
                for a1 in 0..norb {
                    if (si >> a1) & 1 != 0 {
                        continue;
                    }
                    for a2 in (a1 + 1)..norb {
                        if (si >> a2) & 1 != 0 {
                            continue;
                        }
                        let g = ham.v(a1, i1, a2, i2) - ham.v(a1, i2, a2, i1);
                        if g.abs() <= 1e-13 {
                            continue;
                        }
                        let sj = base | (1u64 << a1) | (1u64 << a2);
                        if let Some(&j_idx) = str_idx.get(&sj) {
                            let ph =
                                double_phase(si, i1 as u32, i2 as u32, a1 as u32, a2 as u32) as f64;
                            col.push(j_idx);
                            val.push(ph * g);
                        }
                    }
                }
            }
        }
        ptr.push(col.len());
    }
    SparseSpinOp { ptr, col, val }
}

fn build_single_links(norb: usize, strs: &[u64]) -> Vec<Vec<(u32, u32, i8)>> {
    let mut str_idx: HashMap<u64, u32> = HashMap::with_capacity(strs.len() * 2);
    for (i, &s) in strs.iter().enumerate() {
        str_idx.insert(s, i as u32);
    }
    let mut links = vec![Vec::new(); norb * norb];
    for (ia, &si) in strs.iter().enumerate() {
        let mut bits = si;
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let base = si ^ (1u64 << i);
            for a in 0..norb {
                if (si >> a) & 1 == 0 {
                    let sj = base | (1u64 << a);
                    if let Some(&ja) = str_idx.get(&sj) {
                        let ph = single_phase(si, i as u32, a as u32);
                        links[a * norb + i].push((ia as u32, ja, ph));
                    }
                }
            }
        }
    }
    links
}

/// Matrix-free Knowles-Handy / Olsen alpha-beta string-factorized Direct FCI solver.
fn solve_fci_direct(
    ham: &Hamiltonian,
    a_strs: &[u64],
    b_strs: &[u64],
) -> Result<(f64, Vec<f64>, bool)> {
    let na_str = a_strs.len();
    let nb_str = b_strs.len();
    let dim = na_str * nb_str;
    let norb = ham.norb;

    if dim == 1 {
        let d = Det {
            alpha: a_strs[0],
            beta: b_strs[0],
        };
        return Ok((ham.diag(d), vec![1.0], true));
    }
    if dim <= 64 {
        let mut dets = Vec::with_capacity(dim);
        for &a in a_strs {
            for &b in b_strs {
                dets.push(Det { alpha: a, beta: b });
            }
        }
        let mut mat = DMatrix::zeros(dim, dim);
        for i in 0..dim {
            mat[(i, i)] = ham.diag(dets[i]);
            for j in (i + 1)..dim {
                let h = ham.element(dets[i], dets[j]);
                if h.abs() > 1e-14 {
                    mat[(i, j)] = h;
                    mat[(j, i)] = h;
                }
            }
        }
        let eig = mat.symmetric_eigen();
        let (k, e) = eig.eigenvalues.argmin();
        let v: Vec<f64> = (0..dim).map(|i| eig.eigenvectors[(i, k)]).collect();
        return Ok((e, v, true));
    }

    // Factorized diagonal construction: O(dim * n_alpha) instead of O(dim * n_e^2).
    let mut e_a = vec![0.0; na_str];
    for (ia, &sa) in a_strs.iter().enumerate() {
        let mut s = 0.0;
        let mut bits = sa;
        while bits != 0 {
            let p = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            s += ham.h(p, p);
            let mut b2 = bits;
            while b2 != 0 {
                let q = b2.trailing_zeros() as usize;
                b2 &= b2 - 1;
                s += ham.v(p, p, q, q) - ham.v(p, q, q, p);
            }
        }
        e_a[ia] = s;
    }
    let mut e_b = vec![0.0; nb_str];
    for (ib, &sb) in b_strs.iter().enumerate() {
        let mut s = 0.0;
        let mut bits = sb;
        while bits != 0 {
            let p = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            s += ham.h(p, p);
            let mut b2 = bits;
            while b2 != 0 {
                let q = b2.trailing_zeros() as usize;
                b2 &= b2 - 1;
                s += ham.v(p, p, q, q) - ham.v(p, q, q, p);
            }
        }
        e_b[ib] = s;
    }
    // Precompute J_b[p * nb_str + ib] = sum_{q in b_strs[ib]} v(p, p, q, q)
    let mut j_b = vec![0.0; norb * nb_str];
    for p in 0..norb {
        for (ib, &sb) in b_strs.iter().enumerate() {
            let mut s = 0.0;
            let mut bits = sb;
            while bits != 0 {
                let q = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                s += ham.v(p, p, q, q);
            }
            j_b[p * nb_str + ib] = s;
        }
    }
    let mut diag = vec![0.0; dim];
    for (ia, &sa) in a_strs.iter().enumerate() {
        let base_e = ham.core + e_a[ia];
        let row = &mut diag[ia * nb_str..(ia + 1) * nb_str];
        for ib in 0..nb_str {
            row[ib] = base_e + e_b[ib];
        }
        let mut bits = sa;
        while bits != 0 {
            let p = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let jb_row = &j_b[p * nb_str..(p + 1) * nb_str];
            for ib in 0..nb_str {
                row[ib] += jb_row[ib];
            }
        }
    }

    let h_aa = build_same_spin_op(ham, a_strs);
    let h_bb = build_same_spin_op(ham, b_strs);
    let a_links = build_single_links(norb, a_strs);
    let b_links = build_single_links(norb, b_strs);
    let mut b_occ = vec![Vec::<u32>::new(); norb];
    for (ib, &sb) in b_strs.iter().enumerate() {
        let mut bits = sb;
        while bits != 0 {
            let p = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            b_occ[p].push(ib as u32);
        }
    }

    // Precompute nonzero (ai | rr) and (ai | bj) integral lists per spatial pair (a != i).
    let mut pair_diag = vec![Vec::<(usize, f64)>::new(); norb * norb];
    let mut pair_off = vec![Vec::<(usize, usize, f64)>::new(); norb * norb];
    for a in 0..norb {
        for i in 0..norb {
            if a == i {
                continue;
            }
            let pid = a * norb + i;
            for r in 0..norb {
                let v = ham.v(a, i, r, r);
                if v.abs() > 1e-13 {
                    pair_diag[pid].push((r, v));
                }
            }
            for b in 0..norb {
                for j in 0..norb {
                    if b == j {
                        continue;
                    }
                    let v = ham.v(a, i, b, j);
                    if v.abs() > 1e-13 {
                        pair_off[pid].push((b, j, v));
                    }
                }
            }
        }
    }

    let max_k = a_links.iter().map(Vec::len).max().unwrap_or(1);
    let mut x_buf = vec![0.0; nb_str * max_k];
    let mut y_buf = vec![0.0; nb_str * max_k];
    let mut shift_a = vec![0.0; na_str];

    let (e, coeffs, conv) = davidson_solve(dim, &diag, None, |c_vec, sigma| {
        // 1. Diagonal
        for i in 0..dim {
            sigma[i] = diag[i] * c_vec[i];
        }
        // 2. Pure alpha-alpha (1-body + aa doubles): contiguous nb_str-wide AXPY
        for ia in 0..na_str {
            let s_row = &mut sigma[ia * nb_str..(ia + 1) * nb_str];
            for p in h_aa.ptr[ia]..h_aa.ptr[ia + 1] {
                let ja = h_aa.col[p] as usize;
                let hval = h_aa.val[p];
                let c_row = &c_vec[ja * nb_str..(ja + 1) * nb_str];
                for ib in 0..nb_str {
                    s_row[ib] += hval * c_row[ib];
                }
            }
        }
        // 3. Pure beta-beta (1-body + bb doubles)
        for ia in 0..na_str {
            let off = ia * nb_str;
            for ib in 0..nb_str {
                let mut acc = 0.0;
                for p in h_bb.ptr[ib]..h_bb.ptr[ib + 1] {
                    acc += h_bb.val[p] * c_vec[off + h_bb.col[p] as usize];
                }
                sigma[off + ib] += acc;
            }
        }
        // 4. Beta-single alpha-Coulomb coupling: sum_{r in ia} v(b, j, r, r)
        for b in 0..norb {
            for j in 0..norb {
                if b == j {
                    continue;
                }
                let pid = b * norb + j;
                let bl = &b_links[pid];
                let pd = &pair_diag[pid];
                if bl.is_empty() || pd.is_empty() {
                    continue;
                }
                for (ia, &sa) in a_strs.iter().enumerate() {
                    let mut sh = 0.0;
                    for &(r, v) in pd {
                        if (sa >> r) & 1 != 0 {
                            sh += v;
                        }
                    }
                    shift_a[ia] = sh;
                }
                for (ia, &sh) in shift_a.iter().enumerate().take(na_str) {
                    if sh.abs() <= 1e-14 {
                        continue;
                    }
                    let off = ia * nb_str;
                    for &(ib, jb, ph_b) in bl {
                        sigma[off + ib as usize] +=
                            (sh * f64::from(ph_b)) * c_vec[off + jb as usize];
                    }
                }
            }
        }
        // 5. Olsen (1988) fused alpha-single beta-Coulomb + alpha-beta double pass.
        // Transpose gathered active alpha block to shape (nb_str x k) so inner AXPYs are unit-stride!
        for a in 0..norb {
            for i in 0..norb {
                if a == i {
                    continue;
                }
                let pid = a * norb + i;
                let al = &a_links[pid];
                let k_len = al.len();
                if k_len == 0 {
                    continue;
                }
                let pd = &pair_diag[pid];
                let po = &pair_off[pid];
                if pd.is_empty() && po.is_empty() {
                    continue;
                }
                // Gather X[jb * k_len + k] = ph_a * C[ja * nb_str + jb]
                for (k, &(_, ja, ph_a)) in al.iter().enumerate() {
                    let ph = f64::from(ph_a);
                    let c_row = &c_vec[ja as usize * nb_str..(ja as usize + 1) * nb_str];
                    for jb in 0..nb_str {
                        x_buf[jb * k_len + k] = ph * c_row[jb];
                    }
                }
                y_buf[..nb_str * k_len].fill(0.0);
                // Alpha-single beta-Coulomb
                for &(r, v) in pd {
                    for &ib_u in &b_occ[r] {
                        let off = ib_u as usize * k_len;
                        for k in 0..k_len {
                            y_buf[off + k] += v * x_buf[off + k];
                        }
                    }
                }
                // Opposite-spin alpha-beta doubles
                for &(b, j, v) in po {
                    for &(ib_u, jb_u, ph_b) in &b_links[b * norb + j] {
                        let s = v * f64::from(ph_b);
                        let y_off = ib_u as usize * k_len;
                        let x_off = jb_u as usize * k_len;
                        for k in 0..k_len {
                            y_buf[y_off + k] += s * x_buf[x_off + k];
                        }
                    }
                }
                // Scatter sigma[ia * nb_str + ib] += Y[ib * k_len + k]
                for (k, &(ia, _, _)) in al.iter().enumerate() {
                    let s_row = &mut sigma[ia as usize * nb_str..(ia as usize + 1) * nb_str];
                    for ib in 0..nb_str {
                        s_row[ib] += y_buf[ib * k_len + k];
                    }
                }
            }
        }
    });
    Ok((e, coeffs, conv))
}

// ===== SPARSE O(nnz(ERI)) SIGNED HEAT-BATH TABLES (WHITTEN / HOLMES) =====

/// Precomputed Heat-Bath double-excitation lookup tables storing **signed** couplings `g`,
/// sorted by decreasing `|g|`, built in `O(nnz(ERI))` from recorded nonzero integrals.
struct HeatBathTables {
    /// For ordered `(i, j)` with `i < j`: `(a, b, signed g)` with `a < b`, sorted by `|g|` desc.
    same: Vec<Vec<(u8, u8, f64)>>,
    /// For `(i, j)`: `(a, b, signed g)` sorted by `|g|` desc.
    opp: Vec<Vec<(u8, u8, f64)>>,
    norb: usize,
}

impl HeatBathTables {
    fn build(ham: &Hamiltonian) -> Self {
        let n = ham.norb;
        let mut opp: Vec<Vec<(u8, u8, f64)>> = vec![Vec::new(); n * n];
        let mut same: Vec<Vec<(u8, u8, f64)>> = vec![Vec::new(); n * n];

        // Scatter all 8 chemist-notation symmetry images of each nonzero ERI `(p, q | r, s)`
        // into `opp[i*n + j]` for `(a, i | b, j)` with `a != i` and `b != j`.
        for &(p, q, r, s) in &ham.nonzero_keys {
            let val = ham.v(p as usize, q as usize, r as usize, s as usize);
            if val.abs() <= 1e-10 {
                continue;
            }
            let imgs = [
                (p, q, r, s),
                (q, p, r, s),
                (p, q, s, r),
                (q, p, s, r),
                (r, s, p, q),
                (s, r, p, q),
                (r, s, q, p),
                (s, r, q, p),
            ];
            for &(a, i, b, j) in &imgs {
                if a != i && b != j {
                    opp[i as usize * n + j as usize].push((a, b, val));
                }
            }
        }

        // Deduplicate & sort `opp`, then construct `same[i*n + j]` (i < j) from active `(a, b)`
        // pairs appearing in `opp[i*n + j]` or `opp[j*n + i]`.
        for list in &mut opp {
            if list.is_empty() {
                continue;
            }
            list.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
            list.dedup_by(|x, y| x.0 == y.0 && x.1 == y.1);
            list.sort_unstable_by(|x, y| y.2.abs().total_cmp(&x.2.abs()));
        }

        let mut cand_pairs: Vec<(u8, u8)> = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                cand_pairs.clear();
                for &(a, b, _) in &opp[i * n + j] {
                    if a != j as u8 && b != i as u8 && a != b {
                        cand_pairs.push(if a < b { (a, b) } else { (b, a) });
                    }
                }
                for &(a, b, _) in &opp[j * n + i] {
                    if a != i as u8 && b != j as u8 && a != b {
                        cand_pairs.push(if a < b { (a, b) } else { (b, a) });
                    }
                }
                if cand_pairs.is_empty() {
                    continue;
                }
                cand_pairs.sort_unstable();
                cand_pairs.dedup();
                let mut s_list = Vec::with_capacity(cand_pairs.len());
                for &(a, b) in &cand_pairs {
                    let g =
                        ham.v(a as usize, i, b as usize, j) - ham.v(a as usize, j, b as usize, i);
                    if g.abs() > 1e-10 {
                        s_list.push((a, b, g));
                    }
                }
                s_list.sort_unstable_by(|x, y| y.2.abs().total_cmp(&x.2.abs()));
                same[i * n + j] = s_list;
            }
        }
        Self { same, opp, norb: n }
    }
}

// ===== INCREMENTAL (n-1)-MASK EXCITATION-INDEXED SoA CSR FOR HCI =====

struct HciMatrix {
    dets: Vec<Det>,
    diag: Vec<f64>,
    /// Per-row SoA sparse storage (flattened into contiguous CSR for matvec).
    row_col: Vec<Vec<u32>>,
    row_val: Vec<Vec<f64>>,
    /// Exact Slater-Condon coupling indices (eliminates O(N_det^2) all-pairs scans!):
    by_alpha: HashMap<u64, Vec<u32>>,
    by_beta: HashMap<u64, Vec<u32>>,
    alpha_n1: HashMap<u64, Vec<u32>>,
    seen: Vec<u32>,
    stamp: u32,
}

impl HciMatrix {
    fn new(ham: &Hamiltonian, hf_det: Det) -> Self {
        let mut mat = Self {
            dets: Vec::new(),
            diag: Vec::new(),
            row_col: Vec::new(),
            row_val: Vec::new(),
            by_alpha: HashMap::new(),
            by_beta: HashMap::new(),
            alpha_n1: HashMap::new(),
            seen: Vec::new(),
            stamp: 0,
        };
        mat.push_dets(ham, &[hf_det]);
        mat
    }

    fn push_dets(&mut self, ham: &Hamiltonian, added: &[Det]) {
        let old_len = self.dets.len();
        let new_len = old_len + added.len();
        self.dets.reserve(added.len());
        self.diag.reserve(added.len());
        self.row_col.resize_with(new_len, Vec::new);
        self.row_val.resize_with(new_len, Vec::new);
        self.seen.resize(new_len, 0);

        let mut cands: Vec<u32> = Vec::new();
        for &dj in added {
            let j = self.dets.len();
            let d_val = ham.diag(dj);
            self.dets.push(dj);
            self.diag.push(d_val);
            self.row_col[j].push(j as u32);
            self.row_val[j].push(d_val);

            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp == 0 {
                self.seen.fill(0);
                self.stamp = 1;
            }
            let st = self.stamp;
            cands.clear();

            // 1. Same alpha (da == 0, db in {1, 2})
            if let Some(bucket) = self.by_alpha.get(&dj.alpha) {
                for &i in bucket {
                    if self.seen[i as usize] != st {
                        self.seen[i as usize] = st;
                        cands.push(i);
                    }
                }
            }
            // 2. Same beta (da in {1, 2}, db == 0)
            if let Some(bucket) = self.by_beta.get(&dj.beta) {
                for &i in bucket {
                    if self.seen[i as usize] != st {
                        self.seen[i as usize] = st;
                        cands.push(i);
                    }
                }
            }
            // 3. Shared (n_alpha - 1) mask (covers all da == 1, db in {0, 1})
            let mut bits = dj.alpha;
            while bits != 0 {
                let b = bits.trailing_zeros();
                bits &= bits - 1;
                let sub = dj.alpha ^ (1u64 << b);
                if let Some(bucket) = self.alpha_n1.get(&sub) {
                    for &i in bucket {
                        if self.seen[i as usize] != st {
                            self.seen[i as usize] = st;
                            cands.push(i);
                        }
                    }
                }
            }

            for &i_u in &cands {
                let i = i_u as usize;
                let di = self.dets[i];
                let diff = (di.alpha ^ dj.alpha).count_ones() + (di.beta ^ dj.beta).count_ones();
                if diff <= 4 {
                    let h = ham.element(di, dj);
                    if h.abs() > 1e-13 {
                        self.row_col[i].push(j as u32);
                        self.row_val[i].push(h);
                        self.row_col[j].push(i_u);
                        self.row_val[j].push(h);
                    }
                }
            }

            // Register `j` into buckets for subsequent determinants.
            self.by_alpha.entry(dj.alpha).or_default().push(j as u32);
            self.by_beta.entry(dj.beta).or_default().push(j as u32);
            let mut bits = dj.alpha;
            while bits != 0 {
                let b = bits.trailing_zeros();
                bits &= bits - 1;
                let sub = dj.alpha ^ (1u64 << b);
                self.alpha_n1.entry(sub).or_default().push(j as u32);
            }
        }
    }

    fn solve(&self, warm_start: Option<&[f64]>) -> (f64, Vec<f64>, bool) {
        let m = self.dets.len();
        if m == 1 {
            return (self.diag[0], vec![1.0], true);
        }
        if m <= 64 {
            let mut mat = DMatrix::zeros(m, m);
            for i in 0..m {
                for (&c, &v) in self.row_col[i].iter().zip(&self.row_val[i]) {
                    mat[(i, c as usize)] = v;
                }
            }
            let eig = mat.symmetric_eigen();
            let (k, e) = eig.eigenvalues.argmin();
            let v: Vec<f64> = (0..m).map(|i| eig.eigenvectors[(i, k)]).collect();
            return (e, v, true);
        }

        // Flatten into contiguous SoA CSR (12 bytes/nnz, zero struct padding, L1/L2 linear scan).
        let nnz: usize = self.row_col.iter().map(Vec::len).sum();
        let mut ptr = Vec::with_capacity(m + 1);
        let mut col = Vec::with_capacity(nnz);
        let mut val = Vec::with_capacity(nnz);
        ptr.push(0);
        for i in 0..m {
            col.extend_from_slice(&self.row_col[i]);
            val.extend_from_slice(&self.row_val[i]);
            ptr.push(col.len());
        }

        davidson_solve(m, &self.diag, warm_start, |x, out| {
            for i in 0..m {
                let s = ptr[i];
                let e = ptr[i + 1];
                let mut acc = 0.0;
                for p in s..e {
                    acc += val[p] * x[col[p] as usize];
                }
                out[i] = acc;
            }
        })
    }
}

/// Generate significant connected determinants using **signed** Heat-Bath tables
/// (zero redundant `ham.element()` calls on double excitations!).
fn generate_connected(
    ham: &Hamiltonian,
    tables: &HeatBathTables,
    det: Det,
    weight: f64,
    eps: f64,
    mut emit: impl FnMut(Det, f64),
) {
    let n = tables.norb;
    let abs_w = weight.abs();
    if abs_w < 1e-12 {
        return;
    }

    let mut occ_a = [0usize; 64];
    let mut na = 0;
    let mut a_bits = det.alpha;
    while a_bits != 0 {
        occ_a[na] = a_bits.trailing_zeros() as usize;
        na += 1;
        a_bits &= a_bits - 1;
    }
    let mut occ_b = [0usize; 64];
    let mut nb = 0;
    let mut b_bits = det.beta;
    while b_bits != 0 {
        occ_b[nb] = b_bits.trailing_zeros() as usize;
        nb += 1;
        b_bits &= b_bits - 1;
    }

    // Singles (alpha & beta) via direct single-excitation helpers.
    for &i in &occ_a[..na] {
        for a in 0..n {
            if (det.alpha >> a) & 1 == 0 {
                let h = ham.single_alpha(det, i, a);
                if (h * abs_w).abs() >= eps {
                    let cand = Det {
                        alpha: (det.alpha ^ (1u64 << i)) | (1u64 << a),
                        beta: det.beta,
                    };
                    emit(cand, h * weight);
                }
            }
        }
    }
    for &i in &occ_b[..nb] {
        for a in 0..n {
            if (det.beta >> a) & 1 == 0 {
                let h = ham.single_beta(det, i, a);
                if (h * abs_w).abs() >= eps {
                    let cand = Det {
                        alpha: det.alpha,
                        beta: (det.beta ^ (1u64 << i)) | (1u64 << a),
                    };
                    emit(cand, h * weight);
                }
            }
        }
    }

    // Same-spin alpha-alpha doubles: signed `g` straight from HeatBathTables!
    for x in 0..na {
        let i = occ_a[x];
        for &j in &occ_a[(x + 1)..na] {
            for &(a, b, g) in &tables.same[i * n + j] {
                if g.abs() * abs_w < eps {
                    break;
                }
                let (au, bu) = (a as usize, b as usize);
                if ((det.alpha >> au) & 1) == 0 && ((det.alpha >> bu) & 1) == 0 {
                    let ph = double_phase(det.alpha, i as u32, j as u32, a as u32, b as u32) as f64;
                    let cand = Det {
                        alpha: (det.alpha ^ (1u64 << i) ^ (1u64 << j))
                            | (1u64 << au)
                            | (1u64 << bu),
                        beta: det.beta,
                    };
                    emit(cand, (ph * g) * weight);
                }
            }
        }
    }
    // Same-spin beta-beta doubles.
    for x in 0..nb {
        let i = occ_b[x];
        for &j in &occ_b[(x + 1)..nb] {
            for &(a, b, g) in &tables.same[i * n + j] {
                if g.abs() * abs_w < eps {
                    break;
                }
                let (au, bu) = (a as usize, b as usize);
                if ((det.beta >> au) & 1) == 0 && ((det.beta >> bu) & 1) == 0 {
                    let ph = double_phase(det.beta, i as u32, j as u32, a as u32, b as u32) as f64;
                    let cand = Det {
                        alpha: det.alpha,
                        beta: (det.beta ^ (1u64 << i) ^ (1u64 << j)) | (1u64 << au) | (1u64 << bu),
                    };
                    emit(cand, (ph * g) * weight);
                }
            }
        }
    }
    // Opposite-spin alpha-beta doubles.
    for &i in &occ_a[..na] {
        for &j in &occ_b[..nb] {
            for &(a, b, g) in &tables.opp[i * n + j] {
                if g.abs() * abs_w < eps {
                    break;
                }
                let (au, bu) = (a as usize, b as usize);
                if ((det.alpha >> au) & 1) == 0 && ((det.beta >> bu) & 1) == 0 {
                    let ph = (single_phase(det.alpha, i as u32, a as u32)
                        * single_phase(det.beta, j as u32, b as u32))
                        as f64;
                    let cand = Det {
                        alpha: (det.alpha ^ (1u64 << i)) | (1u64 << au),
                        beta: (det.beta ^ (1u64 << j)) | (1u64 << bu),
                    };
                    emit(cand, (ph * g) * weight);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn solve(
    fcidump: Option<&str>,
    norb: Option<usize>,
    nelec: Option<usize>,
    ms2: Option<isize>,
    core: f64,
    one_body: &[(usize, usize, f64)],
    two_body: &[(usize, usize, usize, usize, f64)],
    max_determinants: usize,
    epsilon: f64,
    pt2: bool,
) -> Result<Value> {
    ensure!(
        (1..=MAX_DETS).contains(&max_determinants),
        "max_determinants must be in 1..=65536"
    );
    ensure!(
        epsilon.is_finite() && (1e-12..=1.0).contains(&epsilon),
        "epsilon must be in [1e-12, 1.0]"
    );

    let ham = if let Some(text) = fcidump {
        ensure!(text.len() <= (16 << 20), "FCIDUMP too large");
        parse_fcidump(text)?
    } else {
        let norb = norb.context("provide either fcidump or norb and nelec")?;
        let nelec = nelec.context("provide either fcidump or norb and nelec")?;
        let mut h = Hamiltonian::new(norb, nelec, ms2.unwrap_or(0), core)?;
        ensure!(
            one_body.len() <= 100_000 && two_body.len() <= 500_000,
            "too many integrals"
        );
        for &(p, q, val) in one_body {
            ensure!(
                p < norb && q < norb && val.is_finite() && val.abs() <= 1e12,
                "invalid one_body integral"
            );
            h.set_h(p, q, val);
        }
        for &(p, q, r, s, val) in two_body {
            ensure!(
                p < norb
                    && q < norb
                    && r < norb
                    && s < norb
                    && val.is_finite()
                    && val.abs() <= 1e12,
                "invalid two_body integral"
            );
            h.set_v(p, q, r, s, val);
        }
        h
    };

    let na = ham.n_alpha();
    let nb = ham.n_beta();
    let fci_dim = binom_u128(ham.norb, na).saturating_mul(binom_u128(ham.norb, nb));

    let mut orb_order: Vec<usize> = (0..ham.norb).collect();
    orb_order.sort_by(|&a, &b| ham.h(a, a).total_cmp(&ham.h(b, b)).then_with(|| a.cmp(&b)));
    let mut hf_alpha = 0u64;
    for &o in &orb_order[..na] {
        hf_alpha |= 1u64 << o;
    }
    let mut hf_beta = 0u64;
    for &o in &orb_order[..nb] {
        hf_beta |= 1u64 << o;
    }
    let hf_det = Det {
        alpha: hf_alpha,
        beta: hf_beta,
    };
    let hf_energy = ham.diag(hf_det);

    // Knowles-Handy / Olsen string-factorized matrix-free Direct FCI when within budget.
    if fci_dim <= max_determinants as u128 && fci_dim <= DIRECT_FCI_CAP {
        let a_strs = all_strings(ham.norb, na);
        let b_strs = all_strings(ham.norb, nb);
        let (e_var, _, converged) = solve_fci_direct(&ham, &a_strs, &b_strs)?;
        return Ok(json!({
            "norb": ham.norb,
            "nelec": ham.nelec,
            "ms2": ham.ms2,
            "hf_energy": hf_energy,
            "energy_hartree": e_var,
            "energy_pt2": e_var,
            "determinants": fci_dim as usize,
            "fci_space": fci_dim as u64,
            "exact": converged,
            "converged": converged,
        }));
    }

    // Iterative Heat-Bath Selected CI (HCI) with incremental (n-1)-mask CSR + warm-start Davidson.
    let tables = HeatBathTables::build(&ham);
    let mut hci = HciMatrix::new(&ham, hf_det);
    let mut in_space: HashMap<Det, usize> = HashMap::with_capacity(max_determinants.min(4096));
    in_space.insert(hf_det, 0);

    let (mut e_var, mut coeffs, mut converged) = (hf_energy, vec![1.0], true);
    let mut prev_coeffs: Option<Vec<f64>> = None;
    for _iter in 0..6 {
        let (e, c, conv) = hci.solve(prev_coeffs.as_deref());
        e_var = e;
        coeffs = c;
        converged = conv;
        if hci.dets.len() >= max_determinants || (hci.dets.len() as u128) == fci_dim {
            break;
        }
        let mut candidates: HashMap<Det, f64> = HashMap::new();
        for (&d, &ci) in hci.dets.iter().zip(&coeffs) {
            if ci.abs() < 1e-8 {
                continue;
            }
            generate_connected(&ham, &tables, d, ci, epsilon, |cand, score| {
                if !in_space.contains_key(&cand) {
                    let s = score.abs();
                    let entry = candidates.entry(cand).or_insert(0.0);
                    if s > *entry {
                        *entry = s;
                    }
                }
            });
        }
        if candidates.is_empty() {
            break;
        }
        let mut ranked: Vec<(Det, f64)> = candidates.into_iter().collect();
        let room = max_determinants - hci.dets.len();
        if ranked.len() > room {
            ranked.select_nth_unstable_by(room, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            ranked.truncate(room);
        }
        ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut newly_added = Vec::with_capacity(ranked.len());
        for (d, _) in ranked {
            let idx = hci.dets.len() + newly_added.len();
            in_space.insert(d, idx);
            newly_added.push(d);
        }
        hci.push_dets(&ham, &newly_added);
        prev_coeffs = Some(coeffs.clone());
    }

    let exact = (hci.dets.len() as u128) == fci_dim && converged;
    let energy_pt2 = if pt2 && !exact {
        let eps_pt2 = (epsilon * 0.1).max(1e-6);
        let mut ext: HashMap<Det, f64> = HashMap::new();
        for (&d, &ci) in hci.dets.iter().zip(&coeffs) {
            if ci.abs() < 1e-7 {
                continue;
            }
            generate_connected(&ham, &tables, d, ci, eps_pt2, |cand, contrib| {
                if !in_space.contains_key(&cand)
                    && (ext.len() < PT2_EXT_CAP || ext.contains_key(&cand))
                {
                    *ext.entry(cand).or_insert(0.0) += contrib;
                }
            });
        }
        let mut de2 = 0.0;
        for (cand, v_a) in ext {
            let denom = e_var - ham.diag(cand);
            if denom.abs() > 1e-12 {
                de2 += (v_a * v_a) / denom;
            }
        }
        e_var + de2
    } else {
        e_var
    };

    Ok(json!({
        "norb": ham.norb,
        "nelec": ham.nelec,
        "ms2": ham.ms2,
        "hf_energy": hf_energy,
        "energy_hartree": e_var,
        "energy_pt2": energy_pt2,
        "determinants": hci.dets.len(),
        "fci_space": fci_dim.min(u64::MAX as u128) as u64,
        "exact": exact,
        "converged": converged,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h2_sto3g_exact_fci() {
        let fcidump = "\
&FCI NORB=2,NELEC=2,MS2=0,
 ORBSYM=1,1,
 ISYM=1,
&END
 0.674493166211459   1 1 1 1
 0.181287518225649   1 2 1 2
 0.663472101053028   2 2 1 1
 0.697398010250603   2 2 2 2
-1.252477495219820   1 1 0 0
-0.475934275498448   2 2 0 0
 0.713776188000000   0 0 0 0
";
        let out = solve(
            Some(fcidump),
            None,
            None,
            None,
            0.0,
            &[],
            &[],
            64,
            1e-4,
            true,
        )
        .unwrap();
        assert_eq!(out["exact"], true);
        assert_eq!(out["determinants"], 4);
        let hf = out["hf_energy"].as_f64().unwrap();
        let e = out["energy_hartree"].as_f64().unwrap();
        let h00: f64 = 0.713776188 + 2.0 * -1.25247749521982 + 0.674493166211459;
        let h11: f64 = 0.713776188 + 2.0 * -0.475934275498448 + 0.697398010250603;
        let h01: f64 = 0.181287518225649;
        let exact_e = 0.5 * (h00 + h11) - (0.5 * (h00 - h11)).hypot(h01);
        assert!((hf - h00).abs() < 1e-12);
        assert!((e - exact_e).abs() < 1e-12, "got {e}, expected {exact_e}");
    }

    #[test]
    fn direct_fci_matches_explicit_hci_exact() {
        // 6 orbitals, 4 electrons -> C(6,2)^2 = 225 dets (> 64 so Direct FCI Olsen path runs!).
        let norb = 6;
        let one_body = vec![
            (0, 0, -2.1),
            (1, 1, -1.6),
            (2, 2, -0.5),
            (3, 3, 0.2),
            (4, 4, 0.7),
            (5, 5, 1.1),
            (0, 2, 0.09),
            (1, 3, -0.07),
            (2, 4, 0.05),
        ];
        let two_body = vec![
            (0, 0, 0, 0, 0.55),
            (1, 1, 1, 1, 0.50),
            (2, 2, 2, 2, 0.45),
            (3, 3, 3, 3, 0.40),
            (4, 4, 4, 4, 0.35),
            (5, 5, 5, 5, 0.30),
            (0, 0, 1, 1, 0.38),
            (0, 0, 2, 2, 0.28),
            (1, 1, 3, 3, 0.25),
            (0, 2, 1, 3, 0.11),
            (0, 3, 1, 2, 0.08),
            (2, 4, 3, 5, 0.07),
            (0, 2, 0, 2, 0.14),
            (1, 3, 1, 3, 0.13),
        ];
        let mut ham = Hamiltonian::new(norb, 4, 0, 1.0).unwrap();
        for &(p, q, v) in &one_body {
            ham.set_h(p, q, v);
        }
        for &(p, q, r, s, v) in &two_body {
            ham.set_v(p, q, r, s, v);
        }
        let a_strs = all_strings(norb, 2);
        let b_strs = all_strings(norb, 2);
        let (e_direct, _, conv1) = solve_fci_direct(&ham, &a_strs, &b_strs).unwrap();
        assert!(conv1);

        let mut all_dets = Vec::new();
        for &a in &a_strs {
            for &b in &b_strs {
                all_dets.push(Det { alpha: a, beta: b });
            }
        }
        let mut hci = HciMatrix::new(&ham, all_dets[0]);
        hci.push_dets(&ham, &all_dets[1..]);
        let (e_hci, _, conv2) = hci.solve(None);
        assert!(conv2);
        assert!(
            (e_direct - e_hci).abs() < 1e-10,
            "direct={e_direct} vs hci={e_hci}"
        );
    }

    #[test]
    fn four_orbital_hci_and_pt2() {
        let one_body = vec![
            (0, 0, -2.0),
            (1, 1, -1.5),
            (2, 2, -0.2),
            (3, 3, 0.3),
            (0, 2, 0.08),
            (1, 3, -0.06),
        ];
        let two_body = vec![
            (0, 0, 0, 0, 0.6),
            (1, 1, 1, 1, 0.55),
            (2, 2, 2, 2, 0.45),
            (3, 3, 3, 3, 0.4),
            (0, 0, 1, 1, 0.4),
            (0, 0, 2, 2, 0.3),
            (1, 1, 3, 3, 0.3),
            (2, 2, 3, 3, 0.25),
            (0, 2, 1, 3, 0.12),
            (0, 3, 1, 2, 0.09),
            (0, 2, 0, 2, 0.15),
            (1, 3, 1, 3, 0.14),
        ];
        let exact = solve(
            None,
            Some(4),
            Some(4),
            Some(0),
            1.0,
            &one_body,
            &two_body,
            64,
            1e-6,
            true,
        )
        .unwrap();
        let hci = solve(
            None,
            Some(4),
            Some(4),
            Some(0),
            1.0,
            &one_body,
            &two_body,
            16,
            1e-4,
            true,
        )
        .unwrap();
        assert_eq!(exact["exact"], true);
        assert_eq!(hci["exact"], false);
        let e_exact = exact["energy_hartree"].as_f64().unwrap();
        let e_var = hci["energy_hartree"].as_f64().unwrap();
        let e_pt2 = hci["energy_pt2"].as_f64().unwrap();
        assert!(e_var >= e_exact - 1e-10);
        assert!((e_pt2 - e_exact).abs() <= (e_var - e_exact).abs() + 1e-6);
    }
}
