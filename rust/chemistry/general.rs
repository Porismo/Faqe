//! General 64-orbital FCIDUMP Quantum Chemistry engine featuring:
//! - Full 64-orbital flat 8-fold symmetric dense ERI storage (zero HashMap lookups)
//! - Knowles-Handy (1984) / Olsen et al. (1988) alpha-beta string-factorized matrix-free
//!   Direct FCI (eliminating O(N_det^2) Slater-Condon scans)
//! - Incremental (n-1)-mask excitation-indexed SoA CSR Selected CI (HCI)
//! - Sparse O(nnz(ERI)) signed Heat-Bath lookup tables (zero redundant ham.element calls)
//! - Warm-start Olsen (1990) orthogonalized Davidson eigensolver with preallocated scratch
//! - Zero-allocation streaming FCIDUMP parser and division-free Gosper enumeration.
//!
//! See docs/algorithms/chemistry.md and https://github.com/Porismo/Perf-Canon.
use super::fci::solve_fci_direct;
use super::hci::{generate_connected, HciMatrix, HeatBathTables};
use crate::kernels::chemistry::{double_phase, excitation_degree, next_combination, single_phase};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Fast deterministic FxHash for `u64` and `Det` keys (eliminates SipHash overhead in HCI/PT2).
#[derive(Default)]
pub(super) struct FxHasher(u64);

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

pub(super) type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

const MAX_ORBS: usize = 64;
const MAX_DETS: usize = 65_536;
const DIRECT_FCI_CAP: u128 = 4096;
const PT2_EXT_CAP: usize = 200_000;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct Det {
    pub(super) alpha: u64,
    pub(super) beta: u64,
}

pub(crate) struct Hamiltonian {
    pub(crate) norb: usize,
    pub(crate) nelec: usize,
    pub(crate) ms2: isize,
    pub(crate) core: f64,
    h1: Vec<f64>,
    /// L1-resident Coulomb `J[p, q] = (pp|qq)` and same-spin `JK[p, q] = (pp|qq) - (pq|qp)` tables
    /// (`<= 32 KiB` each at `norb = 64`), eliminating `eri_key` lookups in `diag()`.
    j_mat: Vec<f64>,
    jk_mat: Vec<f64>,
    /// Full 8-fold symmetric dense ERI table up to 64 orbitals (<= 17.3 MiB at norb=64).
    eri: Vec<f64>,
    /// Recorded canonical nonzero ERI tuples `(p, q, r, s)` for O(nnz) table builds.
    pub(super) nonzero_keys: Vec<(u8, u8, u8, u8)>,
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
            j_mat: vec![0.0; norb * norb],
            jk_mat: vec![0.0; norb * norb],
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
    pub(super) fn h(&self, p: usize, q: usize) -> f64 {
        self.h1[p * self.norb + q]
    }

    fn set_h(&mut self, p: usize, q: usize, val: f64) {
        self.h1[p * self.norb + q] = val;
        self.h1[q * self.norb + p] = val;
    }

    #[inline]
    pub(super) fn v(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        self.eri[eri_key(p, q, r, s)]
    }

    fn set_v(&mut self, p: usize, q: usize, r: usize, s: usize, val: f64) {
        let key = eri_key(p, q, r, s);
        let prev = self.eri[key];
        self.eri[key] = val;
        // Maintain L1-resident J and JK diagonal tables in O(1).
        let n = self.norb;
        if p == q && r == s {
            let delta = val - prev;
            self.j_mat[p * n + r] += delta;
            self.jk_mat[p * n + r] += delta;
            if p != r {
                self.j_mat[r * n + p] += delta;
                self.jk_mat[r * n + p] += delta;
            }
        }
        if (p == r && q == s) || (p == s && q == r) {
            let delta = val - prev;
            self.jk_mat[p * n + q] -= delta;
            if p != q {
                self.jk_mat[q * n + p] -= delta;
            }
        }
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

    pub(super) fn diag(&self, d: Det) -> f64 {
        let n = self.norb;
        let mut e = self.core;
        let mut a_bits = d.alpha;
        while a_bits != 0 {
            let p = a_bits.trailing_zeros() as usize;
            a_bits &= a_bits - 1;
            let row = p * n;
            e += self.h1[row + p];
            let mut a2 = a_bits;
            while a2 != 0 {
                let q = a2.trailing_zeros() as usize;
                a2 &= a2 - 1;
                e += self.jk_mat[row + q];
            }
            let mut b2 = d.beta;
            while b2 != 0 {
                let q = b2.trailing_zeros() as usize;
                b2 &= b2 - 1;
                e += self.j_mat[row + q];
            }
        }
        let mut b_bits = d.beta;
        while b_bits != 0 {
            let p = b_bits.trailing_zeros() as usize;
            b_bits &= b_bits - 1;
            let row = p * n;
            e += self.h1[row + p];
            let mut b2 = b_bits;
            while b2 != 0 {
                let q = b2.trailing_zeros() as usize;
                b2 &= b2 - 1;
                e += self.jk_mat[row + q];
            }
        }
        e
    }

    /// Direct alpha single-excitation matrix element `<det | H | det(i -> a)_alpha>`.
    #[inline]
    pub(super) fn single_alpha(&self, det: Det, i: usize, a: usize) -> f64 {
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
    pub(super) fn single_beta(&self, det: Det, i: usize, a: usize) -> f64 {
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

    pub(super) fn element(&self, bra: Det, ket: Det) -> f64 {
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

pub struct ChemistryConfig<'a> {
    pub fcidump: Option<&'a str>,
    pub norb: Option<usize>,
    pub nelec: Option<usize>,
    pub ms2: Option<isize>,
    pub core: f64,
    pub one_body: &'a [(usize, usize, f64)],
    pub two_body: &'a [(usize, usize, usize, usize, f64)],
    pub max_determinants: usize,
    pub epsilon: f64,
    pub pt2: bool,
}

pub fn solve(cfg: &ChemistryConfig<'_>) -> Result<Value> {
    let &ChemistryConfig {
        fcidump,
        norb,
        nelec,
        ms2,
        core,
        one_body,
        two_body,
        max_determinants,
        epsilon,
        pt2,
    } = cfg;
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
    let mut in_space: FxHashMap<Det, usize> =
        FxHashMap::with_capacity_and_hasher(max_determinants.min(4096), Default::default());
    in_space.insert(hf_det, 0);

    let (mut e_var, mut coeffs, mut converged) = (hf_energy, vec![1.0], true);
    let mut prev_coeffs: Option<Vec<f64>> = None;
    let mut candidates: FxHashMap<Det, f64> = FxHashMap::default();
    for _iter in 0..6 {
        let (e, c, conv) = hci.solve(prev_coeffs.as_deref());
        e_var = e;
        coeffs = c;
        converged = conv;
        if hci.dets.len() >= max_determinants || (hci.dets.len() as u128) == fci_dim {
            break;
        }
        candidates.clear();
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
        let mut ranked: Vec<(Det, f64)> = candidates.drain().collect();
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
        let mut ext: FxHashMap<Det, f64> =
            FxHashMap::with_capacity_and_hasher(4096, Default::default());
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
        let out = solve(&ChemistryConfig {
            fcidump: Some(fcidump),
            norb: None,
            nelec: None,
            ms2: None,
            core: 0.0,
            one_body: &[],
            two_body: &[],
            max_determinants: 64,
            epsilon: 1e-4,
            pt2: true,
        })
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
        let exact = solve(&ChemistryConfig {
            fcidump: None,
            norb: Some(4),
            nelec: Some(4),
            ms2: Some(0),
            core: 1.0,
            one_body: &one_body,
            two_body: &two_body,
            max_determinants: 64,
            epsilon: 1e-6,
            pt2: true,
        })
        .unwrap();
        let hci = solve(&ChemistryConfig {
            fcidump: None,
            norb: Some(4),
            nelec: Some(4),
            ms2: Some(0),
            core: 1.0,
            one_body: &one_body,
            two_body: &two_body,
            max_determinants: 16,
            epsilon: 1e-4,
            pt2: true,
        })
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
