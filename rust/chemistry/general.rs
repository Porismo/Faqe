//! General 64-orbital FCIDUMP Quantum Chemistry engine: Exact FCI (when within budget),
//! iterative Heat-Bath Selected CI (HCI), and Epstein-Nesbet PT2 correction.
//! See docs/algorithms/chemistry.md.
use crate::kernels::chemistry::{double_phase, excitation_degree, single_phase};
use anyhow::{bail, ensure, Context, Result};
use nalgebra::{DMatrix, DVector};
use serde_json::{json, Value};
use std::collections::HashMap;

const MAX_ORBS: usize = 64;
const MAX_DETS: usize = 65_536;
const DENSE_ERI_ORBS: usize = 36;
const DIRECT_FCI_CAP: u128 = 4096;
const PT2_EXT_CAP: usize = 200_000;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Det {
    alpha: u64,
    beta: u64,
}

enum EriStore {
    Dense(Vec<f64>),
    Sparse(HashMap<u32, f64>),
}

pub(crate) struct Hamiltonian {
    pub(crate) norb: usize,
    pub(crate) nelec: usize,
    pub(crate) ms2: isize,
    pub(crate) core: f64,
    h1: Vec<f64>,
    eri: EriStore,
}

#[inline]
fn pair_idx(p: usize, q: usize) -> usize {
    let (lo, hi) = if p <= q { (p, q) } else { (q, p) };
    hi * (hi + 1) / 2 + lo
}

#[inline]
fn eri_key(p: usize, q: usize, r: usize, s: usize) -> usize {
    let pq = pair_idx(p, q);
    let rs = pair_idx(r, s);
    let (lo, hi) = if pq <= rs { (pq, rs) } else { (rs, pq) };
    hi * (hi + 1) / 2 + lo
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

        let eri = if norb <= DENSE_ERI_ORBS {
            let np = norb * (norb + 1) / 2;
            EriStore::Dense(vec![0.0; np * (np + 1) / 2])
        } else {
            EriStore::Sparse(HashMap::new())
        };
        Ok(Self {
            norb,
            nelec,
            ms2,
            core,
            h1: vec![0.0; norb * norb],
            eri,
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
        let key = eri_key(p, q, r, s);
        match &self.eri {
            EriStore::Dense(buf) => buf[key],
            EriStore::Sparse(map) => map.get(&(key as u32)).copied().unwrap_or(0.0),
        }
    }

    fn set_v(&mut self, p: usize, q: usize, r: usize, s: usize, val: f64) {
        let key = eri_key(p, q, r, s);
        match &mut self.eri {
            EriStore::Dense(buf) => buf[key] = val,
            EriStore::Sparse(map) => {
                if val.abs() > 1e-15 {
                    map.insert(key as u32, val);
                } else {
                    map.remove(&(key as u32));
                }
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

    fn element(&self, bra: Det, ket: Det) -> f64 {
        let da = excitation_degree(bra.alpha, ket.alpha);
        let db = excitation_degree(bra.beta, ket.beta);
        if da > 2 || db > 2 || da + db > 2 {
            return 0.0;
        }
        match (da, db) {
            (0, 0) => self.diag(bra),
            (1, 0) => {
                let i = (bra.alpha & !ket.alpha).trailing_zeros();
                let a = (ket.alpha & !bra.alpha).trailing_zeros();
                let p = single_phase(bra.alpha, i, a) as f64;
                let (iu, au) = (i as usize, a as usize);
                let mut val = self.h(au, iu);
                let mut common = bra.alpha & ket.alpha;
                while common != 0 {
                    let r = common.trailing_zeros() as usize;
                    common &= common - 1;
                    val += self.v(au, iu, r, r) - self.v(au, r, r, iu);
                }
                let mut b_occ = bra.beta;
                while b_occ != 0 {
                    let r = b_occ.trailing_zeros() as usize;
                    b_occ &= b_occ - 1;
                    val += self.v(au, iu, r, r);
                }
                p * val
            }
            (0, 1) => {
                let i = (bra.beta & !ket.beta).trailing_zeros();
                let a = (ket.beta & !bra.beta).trailing_zeros();
                let p = single_phase(bra.beta, i, a) as f64;
                let (iu, au) = (i as usize, a as usize);
                let mut val = self.h(au, iu);
                let mut common = bra.beta & ket.beta;
                while common != 0 {
                    let r = common.trailing_zeros() as usize;
                    common &= common - 1;
                    val += self.v(au, iu, r, r) - self.v(au, r, r, iu);
                }
                let mut a_occ = bra.alpha;
                while a_occ != 0 {
                    let r = a_occ.trailing_zeros() as usize;
                    a_occ &= a_occ - 1;
                    val += self.v(au, iu, r, r);
                }
                p * val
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

/// Parse an arbitrary FCIDUMP text string into a `Hamiltonian`.
pub(crate) fn parse_fcidump(text: &str) -> Result<Hamiltonian> {
    let end_pos = text
        .find("&END")
        .or_else(|| text.find("&end"))
        .or_else(|| text.find('/'))
        .context("missing FCIDUMP header terminator (&END or /)")?;
    let header = &text[..end_pos];
    let body = if text[end_pos..].starts_with("&END") || text[end_pos..].starts_with("&end") {
        &text[end_pos + 4..]
    } else {
        &text[end_pos + 1..]
    };

    let parse_int_key = |key: &str| -> Option<isize> {
        let upper = header.to_ascii_uppercase();
        let needle = format!("{key}=");
        let pos = upper.find(&needle)?;
        let rest = &upper[pos + needle.len()..];
        let token = rest
            .trim_start()
            .split(|c: char| c == ',' || c.is_whitespace() || c == '/')
            .next()?;
        token.parse::<isize>().ok()
    };

    let norb = parse_int_key("NORB").context("missing NORB in FCIDUMP")?;
    let nelec = parse_int_key("NELEC").context("missing NELEC in FCIDUMP")?;
    let ms2 = parse_int_key("MS2").unwrap_or(0);
    ensure!(norb >= 2 && nelec >= 1, "invalid NORB or NELEC in FCIDUMP");

    let mut ham = Hamiltonian::new(norb as usize, nelec as usize, ms2, 0.0)?;
    for line in body.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('!') || line.starts_with('#') {
            continue;
        }
        let mut fields = line.split_whitespace();
        let val_str = fields.next().context("missing integral value")?;
        // Support Fortran 'D' exponents in FCIDUMP files.
        let val: f64 = val_str
            .replace(['D', 'd'], "E")
            .parse()
            .context("invalid FCIDUMP float")?;
        ensure!(
            val.is_finite() && val.abs() <= 1e12,
            "invalid FCIDUMP integral"
        );
        let ids: Vec<usize> = fields
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(
            ids.len() == 4 && ids.iter().all(|&i| i <= ham.norb),
            "invalid FCIDUMP indices"
        );
        match ids.as_slice() {
            [0, 0, 0, 0] => ham.core = val,
            [p, q, 0, 0] if *p > 0 && *q > 0 => ham.set_h(p - 1, q - 1, val),
            [p, q, r, s] if *p > 0 && *q > 0 && *r > 0 && *s > 0 => {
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
    let mut out = Vec::new();
    let mut mask: u64 = (1u64 << nelec) - 1;
    let limit = if norb == 64 {
        u64::MAX
    } else {
        (1u64 << norb) - 1
    };
    loop {
        out.push(mask);
        if mask == limit || nelec == norb {
            break;
        }
        // Gosper's hack for next k-bit subset of 0..norb.
        let c = mask.isolate_lowest_one();
        let r = mask.wrapping_add(c);
        if r == 0 || r > limit {
            break;
        }
        let next = (((r ^ mask) >> 2) / c) | r;
        if next > limit {
            break;
        }
        mask = next;
    }
    out
}

/// Precomputed Heat-Bath double-excitation lookup tables sorted by decreasing magnitude.
struct HeatBathTables {
    /// For ordered `(i, j)` with `i < j`: `(a, b, |g|)` with `a < b`, sorted descending.
    same: Vec<Vec<(u8, u8, f64)>>,
    /// For `(i, j)`: `(a, b, |g|)` sorted descending.
    opp: Vec<Vec<(u8, u8, f64)>>,
    norb: usize,
}

impl HeatBathTables {
    fn build(ham: &Hamiltonian) -> Self {
        let n = ham.norb;
        let mut same = vec![Vec::new(); n * n];
        let mut opp = vec![Vec::new(); n * n];
        for i in 0..n {
            for j in 0..n {
                let mut o_list = Vec::new();
                for a in 0..n {
                    if a == i {
                        continue;
                    }
                    for b in 0..n {
                        if b == j {
                            continue;
                        }
                        let g = ham.v(a, i, b, j).abs();
                        if g > 1e-10 {
                            o_list.push((a as u8, b as u8, g));
                        }
                    }
                }
                o_list.sort_by(|x, y| y.2.total_cmp(&x.2));
                opp[i * n + j] = o_list;

                if i < j {
                    let mut s_list = Vec::new();
                    for a in 0..n {
                        if a == i || a == j {
                            continue;
                        }
                        for b in (a + 1)..n {
                            if b == i || b == j {
                                continue;
                            }
                            let g = (ham.v(a, i, b, j) - ham.v(a, j, b, i)).abs();
                            if g > 1e-10 {
                                s_list.push((a as u8, b as u8, g));
                            }
                        }
                    }
                    s_list.sort_by(|x, y| y.2.total_cmp(&x.2));
                    same[i * n + j] = s_list;
                }
            }
        }
        Self { same, opp, norb: n }
    }
}

/// Build sparse CSR representation of Hamiltonian in `dets` basis and solve lowest eigenpair.
fn solve_subspace(ham: &Hamiltonian, dets: &[Det]) -> Result<(f64, Vec<f64>, bool)> {
    let m = dets.len();
    if m == 1 {
        return Ok((ham.diag(dets[0]), vec![1.0], true));
    }
    if m <= 64 {
        let mut mat = DMatrix::zeros(m, m);
        for i in 0..m {
            mat[(i, i)] = ham.diag(dets[i]);
            for j in (i + 1)..m {
                let h = ham.element(dets[i], dets[j]);
                if h.abs() > 1e-14 {
                    mat[(i, j)] = h;
                    mat[(j, i)] = h;
                }
            }
        }
        let eig = mat.symmetric_eigen();
        let (k, e) = eig.eigenvalues.argmin();
        let v: Vec<f64> = (0..m).map(|i| eig.eigenvectors[(i, k)]).collect();
        return Ok((e, v, true));
    }

    // Sparse CSR build using alpha/beta bitmask fast rejection.
    let mut diag = vec![0.0; m];
    let mut row_entries: Vec<Vec<(u32, f64)>> = vec![Vec::new(); m];
    for i in 0..m {
        let di = dets[i];
        let d_val = ham.diag(di);
        diag[i] = d_val;
        row_entries[i].push((i as u32, d_val));
        for j in (i + 1)..m {
            let dj = dets[j];
            let diff = (di.alpha ^ dj.alpha).count_ones() + (di.beta ^ dj.beta).count_ones();
            if diff <= 4 {
                let h = ham.element(di, dj);
                if h.abs() > 1e-13 {
                    row_entries[i].push((j as u32, h));
                    row_entries[j].push((i as u32, h));
                }
            }
        }
    }

    let apply = |x: &DVector<f64>| -> DVector<f64> {
        DVector::from_iterator(
            m,
            row_entries.iter().map(|row| {
                row.iter()
                    .map(|&(col, val)| val * x[col as usize])
                    .sum::<f64>()
            }),
        )
    };

    // Restarted Davidson initialized from lowest diagonal determinant.
    let init = diag
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let max_sub = 24.min(m);
    let mut basis: Vec<DVector<f64>> = Vec::with_capacity(max_sub);
    let mut images: Vec<DVector<f64>> = Vec::with_capacity(max_sub);
    let mut trial = DVector::zeros(m);
    trial[init] = 1.0;
    let mut h_sub = DMatrix::zeros(max_sub, max_sub);
    let mut last_e = diag[init];
    let mut last_x = trial.clone();

    for _ in 0..200 {
        for _ in 0..2 {
            for v in &basis {
                trial.axpy(-trial.dot(v), v, 1.0);
            }
        }
        let nrm = trial.norm();
        if nrm <= 1e-14 {
            return Ok((last_e, last_x.iter().copied().collect(), true));
        }
        trial /= nrm;
        let image = apply(&trial);
        let k = basis.len();
        basis.push(trial);
        for r in 0..=k {
            let dot = basis[r].dot(&image);
            h_sub[(k, r)] = dot;
            h_sub[(r, k)] = dot;
        }
        images.push(image);
        let eig = h_sub
            .view((0, 0), (k + 1, k + 1))
            .into_owned()
            .symmetric_eigen();
        let (idx, e) = eig.eigenvalues.argmin();
        let mut x = DVector::zeros(m);
        let mut res = DVector::zeros(m);
        for i in 0..=k {
            let coeff = eig.eigenvectors[(i, idx)];
            x.axpy(coeff, &basis[i], 1.0);
            res.axpy(coeff, &images[i], 1.0);
        }
        res.axpy(-e, &x, 1.0);
        last_e = e;
        last_x = x;
        if res.norm() < 1e-8 {
            return Ok((last_e, last_x.iter().copied().collect(), true));
        }
        if basis.len() == max_sub {
            basis.clear();
            images.clear();
            trial = last_x.clone();
        } else {
            for i in 0..m {
                let denom = (diag[i] - e).abs().max(0.05);
                res[i] /= denom;
            }
            trial = res;
        }
    }
    Ok((last_e, last_x.iter().copied().collect(), false))
}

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

    // Collect occupied orbital lists.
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

    // Singles (alpha & beta)
    for &i in &occ_a[..na] {
        for a in 0..n {
            if (det.alpha >> a) & 1 == 0 {
                let cand = Det {
                    alpha: (det.alpha ^ (1u64 << i)) | (1u64 << a),
                    beta: det.beta,
                };
                let h = ham.element(det, cand);
                if (h * abs_w).abs() >= eps {
                    emit(cand, h * weight);
                }
            }
        }
    }
    for &i in &occ_b[..nb] {
        for a in 0..n {
            if (det.beta >> a) & 1 == 0 {
                let cand = Det {
                    alpha: det.alpha,
                    beta: (det.beta ^ (1u64 << i)) | (1u64 << a),
                };
                let h = ham.element(det, cand);
                if (h * abs_w).abs() >= eps {
                    emit(cand, h * weight);
                }
            }
        }
    }

    // Same-spin alpha-alpha doubles via Heat-Bath sorted tables.
    for x in 0..na {
        let i = occ_a[x];
        for &j in &occ_a[(x + 1)..na] {
            for &(a, b, g) in &tables.same[i * n + j] {
                if g * abs_w < eps {
                    break;
                }
                let (au, bu) = (a as usize, b as usize);
                if ((det.alpha >> au) & 1) == 0 && ((det.alpha >> bu) & 1) == 0 {
                    let cand = Det {
                        alpha: (det.alpha ^ (1u64 << i) ^ (1u64 << j))
                            | (1u64 << au)
                            | (1u64 << bu),
                        beta: det.beta,
                    };
                    let h = ham.element(det, cand);
                    if (h * abs_w).abs() >= eps {
                        emit(cand, h * weight);
                    }
                }
            }
        }
    }
    // Same-spin beta-beta doubles.
    for x in 0..nb {
        let i = occ_b[x];
        for &j in &occ_b[(x + 1)..nb] {
            for &(a, b, g) in &tables.same[i * n + j] {
                if g * abs_w < eps {
                    break;
                }
                let (au, bu) = (a as usize, b as usize);
                if ((det.beta >> au) & 1) == 0 && ((det.beta >> bu) & 1) == 0 {
                    let cand = Det {
                        alpha: det.alpha,
                        beta: (det.beta ^ (1u64 << i) ^ (1u64 << j)) | (1u64 << au) | (1u64 << bu),
                    };
                    let h = ham.element(det, cand);
                    if (h * abs_w).abs() >= eps {
                        emit(cand, h * weight);
                    }
                }
            }
        }
    }
    // Opposite-spin alpha-beta doubles.
    for &i in &occ_a[..na] {
        for &j in &occ_b[..nb] {
            for &(a, b, g) in &tables.opp[i * n + j] {
                if g * abs_w < eps {
                    break;
                }
                let (au, bu) = (a as usize, b as usize);
                if ((det.alpha >> au) & 1) == 0 && ((det.beta >> bu) & 1) == 0 {
                    let cand = Det {
                        alpha: (det.alpha ^ (1u64 << i)) | (1u64 << au),
                        beta: (det.beta ^ (1u64 << j)) | (1u64 << bu),
                    };
                    let h = ham.element(det, cand);
                    if (h * abs_w).abs() >= eps {
                        emit(cand, h * weight);
                    }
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

    // Reference Hartree-Fock determinant: lowest-energy `na` alpha and `nb` beta orbitals.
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

    // Direct exact FCI when total Hilbert space is compact and within max_determinants.
    if fci_dim <= max_determinants as u128 && fci_dim <= DIRECT_FCI_CAP {
        let a_strs = all_strings(ham.norb, na);
        let b_strs = all_strings(ham.norb, nb);
        let mut dets = Vec::with_capacity(fci_dim as usize);
        for &a in &a_strs {
            for &b in &b_strs {
                dets.push(Det { alpha: a, beta: b });
            }
        }
        let (e_var, _, converged) = solve_subspace(&ham, &dets)?;
        return Ok(json!({
            "norb": ham.norb,
            "nelec": ham.nelec,
            "ms2": ham.ms2,
            "hf_energy": hf_energy,
            "energy_hartree": e_var,
            "energy_pt2": e_var,
            "determinants": dets.len(),
            "fci_space": fci_dim as u64,
            "exact": converged,
            "converged": converged,
        }));
    }

    // Iterative Heat-Bath Selected CI (HCI).
    let tables = HeatBathTables::build(&ham);
    let mut dets = vec![hf_det];
    let mut in_space: HashMap<Det, usize> = HashMap::new();
    in_space.insert(hf_det, 0);

    let (mut e_var, mut coeffs, mut converged) = (hf_energy, vec![1.0], true);
    for _iter in 0..6 {
        let (e, c, conv) = solve_subspace(&ham, &dets)?;
        e_var = e;
        coeffs = c;
        converged = conv;
        if dets.len() >= max_determinants || (dets.len() as u128) == fci_dim {
            break;
        }
        let mut candidates: HashMap<Det, f64> = HashMap::new();
        for (&d, &ci) in dets.iter().zip(&coeffs) {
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
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let room = max_determinants - dets.len();
        for (d, _) in ranked.into_iter().take(room) {
            let idx = dets.len();
            in_space.insert(d, idx);
            dets.push(d);
        }
    }

    let exact = (dets.len() as u128) == fci_dim && converged;
    let energy_pt2 = if pt2 && !exact {
        let eps_pt2 = (epsilon * 0.1).max(1e-6);
        let mut ext: HashMap<Det, f64> = HashMap::new();
        for (&d, &ci) in dets.iter().zip(&coeffs) {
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
        "determinants": dets.len(),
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
        // Canonical H2 STO-3G at R = 0.7414 Angstrom (Szabo & Ostlund Table 3.15 / PySCF standard).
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
        // Analytical 2x2 FCI eigenvalue:
        // H00 = 0.713776188 + 2*(-1.252477495219820) + 0.674493166211459 = -1.116685636228181
        // H11 = 0.713776188 + 2*(-0.475934275498448) + 0.697398010250603 = +0.459305647253707
        // H01 = 0.181287518225649
        let h00: f64 = 0.713776188 + 2.0 * -1.25247749521982 + 0.674493166211459;
        let h11: f64 = 0.713776188 + 2.0 * -0.475934275498448 + 0.697398010250603;
        let h01: f64 = 0.181287518225649;
        let exact_e = 0.5 * (h00 + h11) - (0.5 * (h00 - h11)).hypot(h01);
        assert!((hf - h00).abs() < 1e-12);
        assert!((e - exact_e).abs() < 1e-12, "got {e}, expected {exact_e}");
    }

    #[test]
    fn four_orbital_hci_and_pt2() {
        // 4 spatial orbitals, 4 electrons (FCI dim = C(4,2)^2 = 36), compare HCI(max_dets=16)+PT2 vs exact FCI!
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
        // Variational principle: E_var >= E_exact, and PT2 improves toward E_exact!
        assert!(e_var >= e_exact - 1e-10);
        assert!((e_pt2 - e_exact).abs() <= (e_var - e_exact).abs() + 1e-6);
    }
}
