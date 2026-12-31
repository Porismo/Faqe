//! Tier 1 Clifford stabilizer simulator: Shooman (1960) / Batcher (1974) 64-way
//! vertical bit-sliced tableau, Eklundh (1972) 64x64 SWAR transpose, and one-time
//! canonical F_2 Gaussian elimination affine-subspace sampler.
//! See docs/algorithms/circuit.md and https://github.com/Porismo/Perf-Canon.
use super::{Circuit, Op, PauliBits, WORDS};
use crate::kernels::circuit::{
    pauli_mul_phase_word, transpose_64x64, word_cx, word_cz, word_h, word_s, word_sdg,
};
use crate::random::Pcg;
use anyhow::{bail, ensure, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;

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

pub(super) fn run_stabilizer(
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
