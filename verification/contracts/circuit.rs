#![no_std]
#![forbid(unsafe_code)]

#[path = "../../src/faqe/native/kernels/circuit.rs"]
mod kernel;
use kernel::{
    conjugate_cx, conjugate_cz, conjugate_h, conjugate_s, conjugate_sdg, pauli_mul_phase,
    pauli_mul_phase_word, symplectic_anticommute, transpose_64x64, word_cx, word_cz, word_h,
    word_s, word_sdg,
};

#[cfg(kani)]
fn mul2(
    p1: (bool, bool, bool, bool, u8),
    p2: (bool, bool, bool, bool, u8),
) -> (bool, bool, bool, bool, u8) {
    let e = (p1.4
        + p2.4
        + pauli_mul_phase(p1.0, p1.1, p2.0, p2.1)
        + pauli_mul_phase(p1.2, p1.3, p2.2, p2.3))
        & 3;
    (p1.0 ^ p2.0, p1.1 ^ p2.1, p1.2 ^ p2.2, p1.3 ^ p2.3, e)
}

#[cfg(kani)]
#[kani::proof]
fn clifford_preserves_pauli_algebra() {
    let x1: bool = kani::any();
    let z1: bool = kani::any();
    let x2: bool = kani::any();
    let z2: bool = kani::any();

    // H^2 = I, S * Sdg = I, S^4 = I
    let (hx, hz, hf) = conjugate_h(x1, z1);
    let (hhx, hhz, hhf) = conjugate_h(hx, hz);
    assert!(hhx == x1 && hhz == z1 && !(hf ^ hhf));

    let (sx, sz, sf) = conjugate_s(x1, z1);
    let (ux, uz, uf) = conjugate_sdg(sx, sz);
    assert!(ux == x1 && uz == z1 && !(sf ^ uf));

    // CX^2 = I, CZ^2 = I, CZ = H_1 CX H_1
    let (cx1, cz1, cx2, cz2, cf) = conjugate_cx(x1, z1, x2, z2);
    let (ccx1, ccz1, ccx2, ccz2, ccf) = conjugate_cx(cx1, cz1, cx2, cz2);
    assert!(ccx1 == x1 && ccz1 == z1 && ccx2 == x2 && ccz2 == z2 && !(cf ^ ccf));

    let (zx1, zz1, zx2, zz2, zf) = conjugate_cz(x1, z1, x2, z2);
    let (zzx1, zzz1, zzx2, zzz2, zzf) = conjugate_cz(zx1, zz1, zx2, zz2);
    assert!(zzx1 == x1 && zzz1 == z1 && zzx2 == x2 && zzz2 == z2 && !(zf ^ zzf));

    // Verify CZ = H_target CX H_target
    let (t1x, t1z, f1) = conjugate_h(x2, z2);
    let (m1x, m1z, m2x, m2z, f2) = conjugate_cx(x1, z1, t1x, t1z);
    let (t2x, t2z, f3) = conjugate_h(m2x, m2z);
    assert!(m1x == zx1 && m1z == zz1 && t2x == zx2 && t2z == zz2 && (f1 ^ f2 ^ f3) == zf);

    // Homomorphism: CX (P * Q) CX = (CX P CX) * (CX Q CX)
    let qx1: bool = kani::any();
    let qz1: bool = kani::any();
    let qx2: bool = kani::any();
    let qz2: bool = kani::any();
    let prod = mul2((x1, z1, x2, z2, 0), (qx1, qz1, qx2, qz2, 0));
    let (px1, pz1, px2, pz2, pf) = conjugate_cx(prod.0, prod.1, prod.2, prod.3);
    let lhs = (px1, pz1, px2, pz2, (prod.4 + if pf { 2 } else { 0 }) & 3);

    let (qx1c, qz1c, qx2c, qz2c, qf) = conjugate_cx(qx1, qz1, qx2, qz2);
    let rhs = mul2(
        (cx1, cz1, cx2, cz2, if cf { 2 } else { 0 }),
        (qx1c, qz1c, qx2c, qz2c, if qf { 2 } else { 0 }),
    );
    assert!(lhs == rhs);

    // Symplectic anticommutation invariant under CX
    let a_before = symplectic_anticommute(
        (x1 as u64) | ((x2 as u64) << 1),
        (z1 as u64) | ((z2 as u64) << 1),
        (qx1 as u64) | ((qx2 as u64) << 1),
        (qz1 as u64) | ((qz2 as u64) << 1),
    );
    let a_after = symplectic_anticommute(
        (cx1 as u64) | ((cx2 as u64) << 1),
        (cz1 as u64) | ((cz2 as u64) << 1),
        (qx1c as u64) | ((qx2c as u64) << 1),
        (qz1c as u64) | ((qz2c as u64) << 1),
    );
    assert!(a_before == a_after);
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(6)]
fn bitsliced_clifford_and_phase_match_scalar() {
    let x1 = (kani::any::<u8>() & 15) as u64;
    let z1 = (kani::any::<u8>() & 15) as u64;
    let x2 = (kani::any::<u8>() & 15) as u64;
    let z2 = (kani::any::<u8>() & 15) as u64;
    let r0 = (kani::any::<u8>() & 15) as u64;

    // 1. Word-parallel pauli_mul_phase_word matches scalar sum over 4 qubits.
    let mut scalar_phase = 0u32;
    for q in 0..4 {
        scalar_phase += pauli_mul_phase(
            ((x1 >> q) & 1) != 0,
            ((z1 >> q) & 1) != 0,
            ((x2 >> q) & 1) != 0,
            ((z2 >> q) & 1) != 0,
        ) as u32;
    }
    assert!(pauli_mul_phase_word(x1, z1, x2, z2) == (scalar_phase & 3));

    // 2. Bit-sliced word_h, word_s, word_sdg, word_cx, word_cz match scalar lane-by-lane.
    let (mut hx, mut hz, mut hr) = (x1, z1, r0);
    word_h(&mut hx, &mut hz, &mut hr);
    let (mut sz, mut sr) = (z1, r0);
    word_s(x1, &mut sz, &mut sr);
    let (mut dz, mut dr) = (z1, r0);
    word_sdg(x1, &mut dz, &mut dr);
    let (mut czc, mut cxt, mut cr) = (z1, x2, r0);
    word_cx(x1, &mut czc, &mut cxt, z2, &mut cr);
    let (mut zza, mut zzb, mut zr) = (z1, z2, r0);
    word_cz(x1, &mut zza, x2, &mut zzb, &mut zr);

    for lane in 0..4 {
        let bx1 = ((x1 >> lane) & 1) != 0;
        let bz1 = ((z1 >> lane) & 1) != 0;
        let bx2 = ((x2 >> lane) & 1) != 0;
        let bz2 = ((z2 >> lane) & 1) != 0;
        let br0 = ((r0 >> lane) & 1) != 0;

        let (ehx, ehz, ehf) = conjugate_h(bx1, bz1);
        assert!((((hx >> lane) & 1) != 0) == ehx);
        assert!((((hz >> lane) & 1) != 0) == ehz);
        assert!((((hr >> lane) & 1) != 0) == (br0 ^ ehf));

        let (_, esz, esf) = conjugate_s(bx1, bz1);
        assert!((((sz >> lane) & 1) != 0) == esz);
        assert!((((sr >> lane) & 1) != 0) == (br0 ^ esf));

        let (_, edz, edf) = conjugate_sdg(bx1, bz1);
        assert!((((dz >> lane) & 1) != 0) == edz);
        assert!((((dr >> lane) & 1) != 0) == (br0 ^ edf));

        let (_, eczc, ecxt, _, ecf) = conjugate_cx(bx1, bz1, bx2, bz2);
        assert!((((czc >> lane) & 1) != 0) == eczc);
        assert!((((cxt >> lane) & 1) != 0) == ecxt);
        assert!((((cr >> lane) & 1) != 0) == (br0 ^ ecf));

        let (_, ezza, _, ezzb, ezf) = conjugate_cz(bx1, bz1, bx2, bz2);
        assert!((((zza >> lane) & 1) != 0) == ezza);
        assert!((((zzb >> lane) & 1) != 0) == ezzb);
        assert!((((zr >> lane) & 1) != 0) == (br0 ^ ezf));
    }
}

#[cfg(test)]
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
struct C {
    re: i32,
    im: i32,
}
#[cfg(test)]
impl C {
    const ZERO: C = C { re: 0, im: 0 };
    const ONE: C = C { re: 1, im: 0 };
    const I: C = C { re: 0, im: 1 };
    fn add(self, o: C) -> C {
        C {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }
    fn mul(self, o: C) -> C {
        C {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
    fn conj(self) -> C {
        C {
            re: self.re,
            im: -self.im,
        }
    }
}

#[cfg(test)]
fn pauli_mat(x: bool, z: bool) -> [[C; 2]; 2] {
    match (x, z) {
        (false, false) => [[C::ONE, C::ZERO], [C::ZERO, C::ONE]],
        (true, false) => [[C::ZERO, C::ONE], [C::ONE, C::ZERO]],
        (false, true) => [[C::ONE, C::ZERO], [C::ZERO, C { re: -1, im: 0 }]],
        (true, true) => [[C::ZERO, C { re: 0, im: -1 }], [C::I, C::ZERO]],
    }
}

#[cfg(test)]
fn kron(a: [[C; 2]; 2], b: [[C; 2]; 2]) -> [[C; 4]; 4] {
    let mut out = [[C::ZERO; 4]; 4];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                for l in 0..2 {
                    out[2 * i + k][2 * j + l] = a[i][j].mul(b[k][l]);
                }
            }
        }
    }
    out
}

#[cfg(test)]
fn mat_mul4(a: [[C; 4]; 4], b: [[C; 4]; 4]) -> [[C; 4]; 4] {
    let mut out = [[C::ZERO; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut s = C::ZERO;
            for k in 0..4 {
                s = s.add(a[i][k].mul(b[k][j]));
            }
            out[i][j] = s;
        }
    }
    out
}

#[cfg(test)]
fn dagger4(a: [[C; 4]; 4]) -> [[C; 4]; 4] {
    let mut out = [[C::ZERO; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = a[j][i].conj();
        }
    }
    out
}

#[cfg(test)]
fn scale4(a: [[C; 4]; 4], s: C) -> [[C; 4]; 4] {
    let mut out = [[C::ZERO; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = a[i][j].mul(s);
        }
    }
    out
}

#[test]
fn oracle() {
    let phases = [
        C::ONE,
        C::I,
        C { re: -1, im: 0 },
        C { re: 0, im: -1 },
    ];
    let paulis = [(false, false), (true, false), (false, true), (true, true)];

    for &(x1, z1) in &paulis {
        for &(x2, z2) in &paulis {
            let e = pauli_mul_phase(x1, z1, x2, z2);
            let m1 = kron(pauli_mat(x1, z1), pauli_mat(false, false));
            let m2 = kron(pauli_mat(x2, z2), pauli_mat(false, false));
            let got = scale4(
                kron(pauli_mat(x1 ^ x2, z1 ^ z2), pauli_mat(false, false)),
                phases[e as usize],
            );
            assert_eq!(mat_mul4(m1, m2), got);
        }
    }

    // Verify Eklundh 64x64 SWAR transpose and 64-way pauli_mul_phase_word.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state
    };
    for _ in 0..200 {
        let mut mat = [0u64; 64];
        for row in &mut mat {
            *row = next_u64();
        }
        let orig = mat;
        transpose_64x64(&mut mat);
        for r in 0..64 {
            for c in 0..64 {
                assert_eq!((mat[c] >> r) & 1, (orig[r] >> c) & 1);
            }
        }
        transpose_64x64(&mut mat);
        assert_eq!(mat, orig);

        let (x1, z1, x2, z2) = (next_u64(), next_u64(), next_u64(), next_u64());
        let mut ref_p = 0u32;
        for q in 0..64 {
            ref_p += pauli_mul_phase(
                ((x1 >> q) & 1) != 0,
                ((z1 >> q) & 1) != 0,
                ((x2 >> q) & 1) != 0,
                ((z2 >> q) & 1) != 0,
            ) as u32;
        }
        assert_eq!(pauli_mul_phase_word(x1, z1, x2, z2), ref_p & 3);
    }

    let h2 = [
        [C::ONE, C::ONE],
        [C::ONE, C { re: -1, im: 0 }],
    ];
    let s2 = [[C::ONE, C::ZERO], [C::ZERO, C::I]];
    let sdg2 = [[C::ONE, C::ZERO], [C::ZERO, C { re: 0, im: -1 }]];
    let i2 = pauli_mat(false, false);

    let h_mat = kron(h2, i2);
    let s_mat = kron(s2, i2);
    let sdg_mat = kron(sdg2, i2);

    for &(x, z) in &paulis {
        let p = kron(pauli_mat(x, z), i2);
        let (hx, hz, hf) = conjugate_h(x, z);
        let expected_h = scale4(
            kron(pauli_mat(hx, hz), i2),
            C {
                re: if hf { -2 } else { 2 },
                im: 0,
            },
        );
        assert_eq!(mat_mul4(mat_mul4(h_mat, p), dagger4(h_mat)), expected_h);

        let (sx, sz, sf) = conjugate_s(x, z);
        let expected_s = scale4(
            kron(pauli_mat(sx, sz), i2),
            C {
                re: if sf { -1 } else { 1 },
                im: 0,
            },
        );
        assert_eq!(mat_mul4(mat_mul4(s_mat, p), dagger4(s_mat)), expected_s);

        let (dx, dz, df) = conjugate_sdg(x, z);
        let expected_d = scale4(
            kron(pauli_mat(dx, dz), i2),
            C {
                re: if df { -1 } else { 1 },
                im: 0,
            },
        );
        assert_eq!(mat_mul4(mat_mul4(sdg_mat, p), dagger4(sdg_mat)), expected_d);
    }

    let cx = [
        [C::ONE, C::ZERO, C::ZERO, C::ZERO],
        [C::ZERO, C::ONE, C::ZERO, C::ZERO],
        [C::ZERO, C::ZERO, C::ZERO, C::ONE],
        [C::ZERO, C::ZERO, C::ONE, C::ZERO],
    ];
    let cz = [
        [C::ONE, C::ZERO, C::ZERO, C::ZERO],
        [C::ZERO, C::ONE, C::ZERO, C::ZERO],
        [C::ZERO, C::ZERO, C::ONE, C::ZERO],
        [C::ZERO, C::ZERO, C::ZERO, C { re: -1, im: 0 }],
    ];

    for &(x1, z1) in &paulis {
        for &(x2, z2) in &paulis {
            let p = kron(pauli_mat(x1, z1), pauli_mat(x2, z2));
            let (cx1, cz1, cx2, cz2, cf) = conjugate_cx(x1, z1, x2, z2);
            let exp_cx = scale4(
                kron(pauli_mat(cx1, cz1), pauli_mat(cx2, cz2)),
                C {
                    re: if cf { -1 } else { 1 },
                    im: 0,
                },
            );
            assert_eq!(mat_mul4(mat_mul4(cx, p), dagger4(cx)), exp_cx);

            let (zx1, zz1, zx2, zz2, zf) = conjugate_cz(x1, z1, x2, z2);
            let exp_cz = scale4(
                kron(pauli_mat(zx1, zz1), pauli_mat(zx2, zz2)),
                C {
                    re: if zf { -1 } else { 1 },
                    im: 0,
                },
            );
            assert_eq!(mat_mul4(mat_mul4(cz, p), dagger4(cz)), exp_cz);
            for &(qx1, qz1) in &paulis {
                for &(qx2, qz2) in &paulis {
                    let q = kron(pauli_mat(qx1, qz1), pauli_mat(qx2, qz2));
                    let pq = mat_mul4(p, q);
                    let qp = mat_mul4(q, p);
                    let anti = symplectic_anticommute(
                        (x1 as u64) | ((x2 as u64) << 1),
                        (z1 as u64) | ((z2 as u64) << 1),
                        (qx1 as u64) | ((qx2 as u64) << 1),
                        (qz1 as u64) | ((qz2 as u64) << 1),
                    );
                    if anti {
                        assert_eq!(pq, scale4(qp, C { re: -1, im: 0 }));
                    } else {
                        assert_eq!(pq, qp);
                    }
                }
            }
        }
    }
}
