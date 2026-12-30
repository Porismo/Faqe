#![no_std]
#![forbid(unsafe_code)]

#[path = "../../src/faqe/native/kernels/hamiltonian.rs"]
mod kernel;
use kernel::{fwht_inplace, fwht_inplace_i64, pauli_action};

#[cfg(kani)]
#[kani::proof]
fn pauli_hermitian_and_involutive() {
    let ket: u64 = kani::any();
    let x_mask: u64 = kani::any();
    let z_mask: u64 = kani::any();

    let (bra, re1, im1) = pauli_action(ket, x_mask, z_mask);
    let (back, re2, im2) = pauli_action(bra, x_mask, z_mask);

    // P^2 |ket> = |ket>
    assert!(back == ket);
    assert!(re1 as i16 * re2 as i16 - im1 as i16 * im2 as i16 == 1);
    assert!(re1 as i16 * im2 as i16 + im1 as i16 * re2 as i16 == 0);

    // Hermiticity: <bra | P | ket> == conj(<ket | P | bra>)
    assert!(re2 == re1 && im2 == -im1);
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(10)]
fn fwht_matches_walsh_sum() {
    let small = || (kani::any::<u8>() & 15) as i64 - 8;
    let orig: [i64; 8] = [
        small(),
        small(),
        small(),
        small(),
        small(),
        small(),
        small(),
        small(),
    ];
    let mut got = orig;
    fwht_inplace_i64(&mut got);
    let x = (kani::any::<u8>() & 7) as usize;
    let mut expected = 0i64;
    let mut s = 0usize;
    while s < 8 {
        if ((s & x).count_ones() & 1) == 0 {
            expected += orig[s];
        } else {
            expected -= orig[s];
        }
        s += 1;
    }
    assert!(got[x] == expected);
}

#[test]
fn oracle() {
    // Verify FWHT against direct diagonal Pauli-Z evaluation on 6 qubits (64 states).
    let mut a = [0.0f64; 64];
    let mut orig = [0.0f64; 64];
    let mut state = 1234567u64;
    for s in 0..64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let v = ((state >> 40) as i64 % 21 - 10) as f64 * 0.25;
        a[s] = v;
        orig[s] = v;
    }
    fwht_inplace(&mut a);
    for x in 0..64usize {
        let mut expected = 0.0;
        for s in 0..64usize {
            let (_, re, im) = pauli_action(x as u64, 0, s as u64);
            assert_eq!(im, 0);
            expected += orig[s] * f64::from(re);
        }
        assert!((a[x] - expected).abs() < 1e-12);
    }

    // Compare all 64 3-qubit Pauli strings across all 8 basis states against explicit
    // Kronecker products of 2x2 Pauli matrices.
    let single = [
        ([(1i8, 0i8), (0, 0)], [(0, 0), (1, 0)]),   // I
        ([(0, 0), (1, 0)], [(1, 0), (0, 0)]),       // X
        ([(1, 0), (0, 0)], [(0, 0), (-1, 0)]),      // Z
        ([(0, 0), (0, -1)], [(0, 1), (0, 0)]),      // Y
    ];
    let cmul = |a: (i8, i8), b: (i8, i8)| -> (i8, i8) {
        (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
    };
    for p0 in 0..4usize {
        for p1 in 0..4usize {
            for p2 in 0..4usize {
                let xm = ((p0 & 1) as u64) | (((p1 & 1) as u64) << 1) | (((p2 & 1) as u64) << 2);
                let zm = (((p0 >> 1) & 1) as u64)
                    | ((((p1 >> 1) & 1) as u64) << 1)
                    | ((((p2 >> 1) & 1) as u64) << 2);
                for ket in 0..8u64 {
                    let (bra, re, im) = pauli_action(ket, xm, zm);
                    let (b0, b1, b2) = (
                        (ket & 1) as usize,
                        ((ket >> 1) & 1) as usize,
                        ((ket >> 2) & 1) as usize,
                    );
                    for row in 0..8u64 {
                        let (r0, r1, r2) = (
                            (row & 1) as usize,
                            ((row >> 1) & 1) as usize,
                            ((row >> 2) & 1) as usize,
                        );
                        let m0 = if r0 == 0 { single[p0].0[b0] } else { single[p0].1[b0] };
                        let m1 = if r1 == 0 { single[p1].0[b1] } else { single[p1].1[b1] };
                        let m2 = if r2 == 0 { single[p2].0[b2] } else { single[p2].1[b2] };
                        let prod = cmul(cmul(m0, m1), m2);
                        if row == bra {
                            assert_eq!(prod, (re, im));
                        } else {
                            assert_eq!(prod, (0, 0));
                        }
                    }
                }
            }
        }
    }
}
