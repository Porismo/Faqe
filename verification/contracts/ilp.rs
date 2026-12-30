#![no_std]
#![forbid(unsafe_code)]

#[path = "../../src/faqe/native/kernels/ilp.rs"]
mod kernel;
use kernel::{branch_bound, dual_gain, reduced_cost_fix, row_limits, tighten_coeff};

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(5)]
fn row_limits_exact() {
    let small = || (kani::any::<u8>() & 15) as i64 - 8;
    let coeffs: [i64; 3] = [small(), small(), small()];
    let fixed: [u8; 3] = core::array::from_fn(|_| {
        let f: u8 = kani::any();
        kani::assume(f <= 2);
        f
    });
    let x: [u8; 3] = core::array::from_fn(|j| {
        let bit: u8 = kani::any::<bool>() as u8;
        if fixed[j] < 2 {
            kani::assume(bit == fixed[j]);
        }
        bit
    });
    let (lo, hi) = row_limits(&coeffs, &fixed);
    let mut lhs = 0i128;
    let mut lo_attained = 0i128;
    let mut hi_attained = 0i128;
    for j in 0..3 {
        let a = coeffs[j] as i128;
        if x[j] == 1 {
            lhs += a;
        }
        let lo_bit = if fixed[j] < 2 {
            fixed[j]
        } else {
            (a < 0) as u8
        };
        let hi_bit = if fixed[j] < 2 {
            fixed[j]
        } else {
            (a > 0) as u8
        };
        if lo_bit == 1 {
            lo_attained += a;
        }
        if hi_bit == 1 {
            hi_attained += a;
        }
    }
    assert!(lo <= lhs && lhs <= hi);
    assert!(lo == lo_attained && hi == hi_attained);
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(5)]
fn bhw_tighten_preserves_binary_feasible_set() {
    let small = || (kani::any::<u8>() & 15) as i128 - 8;
    let a = [small(), small(), small()];
    let rhs = small();
    let max_lhs = (if a[0] > 0 { a[0] } else { 0 })
        + (if a[1] > 0 { a[1] } else { 0 })
        + (if a[2] > 0 { a[2] } else { 0 });
    let (new_a0, new_rhs) = tighten_coeff(a[0], max_lhs, rhs);
    let x0 = kani::any::<bool>();
    let x1 = kani::any::<bool>();
    let x2 = kani::any::<bool>();
    let rest = (if x1 { a[1] } else { 0 }) + (if x2 { a[2] } else { 0 });
    let old_ok = rest + (if x0 { a[0] } else { 0 }) <= rhs;
    let new_ok = rest + (if x0 { new_a0 } else { 0 }) <= new_rhs;
    assert!(old_ok == new_ok);
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(4)]
fn reduced_cost_fix_sound() {
    let small = || (kani::any::<u8>() & 15) as i128 - 8;
    let p_dot_b = small();
    let g0 = small();
    let g1 = small();
    let target = small();
    let bnd = branch_bound(p_dot_b, &[g0, g1], &[2, 2]);
    let fix = reduced_cost_fix(bnd, g0, target);
    let x0 = kani::any::<bool>() as u8;
    let x1 = kani::any::<bool>() as u8;
    let leaf = branch_bound(p_dot_b, &[g0, g1], &[x0, x1]);
    if fix < 2 && x0 != fix {
        assert!(leaf < target);
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(4)]
fn dual_bound_sound() {
    let signed = || (kani::any::<u8>() & 7) as i8 - 4;
    let obj: [i128; 2] = [signed() as i128, signed() as i128];
    let a: [[i64; 2]; 2] = [
        [signed() as i64, signed() as i64],
        [signed() as i64, signed() as i64],
    ];
    let rhs: [i128; 2] = [signed() as i128, signed() as i128];
    let prices: [i128; 2] = [
        (kani::any::<u8>() & 3) as i128,
        (kani::any::<u8>() & 3) as i128,
    ];
    let fixed: [u8; 2] = [kani::any::<u8>(), kani::any::<u8>()];
    kani::assume(fixed[0] <= 2 && fixed[1] <= 2);
    let x: [u8; 2] = [kani::any::<bool>() as u8, kani::any::<bool>() as u8];
    if fixed[0] < 2 {
        kani::assume(x[0] == fixed[0]);
    }
    if fixed[1] < 2 {
        kani::assume(x[1] == fixed[1]);
    }

    for i in 0..2 {
        let lhs = (if x[0] == 1 { a[i][0] as i128 } else { 0 })
            + (if x[1] == 1 { a[i][1] as i128 } else { 0 });
        kani::assume(lhs <= rhs[i]);
    }

    let rows = [0u32, 1u32];
    let gains = [
        dual_gain(obj[0], &prices, &rows, &[a[0][0], a[1][0]]),
        dual_gain(obj[1], &prices, &rows, &[a[0][1], a[1][1]]),
    ];
    let p_dot_b = prices[0] * rhs[0] + prices[1] * rhs[1];
    let val = (if x[0] == 1 { obj[0] } else { 0 }) + (if x[1] == 1 { obj[1] } else { 0 });
    assert!(val <= branch_bound(p_dot_b, &gains, &fixed));
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(4)]
fn farkas_sound() {
    let signed = || (kani::any::<u8>() & 7) as i8 - 4;
    let a: [[i64; 2]; 2] = [
        [signed() as i64, signed() as i64],
        [signed() as i64, signed() as i64],
    ];
    let rhs: [i128; 2] = [signed() as i128, signed() as i128];
    let prices: [i128; 2] = [
        (kani::any::<u8>() & 3) as i128,
        (kani::any::<u8>() & 3) as i128,
    ];
    let x: [u8; 2] = [kani::any::<bool>() as u8, kani::any::<bool>() as u8];
    for i in 0..2 {
        let lhs = (if x[0] == 1 { a[i][0] as i128 } else { 0 })
            + (if x[1] == 1 { a[i][1] as i128 } else { 0 });
        kani::assume(lhs <= rhs[i]);
    }
    let rows = [0u32, 1u32];
    let zero_gains = [
        dual_gain(0, &prices, &rows, &[a[0][0], a[1][0]]),
        dual_gain(0, &prices, &rows, &[a[0][1], a[1][1]]),
    ];
    let p_dot_b = prices[0] * rhs[0] + prices[1] * rhs[1];
    assert!(0 <= branch_bound(p_dot_b, &zero_gains, &[2, 2]));
}

#[test]
fn oracle() {
    let mut state = 314159u64;
    let mut draw = |k: usize| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 33) as usize % k
    };
    for _ in 0..1000 {
        let coeffs: [i64; 6] = core::array::from_fn(|_| draw(31) as i64 - 15);
        let fixed: [u8; 6] = core::array::from_fn(|_| draw(3) as u8);
        let (lo, hi) = row_limits(&coeffs, &fixed);
        let mut best_lo = i128::MAX;
        let mut best_hi = i128::MIN;
        for mask in 0..(1usize << 6) {
            let mut ok = true;
            let mut lhs = 0i128;
            for j in 0..6 {
                let bit = ((mask >> j) & 1) as u8;
                if fixed[j] < 2 && fixed[j] != bit {
                    ok = false;
                    break;
                }
                if bit == 1 {
                    lhs += coeffs[j] as i128;
                }
            }
            if ok {
                if lhs < best_lo {
                    best_lo = lhs;
                }
                if lhs > best_hi {
                    best_hi = lhs;
                }
            }
        }
        assert_eq!((lo, hi), (best_lo, best_hi));

        // Verify Bradley-Hammer-Wolsey tightening preserves exact binary feasible set.
        let rhs = draw(35) as i128 - 10;
        let mut a128: [i128; 6] = core::array::from_fn(|j| coeffs[j] as i128);
        let mut r128 = rhs;
        let mut max_lhs: i128 = a128.iter().copied().filter(|&v| v > 0).sum();
        for j in 0..6 {
            let old_a = a128[j];
            let (na, nr) = tighten_coeff(old_a, max_lhs, r128);
            if old_a > 0 {
                max_lhs -= old_a - na;
            }
            a128[j] = na;
            r128 = nr;
        }
        for mask in 0..(1usize << 6) {
            let old_lhs: i128 = (0..6)
                .filter(|&j| (mask >> j) & 1 == 1)
                .map(|j| coeffs[j] as i128)
                .sum();
            let new_lhs: i128 = (0..6)
                .filter(|&j| (mask >> j) & 1 == 1)
                .map(|j| a128[j])
                .sum();
            assert_eq!(old_lhs <= rhs, new_lhs <= r128);
        }
    }

    for _ in 0..500 {
        let obj: [i128; 5] = core::array::from_fn(|_| draw(21) as i128 - 10);
        let a: [[i64; 5]; 3] =
            core::array::from_fn(|_| core::array::from_fn(|_| draw(15) as i64 - 7));
        let rhs: [i128; 3] = core::array::from_fn(|_| draw(25) as i128 - 10);
        let prices: [i128; 3] = core::array::from_fn(|_| draw(20) as i128);
        let fixed: [u8; 5] = core::array::from_fn(|_| draw(3) as u8);
        let rows = [0u32, 1, 2];
        let gains: [i128; 5] =
            core::array::from_fn(|j| dual_gain(obj[j], &prices, &rows, &[a[0][j], a[1][j], a[2][j]]));
        let z_gains: [i128; 5] =
            core::array::from_fn(|j| dual_gain(0, &prices, &rows, &[a[0][j], a[1][j], a[2][j]]));
        let p_dot_b = prices[0] * rhs[0] + prices[1] * rhs[1] + prices[2] * rhs[2];
        let bnd = branch_bound(p_dot_b, &gains, &fixed);
        let f_bnd = branch_bound(p_dot_b, &z_gains, &fixed);
        let target = bnd - (draw(15) as i128);
        let fixes: [u8; 5] = core::array::from_fn(|j| {
            if fixed[j] == 2 {
                reduced_cost_fix(bnd, gains[j], target)
            } else {
                fixed[j]
            }
        });
        for mask in 0..(1usize << 5) {
            let x: [u8; 5] = core::array::from_fn(|j| ((mask >> j) & 1) as u8);
            if (0..5).any(|j| fixed[j] < 2 && fixed[j] != x[j]) {
                continue;
            }
            let feasible = (0..3).all(|i| {
                let lhs: i128 = (0..5).map(|j| a[i][j] as i128 * x[j] as i128).sum();
                lhs <= rhs[i]
            });
            if feasible {
                let val: i128 = (0..5).map(|j| obj[j] * x[j] as i128).sum();
                assert!(val <= bnd);
                assert!(0 <= f_bnd);
                if val >= target {
                    for j in 0..5 {
                        if fixes[j] < 2 {
                            assert_eq!(x[j], fixes[j]);
                        }
                    }
                }
            }
        }
    }
}
