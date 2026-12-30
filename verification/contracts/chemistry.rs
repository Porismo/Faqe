#![no_std]
#![forbid(unsafe_code)]

#[path = "../../src/faqe/native/kernels/chemistry.rs"]
mod kernel;
use kernel::{double_phase, excitation_degree, next_combination, single_phase};

#[cfg(kani)]
#[kani::proof]
fn single_phase_symmetric_and_unit() {
    let det = kani::any::<u16>() as u64;
    let from = (kani::any::<u8>() & 15) as u32;
    let to = (kani::any::<u8>() & 15) as u32;
    kani::assume(from != to);
    kani::assume((det >> from) & 1 == 1);
    kani::assume((det >> to) & 1 == 0);
    let ket = (det ^ (1u64 << from)) | (1u64 << to);
    assert!(excitation_degree(det, ket) == 1);
    let p = single_phase(det, from, to);
    assert!(p == 1 || p == -1);
    assert!(p == single_phase(ket, to, from));
}

#[cfg(kani)]
#[kani::proof]
fn single_phase_high_orbital_boundary() {
    let det = (kani::any::<u8>() as u64) << 56;
    let from = 56 + (kani::any::<u8>() & 7) as u32;
    let to = 56 + (kani::any::<u8>() & 7) as u32;
    kani::assume(from != to);
    kani::assume((det >> from) & 1 == 1);
    kani::assume((det >> to) & 1 == 0);
    let ket = (det ^ (1u64 << from)) | (1u64 << to);
    assert!(excitation_degree(det, ket) == 1);
    let p = single_phase(det, from, to);
    assert!(p == 1 || p == -1);
    assert!(p == single_phase(ket, to, from));
}

#[cfg(kani)]
#[kani::proof]
fn double_phase_symmetric_and_antisymmetric() {
    let det = kani::any::<u8>() as u64;
    let from1 = (kani::any::<u8>() & 7) as u32;
    let from2 = (kani::any::<u8>() & 7) as u32;
    let to1 = (kani::any::<u8>() & 7) as u32;
    let to2 = (kani::any::<u8>() & 7) as u32;
    kani::assume(from1 < from2 && to1 < to2);
    kani::assume((det >> from1) & 1 == 1 && (det >> from2) & 1 == 1);
    kani::assume((det >> to1) & 1 == 0 && (det >> to2) & 1 == 0);
    let ket = (det ^ (1u64 << from1) ^ (1u64 << from2)) | (1u64 << to1) | (1u64 << to2);
    assert!(excitation_degree(det, ket) == 2);
    let p = double_phase(det, from1, from2, to1, to2);
    assert!(p == 1 || p == -1);
    assert!(p == double_phase(ket, to1, to2, from1, from2));
    assert!(double_phase(det, from1, from2, to2, to1) == -p);
    assert!(double_phase(det, from2, from1, to1, to2) == -p);
}

#[cfg(kani)]
#[kani::proof]
fn next_combination_exact_popcount_and_order() {
    let mask = kani::any::<u8>() as u64;
    let limit = 0xFFu64;
    let next = next_combination(mask, limit);
    if mask == 0 {
        assert!(next == 0);
    } else if next != 0 {
        assert!(next > mask && next <= limit);
        assert!(next.count_ones() == mask.count_ones());
        // No integer strictly between mask and next has the same popcount.
        let mid = kani::any::<u8>() as u64;
        if mid > mask && mid < next {
            assert!(mid.count_ones() != mask.count_ones());
        }
    } else {
        // Every strictly larger value <= limit has a different popcount.
        let higher = kani::any::<u8>() as u64;
        if higher > mask && higher <= limit {
            assert!(higher.count_ones() != mask.count_ones());
        }
    }
}

#[cfg(test)]
fn jw_annihilate(det: u64, orb: u32) -> (u64, i8) {
    assert!((det >> orb) & 1 == 1);
    let below = if orb == 0 {
        0
    } else {
        (det & ((1u64 << orb) - 1)).count_ones()
    };
    let sign = if below & 1 == 0 { 1 } else { -1 };
    (det ^ (1u64 << orb), sign)
}

#[cfg(test)]
fn jw_create(det: u64, orb: u32) -> (u64, i8) {
    assert!((det >> orb) & 1 == 0);
    let below = if orb == 0 {
        0
    } else {
        (det & ((1u64 << orb) - 1)).count_ones()
    };
    let sign = if below & 1 == 0 { 1 } else { -1 };
    (det | (1u64 << orb), sign)
}

#[test]
fn oracle() {
    assert_eq!(excitation_degree(0b11, 0b111), u32::MAX);
    assert_eq!(excitation_degree(0b1101, 0b1101), 0);
    assert_eq!(single_phase(0b101, 2, 2), 1);

    // Exhaustive check of Gosper next_combination across all 10-bit subsets of size 4 (C(10,4)=210).
    let limit = (1u64 << 10) - 1;
    let mut cur = (1u64 << 4) - 1;
    let mut cnt = 0usize;
    while cur != 0 {
        assert_eq!(cur.count_ones(), 4);
        cnt += 1;
        let nxt = next_combination(cur, limit);
        if nxt != 0 {
            assert!(nxt > cur);
            for mid in (cur + 1)..nxt {
                assert_ne!(mid.count_ones(), 4);
            }
        }
        cur = nxt;
    }
    assert_eq!(cnt, 210);

    let mut state = 1337u64;
    let mut next_u64 = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state
    };
    for _ in 0..5000 {
        let det = next_u64();
        let occ = det.count_ones();
        if occ < 2 || occ > 62 {
            continue;
        }
        let mut from1 = (next_u64() % 64) as u32;
        while (det >> from1) & 1 == 0 {
            from1 = (from1 + 1) % 64;
        }
        let mut from2 = (next_u64() % 64) as u32;
        while from2 == from1 || (det >> from2) & 1 == 0 {
            from2 = (from2 + 1) % 64;
        }
        let mut to1 = (next_u64() % 64) as u32;
        while (det >> to1) & 1 == 1 {
            to1 = (to1 + 1) % 64;
        }
        let mut to2 = (next_u64() % 64) as u32;
        while to2 == to1 || (det >> to2) & 1 == 1 {
            to2 = (to2 + 1) % 64;
        }
        let (d1, s1) = jw_annihilate(det, from1);
        let (d2, s2) = jw_create(d1, to1);
        assert_eq!(single_phase(det, from1, to1), s1 * s2);
        assert_eq!(single_phase(d2, to1, from1), s1 * s2);
        assert_eq!(excitation_degree(det, d2), 1);

        let (e1, p1) = jw_annihilate(det, from1);
        let (e2, p2) = jw_annihilate(e1, from2);
        let (e3, p3) = jw_create(e2, to2);
        let (e4, p4) = jw_create(e3, to1);
        let jw = p1 * p2 * p3 * p4;
        assert_eq!(double_phase(det, from1, from2, to1, to2), jw);
        assert_eq!(double_phase(e4, to1, to2, from1, from2), jw);
        assert_eq!(excitation_degree(det, e4), 2);
    }
}
