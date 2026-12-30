#![no_std]
#![forbid(unsafe_code)]

#[path = "../../src/faqe/native/kernels/qubo.rs"]
mod kernel;
#[cfg(kani)]
use kernel::flip;
use kernel::{hyperedge_ceiling, linear_persist, merge, retreat, Link};

fn direct_ceiling<const K: usize>(weight: i128, duals: [i128; K]) -> i128 {
    let mut best = i128::MIN;
    let total = 1usize << K;
    let mut mask = 0usize;
    while mask < total {
        let mut val = if mask == total - 1 { weight } else { 0 };
        let mut i = 0;
        while i < K {
            if (mask >> i) & 1 == 1 {
                val -= duals[i];
            }
            i += 1;
        }
        if val > best {
            best = val;
        }
        mask += 1;
    }
    best
}

fn value<'a, const N: usize>(
    linear: [i64; N],
    near: impl Fn(usize) -> &'a [Link],
    x: [u8; N],
) -> i64 {
    let mut sum = 0i64;
    let mut q_doubled = 0i64;
    for v in 0..N {
        if x[v] == 1 {
            sum += linear[v];
            for &(u, q) in near(v) {
                if x[u as usize] == 1 {
                    q_doubled += q;
                }
            }
        }
    }
    sum + q_doubled / 2
}

fn gain_at(linear: i64, near: &[Link], x: &[u8], v: usize) -> i64 {
    let mut active = linear;
    for &(u, q) in near {
        if x[u as usize] == 1 {
            active += q;
        }
    }
    if x[v] == 0 {
        active
    } else {
        -active
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(18)]
fn ceiling_exact_up_to_four() {
    let small = || (kani::any::<u8>() & 7) as i128 - 4;
    let w = small();
    let a = [small(), small(), small(), small()];
    assert!(hyperedge_ceiling(w, &a[..1]) == direct_ceiling(w, [a[0]]));
    assert!(hyperedge_ceiling(w, &a[..2]) == direct_ceiling(w, [a[0], a[1]]));
    assert!(hyperedge_ceiling(w, &a[..3]) == direct_ceiling(w, [a[0], a[1], a[2]]));
    assert!(hyperedge_ceiling(w, &a) == direct_ceiling(w, a));
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(6)]
fn linear_persist_sound() {
    let small = || (kani::any::<u8>() & 7) as i128 - 4;
    let lin = small();
    let w = [small(), small(), small()];
    let mut pos = 0i128;
    let mut neg = 0i128;
    for &wi in &w {
        if wi > 0 {
            pos += wi;
        } else {
            neg += wi;
        }
    }
    let fix = linear_persist(lin, pos, neg);
    assert!(fix <= 2);
    // Check dominance over arbitrary binary neighbors (y0, y1, y2).
    let y0 = kani::any::<bool>();
    let y1 = kani::any::<bool>();
    let y2 = kani::any::<bool>();
    let gain_1 = lin
        + if y0 { w[0] } else { 0 }
        + if y1 { w[1] } else { 0 }
        + if y2 { w[2] } else { 0 };
    if fix == 1 {
        assert!(gain_1 >= 0);
    } else if fix == 0 {
        assert!(gain_1 <= 0);
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(6)]
fn qubo_flip_exact() {
    let small = || (kani::any::<u8>() & 15) as i64 - 8;
    let linear: [i64; 4] = [small(), small(), small(), small()];
    let w: [i64; 4] = [small(), small(), small(), small()];
    let near: [[Link; 2]; 4] = [
        [(1, w[0]), (3, w[3])],
        [(2, w[1]), (0, w[0])],
        [(3, w[2]), (1, w[1])],
        [(0, w[3]), (2, w[2])],
    ];
    let ring_value = |x: [u8; 4]| -> i64 {
        let mut s = 0i64;
        for i in 0..4 {
            if x[i] == 1 {
                s += linear[i];
                if x[(i + 1) & 3] == 1 {
                    s += w[i];
                }
            }
        }
        s
    };
    let before: [u8; 4] = [
        kani::any::<bool>() as u8,
        kani::any::<bool>() as u8,
        kani::any::<bool>() as u8,
        kani::any::<bool>() as u8,
    ];
    let mut x = before;
    let mut gains: [i64; 4] = core::array::from_fn(|u| gain_at(linear[u], &near[u], &x, u));
    // By rotational symmetry of the 4-ring, vertex 0 represents any vertex.
    let won = gains[0];
    flip(0, &near[0], &mut x, &mut gains);
    assert!(ring_value(x) == ring_value(before) + won);
    for u in 0..4 {
        assert!((x[u] != before[u]) == (u == 0));
        assert!(gains[u] == gain_at(linear[u], &near[u], &x, u));
    }
}

#[test]
fn oracle() {
    let mut state = 8227u64;
    let mut draw = |k: usize| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 33) as usize % k
    };
    for _ in 0..5000 {
        let w = (draw(41) as i128) - 20;
        let a: [i128; 5] = core::array::from_fn(|_| (draw(41) as i128) - 20);
        assert_eq!(hyperedge_ceiling(w, &[]), w);
        assert_eq!(hyperedge_ceiling(w, &a[..1]), direct_ceiling(w, [a[0]]));
        assert_eq!(
            hyperedge_ceiling(w, &a[..2]),
            direct_ceiling(w, [a[0], a[1]])
        );
        assert_eq!(
            hyperedge_ceiling(w, &a[..3]),
            direct_ceiling(w, [a[0], a[1], a[2]])
        );
        assert_eq!(
            hyperedge_ceiling(w, &a[..4]),
            direct_ceiling(w, [a[0], a[1], a[2], a[3]])
        );
        assert_eq!(hyperedge_ceiling(w, &a), direct_ceiling(w, a));
    }
    for _ in 0..2000 {
        let lin = (draw(21) as i128) - 10;
        let ws: [i128; 4] = core::array::from_fn(|_| (draw(13) as i128) - 6);
        let pos: i128 = ws.iter().copied().filter(|&x| x > 0).sum();
        let neg: i128 = ws.iter().copied().filter(|&x| x < 0).sum();
        let fix = linear_persist(lin, pos, neg);
        for mask in 0usize..16 {
            let mut gain = lin;
            for (i, &w) in ws.iter().enumerate() {
                if (mask >> i) & 1 == 1 {
                    gain += w;
                }
            }
            if fix == 1 {
                assert!(gain >= 0);
            } else if fix == 0 {
                assert!(gain <= 0);
            }
        }
    }
    const N: usize = 8;
    for case in 0..500 {
        let linear: [i64; N] = core::array::from_fn(|_| draw(19) as i64 - 9);
        let mut list = [[(0, 0); 24]; N];
        let mut len = [0; N];
        for _ in 0..case % 13 {
            let u = draw(N);
            let v = (u + 1 + draw(N - 1)) % N;
            let q = draw(19) as i64 - 9;
            list[u][len[u]] = (v as u32, q);
            len[u] += 1;
            list[v][len[v]] = (u as u32, q);
            len[v] += 1;
        }
        let near = |u: usize| &list[u][..len[u]];
        let first: [u8; N] = core::array::from_fn(|_| draw(2) as u8);
        let second: [u8; N] = core::array::from_fn(|_| draw(2) as u8);
        let (old, mut new) = (first, second);
        let mut gains: [i64; N] = core::array::from_fn(|u| gain_at(linear[u], near(u), &new, u));
        if let Some(v) = (0..N).find(|&u| old[u] != new[u]) {
            let before = value(linear, near, new);
            let mut buf = [0; N];
            let (sz, won) = retreat(v, near, &old, &mut new, &mut gains, &mut buf);
            assert!(sz >= 1);
            assert_eq!(value(linear, near, new), before + won);
            for u in 0..N {
                assert_eq!(gains[u], gain_at(linear[u], near(u), &new, u));
            }
        }
        let (mut old, mut new) = (first, second);
        let mut gains: [i64; N] = core::array::from_fn(|u| gain_at(linear[u], near(u), &new, u));
        merge(near, &mut old, &mut new, &mut gains, &mut [0; N]);
        assert_eq!(old, new);
        let v_out = value(linear, near, new);
        assert!(v_out >= value(linear, near, first) && v_out >= value(linear, near, second));
        for u in 0..N {
            assert_eq!(gains[u], gain_at(linear[u], near(u), &new, u));
        }
    }
}
