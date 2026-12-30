#![forbid(unsafe_code)]

//! Allocation-free SAT literal packing, branchless evaluation, and unit-propagation
//! classification. See docs/algorithms/sat.md.

/// Outcome of evaluating a clause under a partial assignment (`0` = unassigned,
/// `1` = false, `2` = true).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ClauseStatus {
    /// At least one literal in the clause is true.
    Satisfied,
    /// Every literal in the clause is false.
    Conflict,
    /// Exactly one distinct literal is unassigned and all others are false.
    Unit(i32),
    /// At least two distinct literals are unassigned and none is true.
    Unresolved,
}

/// Encode a 1-indexed DIMACS signed literal (`+v` or `-v`, `v >= 1`) into a compact
/// `u32` literal `2*(v-1) + sign` (`0` = positive, `1` = negative). Negation is `lit ^ 1`.
#[inline]
pub fn pack_lit(dimacs: i32) -> u32 {
    let var = dimacs.unsigned_abs() - 1;
    (var << 1) | u32::from(dimacs < 0)
}

/// Decode a compact `u32` literal back to a 1-indexed DIMACS signed literal.
#[inline]
pub fn unpack_lit(packed: u32) -> i32 {
    let var = ((packed >> 1) + 1) as i32;
    if (packed & 1) == 0 {
        var
    } else {
        -var
    }
}

/// Branchless truth value of a compact `u32` literal under `assign`
/// (`0` = unassigned, `1` = false, `2` = true).
#[inline]
pub fn packed_lit_value(packed: u32, assign: &[u8]) -> u8 {
    let a = assign[(packed >> 1) as usize];
    if a == 0 {
        0
    } else {
        a ^ (((packed & 1) as u8) * 3)
    }
}

/// Truth value of a DIMACS signed literal (`+v` or `-v`, `1 <= v <= assign.len()`)
/// under `assign` (`0` = unassigned, `1` = false, `2` = true).
pub fn lit_value(lit: i32, assign: &[u8]) -> u8 {
    packed_lit_value(pack_lit(lit), assign)
}

/// Classify a clause under a partial assignment.
///
/// The caller guarantees every literal `l` in `lits` satisfies `l != 0` and
/// `l.unsigned_abs() as usize <= assign.len()`, every `assign[v] <= 2`, and the
/// clause is not a tautology containing both `l` and `-l`.
pub fn inspect_clause(lits: &[i32], assign: &[u8]) -> ClauseStatus {
    let mut unit = 0i32;
    let mut open = 0usize;
    let mut i = 0;
    while i < lits.len() {
        let lit = lits[i];
        let v = lit_value(lit, assign);
        if v == 2 {
            return ClauseStatus::Satisfied;
        }
        if v == 0 {
            if open == 0 {
                unit = lit;
                open = 1;
            } else if lit != unit {
                open = 2;
            }
        }
        i += 1;
    }
    if open == 0 {
        ClauseStatus::Conflict
    } else if open == 1 {
        ClauseStatus::Unit(unit)
    } else {
        ClauseStatus::Unresolved
    }
}
