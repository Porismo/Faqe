"""Check a FAQE answer or verdict. Needs only Python and runs no FAQE code.

python verification/proof.py request.json answer.json
python verification/proof.py claim.json verdict.json
"""

import json
import math
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

PI = Decimal("3.14159265358979323846264338327950288419716939937510582097494")


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def is_num(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def hint(answer):
    """The proof only makes a check quick. A wrong one cannot make it pass."""
    if answer.get("proof") is None:
        raise ValueError("this answer carries no proof")
    return answer["proof"]


def places(order, n):
    if not all(is_int(v) for v in order) or sorted(order) != list(range(n)):
        raise ValueError("the order must name every vertex once")
    return {v: i for i, v in enumerate(order)}


def distinct(values, size):
    if (
        not all(is_int(v) for v in values)
        or len({*values}) != len(values)
        or not {*values} <= {*range(size)}
    ):
        raise ValueError(f"the answer must list different numbers below {size}")
    return values


def binary_vector(x, n, message):
    if len(x) != n or not all(is_int(v) and v in (0, 1) for v in x):
        raise ValueError(message)
    return x


def largest(n, edges, order, gain=0):
    """The largest total of any choice of vertices, eliminating them in this order.

    A chosen vertex adds gain (or gain[v] if a sequence). An edge (u, v, one, both) adds
    one if exactly one of its ends is chosen and both if both are. Before a vertex goes,
    take every choice for the vertices it still touches and keep the better of choosing it
    or not. Each edge counts once, when its first end goes. Any order gives the same
    result, but a poor one takes far longer.
    """
    turn = places(order, n)
    near = [{} for _ in range(n)]
    for u, v, one, both in edges:
        u, v = sorted((u, v), key=turn.get)
        a, b = near[u].get(v, (0, 0))
        near[u][v] = a + one, b + both
    tables = [[] for _ in range(n)]
    total = 0
    for v in order:
        # In every list, bit j of an index says whether stay[j] is chosen.
        touched = {u for scope, _ in tables[v] for u in scope} | {*near[v]}
        stay = sorted(touched - {v}, key=turn.get)
        own = gain[v] if isinstance(gain, (list, tuple)) else gain
        without, chosen = [0], [own + sum(one for one, _ in near[v].values())]
        for u in stay:
            one, both = near[v].get(u, (0, 0))
            without += [t + one for t in without]
            chosen += [t + both - one for t in chosen]
        for scope, best in tables[v]:
            # The first vertex of a table's scope is v, so v has the lowest index bit.
            at = [0]
            for u in stay:
                bit = 1 << scope.index(u) if u in scope else 0
                at += [i + bit for i in at]
            without = [t + best[i] for t, i in zip(without, at)]
            chosen = [t + best[i + 1] for t, i in zip(chosen, at)]
        tables[v] = None
        best = list(map(max, without, chosen))
        if stay:
            tables[stay[0]].append(([*stay], best))
        else:
            total += best[0]
    return total


def larger(n, edges, order, size):
    """Whether some independent set has more than size vertices.

    An independent set has at most one vertex in each clique. So take size cliques out of
    the vertices. A larger set needs one of those left over. Try each of them in turn, which
    rules out its neighbors and leaves one vertex less to find. Any order gives the same
    result, but a poor one takes far longer.
    """
    turn = places(order, n)
    # Bit j of near[i] says whether an edge joins the vertices in places i and j.
    near = [0] * n
    for u, v in edges:
        near[turn[u]] |= 1 << turn[v]
        near[turn[v]] |= 1 << turn[u]
    stack = [((1 << n) - 1, size)]
    while stack:
        free, size = stack.pop()
        rest = free
        for _ in range(size):
            clique = rest
            while clique:
                first = clique & -clique
                rest ^= first
                clique = (clique ^ first) & near[first.bit_length() - 1]
        if rest and size == 0:
            return True
        while rest:
            i = rest.bit_length() - 1
            rest ^= 1 << i
            free ^= 1 << i
            stack.append((free & ~near[i], size - 1))
    return False


def exact_weights(request):
    # FAQE reads every weight as a binary64 number.
    return [Fraction(float(w)) for _, _, w in request["edges"]]


def rounding(request):
    """The most that a rounded sum of weights may be off. Everything else here is exact."""
    task = request["task"]
    if task == "maxcut":
        return sum(map(abs, exact_weights(request))) / 10**9
    if task == "qubo":
        total = abs(Fraction(float(request.get("constant", 0.0))))
        total += sum(abs(Fraction(float(w))) for _, w in request.get("linear", []))
        total += sum(
            abs(Fraction(float(w))) for _, _, w in request.get("quadratic", [])
        )
        total += sum(abs(Fraction(float(w))) for _, w in request.get("terms", []))
        return total / 10**9
    return Fraction(0)


def cut_value(request, x):
    binary_vector(x, request["n"], "the answer must give every vertex side 0 or 1")
    edges = zip(request["edges"], exact_weights(request))
    return sum((w for (u, v, _), w in edges if x[u] != x[v]), Fraction(0))


def maxcut(request, answer):
    order = hint(answer)["elimination_order"]
    if not is_num(answer["best"]):
        raise ValueError("best must be a finite number")
    cut = cut_value(request, answer["answer"])
    if not abs(Fraction(answer["best"]) - cut) <= rounding(request):
        raise ValueError(f"the answer weighs {float(cut)}, not {answer['best']}")
    # A binary64 number is an integer over a power of two, so all weights share the largest
    # of those powers. In that unit every weight is an integer.
    weights = exact_weights(request)
    unit = max((w.denominator for w in weights), default=1)
    edges = [
        (u, v, int(w * unit), 0) for (u, v, _), w in zip(request["edges"], weights)
    ]
    if cut * unit != largest(request["n"], edges, order):
        raise ValueError("a larger cut exists")
    return f"No cut weighs more than {float(cut)}."


def set_value(request, vertices):
    chosen = {*distinct(vertices, request["n"])}
    if any(u in chosen and v in chosen for u, v in request["edges"]):
        raise ValueError("an edge joins two vertices of the answer")
    return len(chosen)


def independent_set(request, answer):
    n, proof = request["n"], hint(answer)
    if not is_int(answer["best"]):
        raise ValueError("best must be an integer")
    size = set_value(request, answer["answer"])
    if answer["best"] != size:
        raise ValueError(f"the answer has {size} vertices, not {answer['best']}")
    if "search_order" in proof:
        more = larger(n, request["edges"], proof["search_order"], size)
    else:
        # Take one off for every edge inside a choice. Dropping an end of each such edge then
        # costs nothing, so the largest total is the size of the largest independent set.
        edges = [(u, v, 0, -1) for u, v in request["edges"]]
        more = size != largest(n, edges, proof["elimination_order"], gain=1)
    if more:
        raise ValueError("a larger independent set exists")
    return f"No independent set has more than {size} vertices."


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def pack_value(request, x):
    binary_vector(
        x, len(request["values"]), "the answer must take every item 0 or 1 times"
    )
    if any(dot(x, w) > c for w, c in zip(request["weights"], request["capacity"])):
        raise ValueError("the items do not fit")
    return dot(x, request["values"])


def knapsack(request, answer):
    prices = hint(answer)["prices"]
    if not is_int(answer["best"]):
        raise ValueError("best must be an integer")
    values, weights, capacity = (request[k] for k in ("values", "weights", "capacity"))
    best = pack_value(request, answer["answer"])
    if best != answer["best"]:
        raise ValueError(f"the items are worth {best}, not {answer['best']}")
    if len(prices) != len(capacity) or not all(is_num(p) and p >= 0 for p in prices):
        raise ValueError("every resource needs a price of zero or more")
    # Sell every resource at its price. An item then gains its value minus the price of what
    # it uses, and no packing is worth more than the price of all capacity plus the positive
    # gains. Try every packing, but give up on a choice once this bound rules out a better
    # one. Any prices give the same result, but poor ones take far longer.
    unit = 2**60
    prices = [int(Fraction(p) * unit) for p in prices]
    items = []
    for value, cost in zip(values, zip(*weights)):
        if all(a <= b for a, b in zip(cost, capacity)):
            items.append((value * unit - dot(prices, cost), cost))
    items.sort(key=lambda item: -abs(item[0]))
    better = (best + 1) * unit
    bound = dot(prices, capacity) + sum(max(gain, 0) for gain, _ in items)
    stack = [(0, bound, capacity)]
    while stack:
        k, bound, left = stack.pop()
        if bound < better:
            continue
        if k == len(items):
            # The bound still counts the price of what is left over.
            if bound - dot(prices, left) >= better:
                raise ValueError("a better packing exists")
            continue
        gain, cost = items[k]
        stack.append((k + 1, bound - max(gain, 0), left))
        left = [a - b for a, b in zip(left, cost)]
        if min(left) >= 0:
            stack.append((k + 1, bound + min(gain, 0), left))
    return f"No packing is worth more than {best}."


def qubo_canonical(request):
    """Canonicalize a QUBO/PUBO request into exact Fraction maximization form."""
    n = request["n"]
    sense = request.get("sense", "max")
    if sense not in ("max", "min"):
        raise ValueError("sense must be max or min")
    sign = Fraction(-1 if sense == "min" else 1)
    c0 = sign * Fraction(float(request.get("constant", 0.0)))
    lin = [Fraction(0)] * n
    quad = {}
    higher = {}
    for i, w in request.get("linear", []):
        lin[i] += sign * Fraction(float(w))
    for u, v, w in request.get("quadratic", []):
        fw = sign * Fraction(float(w))
        if u == v:
            lin[u] += fw
        else:
            key = (min(u, v), max(u, v))
            quad[key] = quad.get(key, Fraction(0)) + fw
    for vs, w in request.get("terms", []):
        fw = sign * Fraction(float(w))
        uniq = tuple(sorted({*vs}))
        if len(uniq) == 0:
            c0 += fw
        elif len(uniq) == 1:
            lin[uniq[0]] += fw
        elif len(uniq) == 2:
            quad[uniq] = quad.get(uniq, Fraction(0)) + fw
        else:
            higher[uniq] = higher.get(uniq, Fraction(0)) + fw
    quad = {k: v for k, v in quad.items() if v != 0}
    higher = {k: v for k, v in higher.items() if v != 0}
    return sense, c0, lin, quad, higher


def qubo_value(request, x):
    binary_vector(x, request["n"], "the answer must assign every variable 0 or 1")
    total = Fraction(float(request.get("constant", 0.0)))
    for i, w in request.get("linear", []):
        if x[i]:
            total += Fraction(float(w))
    for u, v, w in request.get("quadratic", []):
        if x[u] and x[v]:
            total += Fraction(float(w))
    for vs, w in request.get("terms", []):
        if all(x[v] for v in vs):
            total += Fraction(float(w))
    return total


def hyperedge_ceiling_exact(weight, duals):
    """Exact rational maximum of `weight * prod(u_i) - sum(duals[i] * u_i)` over `{0, 1}^k`."""
    if not duals:
        return weight
    all_sum = sum(duals, Fraction(0))
    neg_sum = sum((-a for a in duals if a < 0), Fraction(0))
    has_nonneg = any(a >= 0 for a in duals)
    all_ones = weight - all_sum
    not_all_ones = neg_sum if has_nonneg else neg_sum + max(duals)
    return max(all_ones, not_all_ones)


def qubo(request, answer):
    n = request["n"]
    proof = hint(answer)
    sense, c0, lin, quad, higher = qubo_canonical(request)
    if not is_num(answer["best"]):
        raise ValueError("best must be a finite number")
    val = qubo_value(request, answer["answer"])
    slack = rounding(request)
    if not abs(Fraction(float(answer["best"])) - val) <= slack:
        raise ValueError(f"the answer is worth {float(val)}, not {answer['best']}")
    canon_val = -val if sense == "min" else val
    bound_reported = Fraction(float(answer.get("bound", answer["best"])))
    if not is_num(answer.get("bound", answer["best"])):
        raise ValueError("bound must be a finite number")

    if "elimination_order" in proof:
        if higher:
            raise ValueError("elimination_order applies only to quadratic QUBO")
        all_fracs = [c0, *lin, *quad.values()]
        unit = max((f.denominator for f in all_fracs), default=1)
        gains = [int(f * unit) for f in lin]
        edges = [(u, v, 0, int(w * unit)) for (u, v), w in quad.items()]
        opt = int(c0 * unit) + largest(n, edges, proof["elimination_order"], gain=gains)
        if canon_val * unit != opt:
            raise ValueError("a better QUBO assignment exists")
        if abs(bound_reported - val) > slack:
            raise ValueError("bound does not match proven optimum")
        dir_word = "less" if sense == "min" else "more"
        return f"No assignment is worth {dir_word} than {float(val)}."

    if proof.get("exhaustive") is True:
        if n > 18:
            raise ValueError("exhaustive check limited to n <= 18")
        best_canon = None
        for mask in range(1 << n):
            cur = c0
            for i, w in enumerate(lin):
                if (mask >> i) & 1:
                    cur += w
            for (u, v), w in quad.items():
                if ((mask >> u) & 1) and ((mask >> v) & 1):
                    cur += w
            for vs, w in higher.items():
                if all((mask >> v) & 1 for v in vs):
                    cur += w
            if best_canon is None or cur > best_canon:
                best_canon = cur
        if canon_val != best_canon:
            raise ValueError("a better PUBO assignment exists")
        if abs(bound_reported - val) > slack:
            raise ValueError("bound does not match proven optimum")
        dir_word = "less" if sense == "min" else "more"
        return f"No assignment is worth {dir_word} than {float(val)}."

    if "dual_bound" in proof:
        db = proof["dual_bound"]
        q_msgs = {}
        for row in db.get("messages", []):
            if len(row) != 4:
                raise ValueError("each dual message must be [u, v, a, b]")
            u, v, a, b = row
            if not (is_int(u) and is_int(v) and 0 <= u < n and 0 <= v < n and u != v):
                raise ValueError("invalid dual message vertices")
            if not (is_num(a) and is_num(b)):
                raise ValueError("dual message weights must be finite numbers")
            fa, fb = Fraction(float(a)), Fraction(float(b))
            key = (u, v) if u < v else (v, u)
            pair = (fa, fb) if u < v else (fb, fa)
            if key in q_msgs:
                raise ValueError("duplicate dual message edge")
            q_msgs[key] = pair
        h_msgs = {}
        for row in db.get("term_messages", []):
            if len(row) != 2:
                raise ValueError("each term message must be [vars, duals]")
            vs, ds = row
            if len(vs) < 3 or len(ds) != len(vs):
                raise ValueError("invalid term message lengths")
            if not all(is_int(v) and 0 <= v < n for v in vs) or len({*vs}) != len(vs):
                raise ValueError("invalid term message variables")
            if not all(is_num(d) for d in ds):
                raise ValueError("term duals must be finite numbers")
            paired = sorted(zip(vs, (Fraction(float(d)) for d in ds)))
            key = tuple(v for v, _ in paired)
            if key in h_msgs:
                raise ValueError("duplicate term message")
            h_msgs[key] = tuple(d for _, d in paired)

        rem = list(lin)
        upper = c0
        for key in {*quad} | {*q_msgs}:
            u, v = key
            a, b = q_msgs.get(key, (Fraction(0), Fraction(0)))
            upper += hyperedge_ceiling_exact(quad.get(key, Fraction(0)), (a, b))
            rem[u] += a
            rem[v] += b
        for key in {*higher} | {*h_msgs}:
            ds = h_msgs.get(key, (Fraction(0),) * len(key))
            upper += hyperedge_ceiling_exact(higher.get(key, Fraction(0)), ds)
            for v, d in zip(key, ds):
                rem[v] += d
        upper += sum((r for r in rem if r > 0), Fraction(0))

        if sense == "max":
            if bound_reported < upper:
                raise ValueError(
                    f"certified dual bound is {float(upper)}, not {answer['bound']}"
                )
            return f"No assignment is worth more than {float(bound_reported)}."
        else:
            if bound_reported > -upper:
                raise ValueError(
                    f"certified dual lower bound is {float(-upper)}, not {answer['bound']}"
                )
            return f"No assignment is worth less than {float(bound_reported)}."

    raise ValueError("unknown QUBO proof format")


def ilp_canonical(request):
    n = request["n"]
    sense = request.get("sense", "max")
    if sense not in ("max", "min"):
        raise ValueError("sense must be max or min")
    sign = -1 if sense == "min" else 1
    obj = [c * sign for c in request["objective"]]
    rows = []
    rhs = []
    for con in request.get("constraints", []):
        dense = [0] * n
        for j, a in con["coeffs"]:
            dense[j] += a
        op = con["op"]
        b = con["rhs"]
        if op == "<=":
            rows.append(dense)
            rhs.append(b)
        elif op == ">=":
            rows.append([-a for a in dense])
            rhs.append(-b)
        elif op == "==":
            rows.append(dense)
            rhs.append(b)
            rows.append([-a for a in dense])
            rhs.append(-b)
        else:
            raise ValueError("invalid ILP operator")
    return sense, obj, rows, rhs


def ilp_value(request, x):
    sense, _, rows, rhs = ilp_canonical(request)
    binary_vector(x, request["n"], "the answer must assign every variable 0 or 1")
    for row, b in zip(rows, rhs):
        if dot(row, x) > b:
            raise ValueError("the answer violates a linear constraint")
    return dot(request["objective"], x)


def ilp_dual_exact(obj, rows, rhs, prices):
    if len(prices) != len(rhs) or not all(is_num(p) and p >= 0 for p in prices):
        raise ValueError("every canonical constraint needs a non-negative finite price")
    p_frac = [Fraction(float(p)) for p in prices]
    p_dot_b = sum((p * b for p, b in zip(p_frac, rhs)), Fraction(0))
    n = len(obj)
    gains = []
    for j in range(n):
        g = Fraction(obj[j]) - sum(
            (p * row[j] for p, row in zip(p_frac, rows)), Fraction(0)
        )
        gains.append(g)
    bound = p_dot_b + sum((g for g in gains if g > 0), Fraction(0))
    return p_dot_b, gains, bound


def ilp(request, answer):
    n = request["n"]
    proof = hint(answer)
    sense, obj, rows, rhs = ilp_canonical(request)
    status = answer["status"]

    if "farkas" in proof:
        if status != "infeasible":
            raise ValueError("farkas proof requires status = infeasible")
        _, _, f_bound = ilp_dual_exact([0] * n, rows, rhs, proof["farkas"])
        if f_bound >= 0:
            raise ValueError("farkas dual bound is not strictly negative")
        return "No binary assignment satisfies all linear constraints."

    if "bound_prices" in proof:
        _, _, dual_b = ilp_dual_exact(obj, rows, rhs, proof["bound_prices"])
        cap = math.floor(dual_b)
        if not is_int(answer["bound"]):
            raise ValueError("ILP bound must be an integer")
        if sense == "max":
            if answer["bound"] < cap:
                raise ValueError(
                    f"certified dual bound is {cap}, not {answer['bound']}"
                )
        else:
            if answer["bound"] > -cap:
                raise ValueError(
                    f"certified dual bound is {-cap}, not {answer['bound']}"
                )
        if answer.get("answer") is not None:
            val = ilp_value(request, answer["answer"])
            if val != answer["best"]:
                raise ValueError(f"the answer is worth {val}, not {answer['best']}")
            if status == "optimal" and answer["best"] != answer["bound"]:
                raise ValueError("optimal status requires best == bound")
        elif status == "optimal":
            raise ValueError("optimal status requires an answer")
        dir_word = "less" if sense == "min" else "more"
        return (
            f"No feasible binary assignment is worth {dir_word} than {answer['bound']}."
        )

    if "prices" in proof:
        prices = proof["prices"]
        p_dot_b, gains, _ = ilp_dual_exact(obj, rows, rhs, prices)
        if status == "infeasible":
            target = None
        elif status == "optimal":
            if not is_int(answer["best"]):
                raise ValueError("best must be an integer")
            val = ilp_value(request, answer["answer"])
            if val != answer["best"]:
                raise ValueError(f"the answer is worth {val}, not {answer['best']}")
            canon_best = -val if sense == "min" else val
            target = Fraction(canon_best + 1)
        else:
            raise ValueError("prices proof requires status optimal or infeasible")

        # Exact branch-and-bound with signed activity propagation and exact Fraction pruning.
        order = sorted(range(n), key=lambda j: -abs(gains[j]))
        stack = [(0, [2] * n)]
        while stack:
            depth, fixed = stack.pop()
            # Constraint propagation
            ok = True
            changed = True
            while changed and ok:
                changed = False
                for row, b in zip(rows, rhs):
                    lo = sum(
                        a for a, f in zip(row, fixed) if f == 1 or (f == 2 and a < 0)
                    )
                    if lo > b:
                        ok = False
                        break
                    slack = b - lo
                    for j, a in enumerate(row):
                        if fixed[j] == 2 and abs(a) > slack:
                            fixed[j] = 0 if a > 0 else 1
                            changed = True
            if not ok:
                continue
            if target is not None:
                bnd = p_dot_b + sum(
                    (
                        gains[j]
                        for j in range(n)
                        if fixed[j] == 1 or (fixed[j] == 2 and gains[j] > 0)
                    ),
                    Fraction(0),
                )
                if bnd < target:
                    continue
            nxt = depth
            while nxt < n and fixed[order[nxt]] != 2:
                nxt += 1
            if nxt == n:
                if all(dot(row, fixed) <= b for row, b in zip(rows, rhs)):
                    if target is None:
                        raise ValueError("a feasible assignment exists")
                    if dot(obj, fixed) >= target:
                        raise ValueError("a better feasible assignment exists")
                continue
            var = order[nxt]
            for bit in (0, 1):
                child = list(fixed)
                child[var] = bit
                stack.append((nxt + 1, child))
        if status == "infeasible":
            return "No binary assignment satisfies all linear constraints."
        dir_word = "less" if sense == "min" else "more"
        return (
            f"No feasible binary assignment is worth {dir_word} than {answer['best']}."
        )

    raise ValueError("unknown ILP proof format")


def clean_cnf_clause(n, raw):
    lits = []
    for lit in raw:
        if not is_int(lit) or lit == 0 or abs(lit) > n:
            raise ValueError("invalid literal")
        lits.append(lit)
    uniq = sorted({*lits}, key=lambda lit: (abs(lit), lit < 0))
    for a, b in zip(uniq, uniq[1:]):
        if a == -b:
            return None
    return uniq


def rup_step_implied(clauses, step):
    """Return True iff `step` is implied by Reverse Unit Propagation from `clauses`."""
    assign = {}
    conflict = False
    for lit in step:
        neg = -lit
        prev = assign.get(abs(neg))
        if prev is None:
            assign[abs(neg)] = neg > 0
        elif prev != (neg > 0):
            conflict = True
            break
    while not conflict:
        progressed = False
        for cl in clauses:
            sat_flag = False
            open_lit = 0
            open_cnt = 0
            for lit in cl:
                val = assign.get(abs(lit))
                if val is None:
                    if open_cnt == 0:
                        open_lit = lit
                        open_cnt = 1
                    elif lit != open_lit:
                        open_cnt = 2
                        break
                elif (lit > 0) == val:
                    sat_flag = True
                    break
            if sat_flag:
                continue
            if open_cnt == 0:
                conflict = True
                break
            if open_cnt == 1:
                assign[abs(open_lit)] = open_lit > 0
                progressed = True
        if not progressed:
            break
    return conflict


def verify_rup(base_clauses, rup_steps, assumptions=()):
    """Independently verify a RUP proof ending in [].

    Every non-empty learned clause in `rup_steps[:-1]` must be RUP-implied by `base_clauses`
    alone (and is appended to `base_clauses`), and the final empty clause `[]` must be
    RUP-implied by `base_clauses + [[-a] for a in assumptions]`.
    """
    if not isinstance(rup_steps, list) or not rup_steps or rup_steps[-1] != []:
        raise ValueError("RUP proof must end with the empty clause []")
    clauses = [list(c) for c in base_clauses]
    for step in rup_steps[:-1]:
        if not isinstance(step, list) or not all(
            is_int(lit) and lit != 0 for lit in step
        ):
            raise ValueError("invalid RUP clause")
        if not rup_step_implied(clauses, step):
            raise ValueError(f"clause {step} is not implied by RUP")
        if step:
            clauses.append(list(step))
    final_db = clauses + [[-b] for b in assumptions] if assumptions else clauses
    if not rup_step_implied(final_db, []):
        raise ValueError("empty clause [] is not implied by RUP")
    return clauses


def sat_value(request, x):
    n = request["n"]
    binary_vector(x, n, "the answer must assign every variable 0 or 1")
    for cl in request.get("clauses", []):
        clean = clean_cnf_clause(n, cl)
        if clean is not None and not any(
            (x[abs(lit) - 1] == 1) == (lit > 0) for lit in clean
        ):
            raise ValueError("the assignment falsifies a hard clause")
    total = 0
    for cl, w in request.get("soft", []):
        if any((x[abs(lit) - 1] == 1) == (lit > 0) for lit in cl):
            total += w
    return total


def sat(request, answer):
    n = request["n"]
    hard = []
    for cl in request.get("clauses", []):
        clean = clean_cnf_clause(n, cl)
        if clean is not None:
            hard.append(clean)
    soft = request.get("soft", [])
    status = answer["status"]

    if not soft:
        if status == "sat":
            sat_value(request, answer["assignment"])
            return "The assignment satisfies every clause."
        if status == "unsat":
            verify_rup(hard, hint(answer)["rup"])
            return "No assignment satisfies every clause."
        raise ValueError("the SAT answer leaves the formula open")

    # Weighted MaxSAT
    if status == "unsat":
        verify_rup(hard, hint(answer)["rup"])
        return "No assignment satisfies all hard clauses."
    if status not in ("optimal", "feasible"):
        raise ValueError("MaxSAT answer is neither optimal nor feasible")
    best = sat_value(request, answer["assignment"])
    if not is_int(answer["best"]) or answer["best"] != best:
        raise ValueError(
            f"the assignment satisfies weight {best}, not {answer['best']}"
        )

    cores = hint(answer)["cores"]
    clauses = [list(c) for c in hard]
    next_var = n + 1
    weights = {}
    const_lb = 0
    total_weight = 0
    for raw_cl, w in soft:
        if not is_int(w) or w <= 0:
            raise ValueError("soft weight must be positive integer")
        total_weight += w
        clean = clean_cnf_clause(n, raw_cl)
        if clean is None:
            continue
        if len(clean) == 0:
            const_lb += w
        elif len(clean) == 1:
            b = -clean[0]
            weights[b] = weights.get(b, 0) + w
        else:
            sel = next_var
            next_var += 1
            clauses.append(clean + [sel])
            for lit in clean:
                clauses.append([-sel, -lit])
            weights[sel] = weights.get(sel, 0) + w

    for step in cores:
        core = step["core"]
        delta = step["weight"]
        if not is_int(delta) or delta <= 0:
            raise ValueError("core weight must be a positive integer")
        if not core or len({*core}) != len(core):
            raise ValueError("core must list distinct literals")
        for b in core:
            if weights.get(b, 0) < delta:
                raise ValueError("core weight exceeds remaining soft literal weight")
        # Verify every learned clause is RUP from `clauses` alone and [] follows under `-core`.
        clauses = verify_rup(clauses, step["rup"], assumptions=core)
        for b in core:
            weights[b] -= delta
            if weights[b] == 0:
                del weights[b]
        const_lb += delta
        if len(core) >= 2:
            if step["fresh_start"] != next_var:
                raise ValueError("fresh_start mismatch in MaxSAT cascade")
            cur = core[0]
            for nxt in core[1:]:
                hi = next_var
                lo = next_var + 1
                next_var += 2
                for cl in (
                    [-cur, hi],
                    [-nxt, hi],
                    [cur, nxt, -hi],
                    [cur, -lo],
                    [nxt, -lo],
                    [-cur, -nxt, lo],
                ):
                    cleaned = clean_cnf_clause(next_var - 1, cl)
                    if cleaned is not None:
                        clauses.append(cleaned)
                cur = hi
                weights[lo] = weights.get(lo, 0) + delta

    bound = total_weight - const_lb
    if not is_int(answer["bound"]) or answer["bound"] != bound:
        raise ValueError(f"certified MaxSAT bound is {bound}, not {answer['bound']}")
    if status == "optimal" and best != bound:
        raise ValueError("optimal status requires best == bound")
    return f"No assignment satisfies soft weight more than {bound}."


def backtracking(request, answer):
    size = 2 ** request["n"]
    # The variables that each clause wants true, and those it wants false.
    clauses = [
        [
            sum({1 << abs(v) - 1 for v in clause if (v > 0) == side})
            for side in (True, False)
        ]
        for clause in request["clauses"]
    ]

    def works(x):
        return all(x & yes or ~x & no for yes, no in clauses)

    if answer["status"] == "found":
        if not works(*distinct([answer["assignment"]], size)):
            raise ValueError("the assignment breaks a clause")
        return "The assignment satisfies every clause."
    if answer["status"] != "none":
        raise ValueError("the answer leaves the question open")
    if any(map(works, range(size))):
        raise ValueError("some assignment satisfies every clause")
    return "No assignment satisfies every clause."


def polynomial_learning(request, answer):
    table = request["table"]
    terms = distinct(answer["terms"], len(table))
    for x, value in enumerate(table):
        # A term is the set of its variables. It counts where all of them are one.
        if sum(x & term == term for term in terms) % 2 != value:
            raise ValueError(f"the polynomial is wrong at {x}")
    return "The polynomial gives the whole table, and no other one does."


def simon(request, answer):
    table = request["table"]
    if answer["period"] is None:
        raise ValueError("the samples left the period open")
    (period,) = distinct([answer["period"]], len(table))
    if any(table[x ^ period] != value for x, value in enumerate(table)):
        raise ValueError("the table does not have this period")
    if len({*table}) != len(table) // (2 if period else 1):
        raise ValueError("the table has another period")
    if period == 0:
        return "No two inputs give equal values."
    return f"Two inputs give equal values exactly when their XOR is {period}."


def group_testing(request, answer):
    table = request["table"]
    if not answer["complete"]:
        raise ValueError("the search stopped before it found every item")
    items = distinct(answer["items"], len(table).bit_length() - 1)
    positive = sum(1 << i for i in items)
    if any(value != (x & positive > 0) for x, value in enumerate(table)):
        raise ValueError("the table has other positive items")
    return f"The positive items are {items} and no others."


def cos(x):
    """Cosine to 40 digits, from its power series after taking off whole turns."""
    x %= 2 * PI
    total = term = Decimal(1)
    k = 0
    while abs(term) > Decimal("1e-45"):
        k += 2
        term *= -x * x / (k * (k - 1))
        total += term
    return total


def spin(request, answer):
    n, times = request.get("n", 32), request["times"]
    values, bound = answer["magnetization"], answer["error_bound"]
    if len(values) != len(times):
        raise ValueError("every time needs one value")
    # The mean over all momenta. A momentum and its mirror image add the same.
    exact = [Decimal(0)] * len(times)
    for j in range(n // 2):
        c = cos(PI * (2 * j + 1) / n)
        x, y = (Decimal("0.4") - 2 * c) ** 2, 4 - 4 * c * c
        rate = 2 * (x + y).sqrt()
        for i, t in enumerate(times):
            exact[i] += (x + y * cos(rate * Decimal(t))) / (x + y) / (n // 2)
    error = max(abs(Decimal(v) - e) for v, e in zip(values, exact))
    if error > bound:
        raise ValueError(f"a value is off by {error:.2g}, more than {bound:.2g}")
    return f"No value is off by more than {bound:.2g}."


def amplitude_estimation(request, answer):
    bits, bound = request.get("bits", 5), answer["error_bound"]
    size = 2**bits
    squares = [Fraction(a) ** 2 for a in request["amplitudes"]]
    p = sum(squares[i] for i in request["good"]) / sum(squares)
    p = Decimal(p.numerator) / p.denominator
    # p is the squared sine of an angle. Double the angle until it has grown by size.
    wave = p
    for _ in range(bits):
        wave = 4 * wave * (1 - wave)
    exact = []
    for k in range(size // 2 + 1):
        v = (1 - cos(2 * PI * k / size)) / 2
        if abs(p - v) < Decimal("1e-40"):
            exact.append((v, Decimal(1)))
            continue
        # Both readings k and size - k mean v, except that the ends have only one.
        ways = 2 if 0 < k < size // 2 else 1
        exact.append((v, ways * wave * (p + v - 2 * p * v) / (size * (p - v)) ** 2))
    given = [*zip(answer["values"], answer["probabilities"])]
    slack = Decimal("1e-9")
    if len(given) != len(exact) or any(
        abs(Decimal(a) - b) > slack
        for row, pair in zip(given, exact)
        for a, b in zip(row, pair)
    ):
        raise ValueError("the distribution is wrong")
    chance = dict(given).get(answer["estimate"], 0)
    if chance < max(q for _, q in given):
        raise ValueError("the estimate is not the most likely value")
    if abs(Decimal(answer["estimate"]) - p) > bound:
        raise ValueError(f"the exact probability is {p:.6g}")
    return f"The estimate is within {bound:.2g} of the exact probability {p:.6g}."


CHECKS = dict(
    maxcut=maxcut,
    independent_set=independent_set,
    knapsack=knapsack,
    qubo=qubo,
    ilp=ilp,
    sat=sat,
    backtracking=backtracking,
    polynomial_learning=polynomial_learning,
    simon=simon,
    group_testing=group_testing,
    spin=spin,
    amplitude_estimation=amplitude_estimation,
)


VALUES = dict(
    maxcut=cut_value,
    independent_set=set_value,
    knapsack=pack_value,
    qubo=qubo_value,
    ilp=ilp_value,
    sat=sat_value,
)


def judge(request, claim, ruling):
    """Reach the verdict again from the claim, FAQE's answer and its proof."""
    task = request["task"]
    value, slack = VALUES[task], rounding(request)
    minimize = request.get("sense", "max") == "min" and task in ("qubo", "ilp")
    infeasible_case = ruling.get("best") is None

    limit = ""
    if infeasible_case:
        if ruling.get("proof") is None:
            raise ValueError("nothing proves infeasibility")
        check_obj = dict(
            ruling,
            status="infeasible" if task == "ilp" else "unsat",
            assignment=None,
        )
        limit = " " + CHECKS[task](request, check_obj)
        best = None
        bound = None
    else:
        best = value(request, ruling["answer"])
        if (
            not is_num(ruling["best"])
            or not abs(Fraction(ruling["best"]) - best) <= slack
        ):
            raise ValueError(f"FAQE's answer is not worth {ruling['best']}")
        bound = (
            Fraction(ruling["bound"])
            if "bound" in ruling and ruling["bound"] is not None
            else best
        )
        if ruling.get("proof") is not None:
            check_obj = dict(ruling)
            if task == "ilp":
                check_obj.setdefault(
                    "status", "optimal" if abs(bound - best) <= slack else "feasible"
                )
            elif task == "sat":
                check_obj["assignment"] = ruling["answer"]
                check_obj.setdefault(
                    "status", "optimal" if abs(bound - best) <= slack else "feasible"
                )
            limit = " " + CHECKS[task](request, check_obj)

    claimed, broken = claim.get("value"), None
    if claim.get("answer") is not None:
        try:
            found = value(request, claim["answer"])
            if claimed is None:
                claimed = found
            elif not is_num(claimed) or not abs(Fraction(claimed) - found) <= slack:
                broken = "its answer is not worth what it says"
        except ValueError as error:
            broken = error
    elif claimed is not None and not is_num(claimed):
        broken = "claimed value must be a finite number"

    if broken:
        verdict, words = "invalid", f"The claim is invalid: {broken}."
    elif infeasible_case:
        verdict, words = "impossible", "The claim is impossible."
    else:
        c_frac = Fraction(claimed)
        # Positive `behind` means FAQE's answer beats the claim.
        behind = (c_frac - best) if minimize else (best - c_frac)
        # Positive `beyond` means the claim beats the certified bound.
        beyond = (bound - c_frac) if minimize else (c_frac - bound)
        if behind > slack:
            verdict, words = "beaten", "The claim is beaten by FAQE's answer."
        elif not limit:
            raise ValueError("nothing rules out a better answer than the claim")
        elif beyond > slack:
            verdict, words = "impossible", "The claim is impossible."
        elif behind >= -slack and beyond >= -slack:
            verdict, words = "best_possible", "The claim is the best possible."
        else:
            raise ValueError("nothing rules out a better answer than the claim")

    if ruling["verdict"] != verdict:
        raise ValueError(f"the claim is {verdict}, not {ruling['verdict']}")
    return words + limit


def check(request, answer):
    """Return what the answer proves, in words. Raise ValueError if it does not hold.

    The request must be one that FAQE accepts, or one with a claim and the verdict on it.
    """
    if "claim" in request:
        return judge(request["request"], request["claim"], answer)
    if request["task"] not in CHECKS:
        raise ValueError(f"{request['task']} answers cannot be checked")
    with localcontext() as context:
        context.prec = 50
        return CHECKS[request["task"]](request, answer)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    try:
        files = [json.loads(Path(name).read_text()) for name in sys.argv[1:]]
        print("Proven.", check(*files))
    except ValueError as error:
        raise SystemExit(f"Not proven: {error}")
    except (LookupError, TypeError, AttributeError, ArithmeticError):
        raise SystemExit("Not proven: these files are not a request and its answer")
