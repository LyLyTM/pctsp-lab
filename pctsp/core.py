"""Prize-collecting TSP: exact small-instance laboratory.

Reconstruction (explicit, from the abstract of arXiv:2612.37730 only):
metric PCTSP -- closed walk from a depot (vertex 0), cost = walk length
+ penalties of missed vertices.  The paper's algorithm (primal-dual tree
with penalty-proportional budgets, parity join with penalty-saving
detours, laminar discounts, threshold rounding) is NOT reproduced; this
lab rebuilds the surrounding objects exactly at small scale:

* OPT by Held-Karp DP over subsets containing the depot;
* the natural cut relaxation
      min  sum_e c_e x_e + sum_v pi_v z_v
      s.t. x(delta(S)) + 2 sum_{v in S} z_v >= 2   (S nonempty, 0 not in S)
           x, z >= 0
  solved exactly through its dual with a Fraction simplex, returning a
  primal/dual pair whose feasibility + equal objectives certify the value;
* a Goemans-Williamson style moat-growing primal-dual heuristic
  (budgets proportional to penalties, as in the abstract's description);
* Christofides on all vertices / on threshold-rounded LP support;
* an exact oracle for penalty-saving detours in the parity join;
* oracle-guided drop/add local search.

All arithmetic is exact (int / Fraction).  Distances are Manhattan on
integer grid points unless an explicit matrix is supplied.
"""

from fractions import Fraction
from itertools import combinations
import random


# ---------------------------------------------------------------- instances

def dist_matrix(points):
    return [[abs(x1 - x2) + abs(y1 - y2) for (x2, y2) in points]
            for (x1, y1) in points]


def random_instance(rng, n, grid=20, pen_lo=1, pen_hi=40):
    pts = [(rng.randrange(grid), rng.randrange(grid)) for _ in range(n)]
    pen = [Fraction(0)] + [Fraction(rng.randint(pen_lo, pen_hi))
                            for _ in range(n - 1)]
    return dist_matrix(pts), pen


def solution_cost(dist, pen, tour):
    """tour: order of visited vertices starting at depot 0 (no repeat)."""
    n = len(dist)
    visited = set(tour)
    walk = sum(dist[tour[i]][tour[(i + 1) % len(tour)]]
               for i in range(len(tour))) if len(tour) > 1 else 0
    return walk + sum(pen[v] for v in range(1, n) if v not in visited)


# ---------------------------------------------------------------- exact OPT

def held_karp(dist, verts):
    """Exact shortest closed tour through verts (must contain 0).

    Returns (cost, order).  DP over subsets of verts[1:].
    """
    others = [v for v in verts if v != 0]
    m = len(others)
    if m == 0:
        return Fraction(0), [0]
    # dp[mask][i]: depot -> ... -> others[i], visiting mask
    INF = None
    dp = {}
    par = {}
    for i, v in enumerate(others):
        dp[(1 << i, i)] = Fraction(dist[0][v])
        par[(1 << i, i)] = -1
    for mask in range(1, 1 << m):
        for i in range(m):
            cur = dp.get((mask, i))
            if cur is None:
                continue
            for j in range(m):
                if mask >> j & 1:
                    continue
                nm = mask | (1 << j)
                val = cur + dist[others[i]][others[j]]
                if (nm, j) not in dp or val < dp[(nm, j)]:
                    dp[(nm, j)] = val
                    par[(nm, j)] = i
    full = (1 << m) - 1
    best_i = min(range(m), key=lambda i: dp[(full, i)] + dist[others[i]][0])
    cost = dp[(full, best_i)] + dist[others[best_i]][0]
    order_idx = []
    mask, i = full, best_i
    while i != -1:
        order_idx.append(others[i])
        pi = par[(mask, i)]
        mask ^= 1 << i
        i = pi
    return cost, [0] + order_idx[::-1]


def opt_pctsp(dist, pen):
    """Exact OPT: min over visited subsets containing the depot."""
    n = len(dist)
    best = None
    best_tour = None
    for mask in range(1 << (n - 1)):
        verts = [0] + [v for v in range(1, n) if mask >> (v - 1) & 1]
        tc, order = held_karp(dist, verts)
        total = tc + sum(pen[v] for v in range(1, n) if v not in verts)
        if best is None or total < best:
            best, best_tour = total, order
    return best, best_tour


def brute_opt(dist, pen):
    """Independent oracle: enumerate subsets x permutations (tiny n)."""
    from itertools import permutations
    n = len(dist)
    best = None
    for mask in range(1 << (n - 1)):
        verts = [v for v in range(1, n) if mask >> (v - 1) & 1]
        for perm in permutations(verts):
            c = solution_cost(dist, pen, [0] + list(perm))
            if best is None or c < best:
                best = c
    return best


# ---------------------------------------------------------------- cut LP

def _simplex_max(c, A, b):
    """max c.w s.t. A w <= b, w >= 0, b >= 0.  Exact Fraction, Bland.

    Returns (value, w, shadow) where shadow[i] is the dual multiplier of
    constraint i (coefficient of its slack in the final objective row).
    """
    m = len(A)
    nv = len(c)
    # tableau rows: constraints; columns: vars + slacks + rhs
    T = []
    basis = []
    for i in range(m):
        row = [Fraction(A[i][j]) for j in range(nv)]
        row += [Fraction(1) if k == i else Fraction(0) for k in range(m)]
        row.append(Fraction(b[i]))
        T.append(row)
        basis.append(nv + i)
    obj = [Fraction(-c[j]) for j in range(nv)] + [Fraction(0)] * (m + 1)
    width = nv + m + 1
    while True:
        enter = -1
        for j in range(nv + m):
            if obj[j] < 0:
                enter = j
                break
        if enter == -1:
            break
        leave = -1
        best_ratio = None
        for i in range(m):
            a = T[i][enter]
            if a > 0:
                ratio = T[i][width - 1] / a
                if (best_ratio is None or ratio < best_ratio
                        or (ratio == best_ratio and basis[i] < basis[leave])):
                    best_ratio, leave = ratio, i
        if leave == -1:
            raise ValueError("unbounded LP")
        piv = T[leave][enter]
        T[leave] = [v / piv for v in T[leave]]
        for i in range(m):
            if i != leave and T[i][enter] != 0:
                f = T[i][enter]
                T[i] = [a - f * bb for a, bb in zip(T[i], T[leave])]
        if obj[enter] != 0:
            f = obj[enter]
            obj = [a - f * bb for a, bb in zip(obj, T[leave])]
        basis[leave] = enter
    w = [Fraction(0)] * nv
    for i in range(m):
        if basis[i] < nv:
            w[basis[i]] = T[i][width - 1]
    shadow = [obj[nv + i] for i in range(m)]
    return obj[width - 1], w, shadow


def cut_lp(dist, pen):
    """Exact optimum of the cut relaxation, with certificate.

    Primal:  min sum_e c_e x_e + sum_v pi_v z_v
             s.t. x(delta(S)) + 2 z_v >= 2  for all S not containing 0
                  and every v in S;  x, z >= 0.
    (The per-vertex form matters: x(delta(S)) + 2 sum_{v in S} z_v >= 2
    would let a whole disconnected cluster pay total z = 1 spread over
    its vertices -- a strictly weaker relaxation, gap > 3/2 observed.)

    Solved by exact constraint generation: the restricted primal is
    solved through its dual with the Fraction simplex; separation is
    brute force over subsets.  Returns dict(value, x, z, w) where w maps
    generated constraints (S_mask, v) to dual multipliers; primal
    feasibility (separation), dual feasibility and equal objectives
    certify optimality.
    """
    n = len(dist)
    edges = [(u, v) for u in range(n) for v in range(u + 1, n)]
    eidx = {e: i for i, e in enumerate(edges)}
    # primal variables: x_e (len(edges)), then z_v for v=1..n-1
    c_primal = [Fraction(dist[u][v]) for (u, v) in edges] \
        + [Fraction(pen[v]) for v in range(1, n)]
    generated = [(1 << (v - 1), v) for v in range(1, n)]
    while True:
        # dual of restricted primal: max 2 sum w, A^T w <= c_primal
        A = [[Fraction(0)] * len(generated) for _ in c_primal]
        for j, (S, v) in enumerate(generated):
            inside = {u for u in range(1, n) if (S >> (u - 1)) & 1}
            for (a, b) in edges:
                if (a in inside) != (b in inside):
                    A[eidx[(a, b)]][j] = Fraction(1)
            A[len(edges) + v - 1][j] = Fraction(2)
        value, w, shadow = _simplex_max([Fraction(2)] * len(generated),
                                        A, c_primal)
        x = {e: shadow[eidx[e]] for e in edges}
        z = {v: shadow[len(edges) + v - 1] for v in range(1, n)}
        # separation: most violated (S, v)
        worst, worst_val = None, Fraction(2)
        for S in range(1, 1 << (n - 1)):
            inside = [v for v in range(1, n) if (S >> (v - 1)) & 1]
            inset = set(inside)
            cut = sum(x[e] for e in edges
                      if (e[0] in inset) != (e[1] in inset))
            for v in inside:
                val = cut + 2 * z[v]
                if val < worst_val:
                    worst, worst_val = (S, v), val
        if worst is None:
            wdict = {generated[j]: w[j] for j in range(len(generated))
                     if w[j] > 0}
            _check_lp_certificate(dist, pen, value, x, z, wdict)
            return {"value": value, "x": x, "z": z, "w": wdict,
                    "rounds": len(generated)}
        generated.append(worst)


def _check_lp_certificate(dist, pen, value, x, z, w):
    n = len(dist)
    assert all(v >= 0 for v in x.values()) and all(v >= 0 for v in z.values())
    primal = sum(dist[u][v] * x[(u, v)] for (u, v) in x) \
        + sum(pen[v] * z[v] for v in z)
    assert primal == value, (primal, value)
    for S in range(1, 1 << (n - 1)):
        inside = [v for v in range(1, n) if (S >> (v - 1)) & 1]
        inset = set(inside)
        cut = sum(x[e] for e in x if (e[0] in inset) != (e[1] in inset))
        for v in inside:
            assert cut + 2 * z[v] >= 2, (S, v)
    assert 2 * sum(w.values()) == value
    for (u, v) in x:
        s = sum(wv for (S, _), wv in w.items()
                if ((u in {t for t in range(1, n) if (S >> (t - 1)) & 1})
                    != (v in {t for t in range(1, n)
                              if (S >> (t - 1)) & 1})))
        assert s <= dist[u][v], (u, v)
    for v in range(1, n):
        assert 2 * sum(wv for (S, u), wv in w.items() if u == v) <= pen[v], v


# ---------------------------------------------------------------- heuristics

def mst(dist, verts):
    """Prim. Returns (edges, cost)."""
    verts = list(verts)
    in_tree = {verts[0]}
    edges, cost = [], Fraction(0)
    while len(in_tree) < len(verts):
        bu, bv, bc = None, None, None
        for u in in_tree:
            for v in verts:
                if v not in in_tree and (bc is None or dist[u][v] < bc):
                    bu, bv, bc = u, v, dist[u][v]
        edges.append((bu, bv))
        cost += bc
        in_tree.add(bv)
    return edges, cost


def min_matching(dist, verts):
    """Min-weight perfect matching on verts (even count), DP bitmask."""
    verts = list(verts)
    m = len(verts)
    assert m % 2 == 0
    dp = {0: (Fraction(0), [])}
    for mask in range(1 << m):
        if mask not in dp:
            continue
        rest = [i for i in range(m) if not (mask >> i & 1)]
        if not rest:
            continue
        i = rest[0]
        for j in rest[1:]:
            nm = mask | (1 << i) | (1 << j)
            val = dp[mask][0] + dist[verts[i]][verts[j]]
            if nm not in dp or val < dp[nm][0]:
                dp[nm] = (val, dp[mask][1] + [(verts[i], verts[j])])
    return dp[(1 << m) - 1][1], dp[(1 << m) - 1][0]


def _euler_shortcut(edges, start=0):
    adj = {}
    for (u, v) in edges:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    stack, circuit = [start], []
    adj = {k: list(v) for k, v in adj.items()}
    while stack:
        u = stack[-1]
        if adj.get(u):
            v = adj[u].pop()
            adj[v].remove(u)
            stack.append(v)
        else:
            circuit.append(stack.pop())
    seen, tour = set(), []
    for v in circuit:
        if v not in seen:
            seen.add(v)
            tour.append(v)
    return tour


def christofides(dist, pen, verts=None):
    """Christofides tour on verts (default all); penalties for the rest."""
    n = len(dist)
    verts = list(range(n)) if verts is None else sorted(set(verts) | {0})
    if len(verts) == 1:
        return solution_cost(dist, pen, [0]), [0]
    tree, _ = mst(dist, verts)
    deg = {v: 0 for v in verts}
    for (u, v) in tree:
        deg[u] += 1
        deg[v] += 1
    odd = [v for v in verts if deg[v] % 2 == 1]
    join, _ = min_matching(dist, odd)
    tour = _euler_shortcut(tree + join)
    return solution_cost(dist, pen, tour), tour


def gw_primal_dual(dist, pen, prune=True):
    """Moat-growing primal-dual (GW style) for the cut relaxation / 2.

    Components not containing the depot grow duals at rate 1; an edge
    becomes tight when the duals of cuts separating its ends reach
    c_e / 2; a component deactivates when the duals grown inside it
    reach the sum of its penalties (budget proportional to penalties).
    The resulting forest is doubled and shortcut; optional leaf pruning
    drops a leaf vertex when its tree edge costs more than its penalty.
    Returns (cost, tour, info).
    """
    n = len(dist)
    comp = {v: frozenset([v]) for v in range(n)}
    members = {frozenset([v]): {v} for v in range(n)}
    grown_inside = {frozenset([v]): Fraction(0) for v in range(n)}
    active = {frozenset([v]): v != 0 for v in range(n)}
    dual_edge = {(u, v): Fraction(0)
                 for u in range(n) for v in range(u + 1, n)}
    forest = []

    def comp_of(v):
        return comp[v]

    while True:
        comps = list(members)
        if len(comps) == 1:
            break
        if not any(active[c] for c in comps):
            break
        # next event time
        dt = None
        events = []
        for (u, v), d in dual_edge.items():
            cu, cv = comp_of(u), comp_of(v)
            if cu == cv:
                continue
            rate = (1 if active[cu] else 0) + (1 if active[cv] else 0)
            if rate == 0:
                continue
            t = (Fraction(dist[u][v], 2) - d) / rate
            events.append((t, "edge", (u, v)))
        for c in comps:
            if active[c]:
                budget = sum(pen[v] for v in members[c])
                t = budget - grown_inside[c]
                events.append((t, "deactivate", c))
        if not events:
            break
        dt = min(t for t, _, _ in events)
        assert dt >= 0
        # advance duals
        for (u, v) in dual_edge:
            cu, cv = comp_of(u), comp_of(v)
            if cu != cv:
                dual_edge[(u, v)] += dt * ((1 if active[cu] else 0)
                                            + (1 if active[cv] else 0))
        for c in comps:
            if active[c]:
                grown_inside[c] += dt
        # process events at dt: deactivations first, then tight edges
        for t, kind, payload in events:
            if t == dt and kind == "deactivate" and payload in members:
                active[payload] = False
        merged = True
        while merged:
            merged = False
            for t, kind, payload in events:
                if kind != "edge":
                    continue
                u, v = payload
                cu, cv = comp_of(u), comp_of(v)
                if cu == cv:
                    continue
                if dual_edge[(u, v)] >= Fraction(dist[u][v], 2):
                    forest.append((u, v))
                    new = cu | cv
                    members[new] = members.pop(cu) | members.pop(cv)
                    grown_inside[new] = grown_inside.pop(cu) \
                        + grown_inside.pop(cv)
                    active[new] = active.pop(cu) or active.pop(cv)
                    if 0 in members[new]:
                        active[new] = False
                    for w in members[new]:
                        comp[w] = new
                    merged = True
                    break
    # keep only the depot's tree component
    depot_comp = comp_of(0)
    verts = sorted(members[depot_comp])
    edges = [(u, v) for (u, v) in forest if u in members[depot_comp]]
    if prune:
        changed = True
        while changed:
            changed = False
            deg = {v: 0 for v in verts}
            for (u, v) in edges:
                deg[u] += 1
                deg[v] += 1
            for (u, v) in list(edges):
                leaf = u if deg[u] == 1 and u != 0 else \
                    v if deg[v] == 1 and v != 0 else None
                if leaf is not None and dist[u][v] > pen[leaf]:
                    edges.remove((u, v))
                    verts.remove(leaf)
                    changed = True
                    break
    if len(verts) == 1:
        return solution_cost(dist, pen, [0]), [0], {"forest": forest}
    tour = _euler_shortcut(edges + edges)
    return solution_cost(dist, pen, tour), tour, {"forest": forest,
                                                  "verts": verts}


def threshold_rounding(dist, pen, tau, lp=None):
    """Include v iff 1 - z_v >= tau in the cut LP, then Christofides."""
    lp = lp or cut_lp(dist, pen)
    verts = [0] + [v for v in range(1, len(dist))
                   if 1 - lp["z"][v] >= tau]
    return christofides(dist, pen, verts)


def detour_join_oracle(dist, pen, odd, outside):
    """Exact min parity join where each join edge may detour through one
    distinct outside vertex v, saving its penalty pi_v.

    Model (explicit): join = perfect matching on `odd`; an edge (a, b)
    may be replaced by a-v-b for a distinct v in `outside`, gaining
    pi_v.  Returns (net_cost, plain_cost) where plain is the matching
    without detours.  DP over (odd mask, outside mask).
    """
    odd, outside = list(odd), list(outside)
    m, k = len(odd), len(outside)
    plain = min_matching(dist, odd)[1] if m else Fraction(0)
    dp = {(0, 0): Fraction(0)}
    for mask in range(1 << m):
        for omask in range(1 << k):
            cur = dp.get((mask, omask))
            if cur is None:
                continue
            rest = [i for i in range(m) if not (mask >> i & 1)]
            if not rest:
                continue
            i = rest[0]
            for j in rest[1:]:
                nm = mask | (1 << i) | (1 << j)
                a, b = odd[i], odd[j]
                val = cur + dist[a][b]
                if (nm, omask) not in dp or val < dp[(nm, omask)]:
                    dp[(nm, omask)] = val
                for t, v in enumerate(outside):
                    if omask >> t & 1:
                        continue
                    val = cur + dist[a][v] + dist[v][b] - pen[v]
                    key = (nm, omask | (1 << t))
                    if key not in dp or val < dp[key]:
                        dp[key] = val
    full = (1 << m) - 1
    best = min(dp[(full, om)] for om in range(1 << k) if (full, om) in dp)
    return best, plain


def local_search(dist, pen, start_verts):
    """Oracle-guided drop/add hill climbing with exact subset tours."""
    n = len(dist)
    cur = set(start_verts) | {0}

    def cost(s):
        tc, _ = held_karp(dist, sorted(s))
        return tc + sum(pen[v] for v in range(1, n) if v not in s)

    cur_cost = cost(cur)
    improved = True
    while improved:
        improved = False
        for v in range(1, n):
            cand = cur ^ {v}
            c = cost(cand)
            if c < cur_cost:
                cur, cur_cost, improved = cand, c, True
    _, tour = held_karp(dist, sorted(cur))
    return cur_cost, tour


def epsilon_reduction(eps):
    """(3/2 - eps) TSP vs subtour -> (3/2 - eps^3/16) PCTSP vs cut LP."""
    return Fraction(eps) ** 3 / 16


def cut_lp_weak(dist, pen):
    """Weaker relaxation x(delta(S)) + 2 sum_{v in S} z_v >= 2.

    A disconnected cluster may pay total z = 1 spread over its vertices,
    so this LP can sit strictly below OPT / 1.5 (observed in the lab);
    it is NOT the relaxation of the abstract.  Same exact constraint
    generation machinery; returns the value only.
    """
    n = len(dist)
    edges = [(u, v) for u in range(n) for v in range(u + 1, n)]
    eidx = {e: i for i, e in enumerate(edges)}
    c_primal = [Fraction(dist[u][v]) for (u, v) in edges] \
        + [Fraction(pen[v]) for v in range(1, n)]
    generated = [1 << (v - 1) for v in range(1, n)]
    while True:
        A = [[Fraction(0)] * len(generated) for _ in c_primal]
        for j, S in enumerate(generated):
            inside = {u for u in range(1, n) if (S >> (u - 1)) & 1}
            for (a, b) in edges:
                if (a in inside) != (b in inside):
                    A[eidx[(a, b)]][j] = Fraction(1)
            for v in inside:
                A[len(edges) + v - 1][j] = Fraction(2)
        value, w, shadow = _simplex_max([Fraction(2)] * len(generated),
                                        A, c_primal)
        x = {e: shadow[eidx[e]] for e in edges}
        z = {v: shadow[len(edges) + v - 1] for v in range(1, n)}
        worst, worst_val = None, Fraction(2)
        for S in range(1, 1 << (n - 1)):
            inside = [v for v in range(1, n) if (S >> (v - 1)) & 1]
            inset = set(inside)
            val = sum(x[e] for e in edges
                      if (e[0] in inset) != (e[1] in inset)) \
                + 2 * sum(z[v] for v in inside)
            if val < worst_val:
                worst, worst_val = S, val
        if worst is None:
            return value
        generated.append(worst)


def graph_metric(n, edges):
    """All-pairs shortest paths of an unweighted graph (exact ints)."""
    INF = 10 ** 9
    d = [[0 if i == j else INF for j in range(n)] for i in range(n)]
    for u, v in edges:
        d[u][v] = d[v][u] = 1
    for k in range(n):
        for i in range(n):
            dik = d[i][k]
            for j in range(n):
                if dik + d[k][j] < d[i][j]:
                    d[i][j] = dik + d[k][j]
    return d


def petersen_metric():
    edges = [(i, (i + 1) % 5) for i in range(5)] \
        + [(5, 7), (7, 9), (9, 6), (6, 8), (8, 5)] \
        + [(i, i + 5) for i in range(5)]
    return graph_metric(10, edges)
