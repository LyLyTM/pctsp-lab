"""Benchmarks for pctsp-lab: 8 tables, exact arithmetic, seeded."""

import math
import random
import statistics
import time
from fractions import Fraction

from pctsp.core import (
    christofides, cut_lp, cut_lp_weak, detour_join_oracle, dist_matrix,
    epsilon_reduction, graph_metric, gw_primal_dual, local_search, mst,
    opt_pctsp, petersen_metric, random_instance, threshold_rounding,
)


def stats(vals):
    return (f"mean {statistics.mean(vals):.3f}  "
            f"max {max(vals):.3f}  min {min(vals):.3f}")


def table1_gap_census():
    print("== 1. Integrality gap OPT/LP census (strong cut LP) ==")
    rng = random.Random(11)
    for label, gen in [
        ("manhattan n=10", lambda: random_instance(rng, 10, 20, 1, 40)),
        ("manhattan n=9 pen nho", lambda: random_instance(rng, 9, 20, 1, 5)),
    ]:
        gaps, frac = [], 0
        for _ in range(24):
            dist, pen = gen()
            opt, _ = opt_pctsp(dist, pen)
            lp = cut_lp(dist, pen)
            gaps.append(float(opt / lp["value"]))
            if any(0 < v < 1 for v in lp["z"].values()) or \
                    any(v.denominator > 1 for v in lp["x"].values()):
                frac += 1
        print(f"{label}: gap {stats(gaps)}  LP phan so {frac}/24")

    def euclid():
        pts = [(rng.randrange(20), rng.randrange(20)) for _ in range(9)]
        dist = [[round(10 * math.hypot(x1 - x2, y1 - y2))
                 for x2, y2 in pts] for x1, y1 in pts]
        pen = [Fraction(0)] + [Fraction(rng.randint(10, 400))
                                for _ in range(8)]
        return dist, pen
    gaps, frac = [], 0
    for _ in range(16):
        dist, pen = euclid()
        opt, _ = opt_pctsp(dist, pen)
        lp = cut_lp(dist, pen)
        gaps.append(float(opt / lp["value"]))
        if any(0 < v < 1 for v in lp["z"].values()):
            frac += 1
    print(f"euclid n=9: gap {stats(gaps)}  z phan so {frac}/16")


def table2_structured_and_weak():
    print("\n== 2. Structured gap (Petersen) + weak vs strong LP ==")
    dist = petersen_metric()
    for p in [1, 2, 3, 4, 6, 1000]:
        pen = [Fraction(0)] + [Fraction(p)] * 9
        opt, tour = opt_pctsp(dist, pen)
        lp = cut_lp(dist, pen)
        print(f"Petersen pen={p}: OPT {float(opt):.0f} LP "
              f"{float(lp['value']):.2f} gap {float(opt/lp['value']):.3f} "
              f"visited {len(tour)-1}/9")
    rng = random.Random(7)
    weak_gaps, over = [], 0
    for trial in range(48):
        plo, phi = (1, 5) if trial < 24 else (1, 40)
        dist, pen = random_instance(rng, 9, 20, plo, phi)
        opt, _ = opt_pctsp(dist, pen)
        g = float(opt / cut_lp_weak(dist, pen))
        weak_gaps.append(g)
        over += g > 1.5
    print(f"weak LP gap tren 48 instance: {stats(weak_gaps)}  "
          f"vuot 3/2: {over}/48")


def _algo_rows(plo, phi, count=20, seed=7):
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        dist, pen = random_instance(rng, 9, 20, plo, phi)
        opt, tour = opt_pctsp(dist, pen)
        lp = cut_lp(dist, pen)
        gw, gt, _ = gw_primal_dual(dist, pen)
        gw0, _, _ = gw_primal_dual(dist, pen, prune=False)
        ch, _ = christofides(dist, pen)
        thr_cost, thr_tour = min(
            (threshold_rounding(dist, pen, Fraction(t, 20), lp)
             for t in range(1, 21)), key=lambda r: r[0])
        gwls, _ = local_search(dist, pen, gt)
        thrls, _ = local_search(dist, pen, thr_tour)
        rows.append({
            "gap": opt / lp["value"], "gw": gw / lp["value"],
            "gw0": gw0 / lp["value"], "chr": ch / lp["value"],
            "thr": thr_cost / lp["value"], "gwls": gwls / lp["value"],
            "thrls": thrls / lp["value"], "vis": len(tour) - 1,
            "fracz": sum(1 for v in lp["z"].values() if 0 < v < 1),
            "rounds": lp["rounds"],
            "support": sum(1 for v in lp["x"].values() if v > 0),
        })
    return rows


def table3_algorithms():
    print("\n== 3. Algorithm ratios vs cut LP, by penalty scale (n=9) ==")
    for plo, phi, label in [(1, 5, "pen 1-5"), (1, 40, "pen 1-40"),
                            (50, 200, "pen 50-200")]:
        rows = _algo_rows(plo, phi)
        print(f"-- {label} (OPT visited mean "
              f"{statistics.mean(r['vis'] for r in rows):.1f}/8)")
        for k in ["gap", "gw0", "gw", "chr", "thr", "gwls", "thrls"]:
            print(f"   {k:6s} {stats([float(r[k]) for r in rows])}")


def table4_threshold_curve():
    print("\n== 4. Threshold tau sweep (ratio vs LP, pen 1-40, n=9) ==")
    rng = random.Random(21)
    insts = []
    for _ in range(16):
        dist, pen = random_instance(rng, 9, 20, 1, 40)
        insts.append((dist, pen, cut_lp(dist, pen)))
    for t in [1, 3, 5, 7, 9, 10, 11, 13, 15, 17, 19]:
        tau = Fraction(t, 20)
        vals = [float(threshold_rounding(dist, pen, tau, lp)[0]
                      / lp["value"]) for dist, pen, lp in insts]
        print(f"tau={float(tau):.2f}: {stats(vals)}")


def table5_detour_join():
    print("\n== 5. Detour join savings ==")
    # (a) tree on LP threshold support: outside penalties are the ones
    # OPT already decided to pay, so detours find nothing
    rng = random.Random(3)
    sav, used, tot = [], 0, 0
    for _ in range(30):
        dist, pen = random_instance(rng, 10, 20, 1, 40)
        lp = cut_lp(dist, pen)
        verts = [0] + [v for v in range(1, 10)
                       if 1 - lp["z"][v] >= Fraction(1, 2)]
        if len(verts) < 3:
            continue
        tree, _ = mst(dist, verts)
        deg = {v: 0 for v in verts}
        for u, v in tree:
            deg[u] += 1
            deg[v] += 1
        odd = [v for v in verts if deg[v] % 2]
        outside = [v for v in range(1, 10) if v not in verts]
        net, plain = detour_join_oracle(dist, pen, odd, outside)
        tot += 1
        sav.append(float(plain - net))
        used += net < plain
    print(f"(a) cay tren LP support: {tot} instance, co tiet kiem {used}, "
          f"saving {stats(sav) if sav else 'n/a'}")
    # (b) tree on the high-penalty half only: outside vertices still
    # carry real penalties, detours through them pay off
    rng = random.Random(3)
    sav, used, rel = [], 0, []
    for _ in range(30):
        dist, pen = random_instance(rng, 12, 20, 1, 60)
        order = sorted(range(1, 12), key=lambda v: -pen[v])
        verts = [0] + order[:6]
        outside = order[6:]
        tree, _ = mst(dist, verts)
        deg = {v: 0 for v in verts}
        for u, v in tree:
            deg[u] += 1
            deg[v] += 1
        odd = [v for v in verts if deg[v] % 2]
        net, plain = detour_join_oracle(dist, pen, odd, outside)
        sav.append(float(plain - net))
        used += net < plain
        if plain > 0:
            rel.append(float((plain - net) / plain))
    print(f"(b) cay tren nua penalty cao: 30 instance, co tiet kiem "
          f"{used}, saving {stats(sav)}, ti le so join thuong "
          f"mean {statistics.mean(rel):.3f}")


def table6_penalty_scale():
    print("\n== 6. Penalty scale: visited fraction + LP fractionality ==")
    for plo, phi in [(1, 2), (1, 5), (1, 10), (1, 40), (20, 80),
                     (200, 400)]:
        rows = _algo_rows(plo, phi, count=12, seed=13)
        print(f"pen {plo}-{phi}: visited "
              f"{statistics.mean(r['vis'] for r in rows):.1f}/8  "
              f"frac z {statistics.mean(r['fracz'] for r in rows):.2f}  "
              f"gap max {max(float(r['gap']) for r in rows):.3f}")


def table7_lp_structure():
    print("\n== 7. LP structure: constraint generation rounds/support ==")
    for n in [8, 9, 10]:
        rng = random.Random(31)
        rounds, support = [], []
        for _ in range(10):
            dist, pen = random_instance(rng, n, 20, 1, 40)
            lp = cut_lp(dist, pen)
            rounds.append(lp["rounds"])
            support.append(sum(1 for v in lp["x"].values() if v > 0))
        print(f"n={n}: constraints generated mean "
              f"{statistics.mean(rounds):.1f} (tong co the "
              f"{(n-1) * 2 ** (n-2)}), x-support mean "
              f"{statistics.mean(support):.1f}")


def table8_epsilon_and_scaling():
    print("\n== 8. Epsilon reduction arithmetic + scaling ==")
    for eps in [Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000)]:
        gain = epsilon_reduction(eps)
        print(f"TSP 3/2-{float(eps):.3f} -> PCTSP gain eps^3/16 = "
              f"{gain} = {float(gain):.2e}")
    for n in [8, 9, 10, 11]:
        rng = random.Random(41)
        t = time.time()
        for _ in range(4):
            dist, pen = random_instance(rng, n, 20, 1, 40)
            opt_pctsp(dist, pen)
            cut_lp(dist, pen)
        print(f"n={n}: OPT+LP x4 = {time.time()-t:.1f}s")


if __name__ == "__main__":
    t0 = time.time()
    table1_gap_census()
    table2_structured_and_weak()
    table3_algorithms()
    table4_threshold_curve()
    table5_detour_join()
    table6_penalty_scale()
    table7_lp_structure()
    table8_epsilon_and_scaling()
    print(f"\ntong thoi gian: {time.time()-t0:.1f}s")
