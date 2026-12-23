import random
import unittest
from fractions import Fraction

from pctsp.core import (
    brute_opt, christofides, cut_lp, cut_lp_weak, detour_join_oracle,
    dist_matrix, epsilon_reduction, graph_metric, gw_primal_dual,
    held_karp, local_search, min_matching, mst, opt_pctsp,
    petersen_metric, random_instance, solution_cost, threshold_rounding,
)


class TestExactOpt(unittest.TestCase):
    def test_opt_matches_brute(self):
        rng = random.Random(42)
        for _ in range(8):
            dist, pen = random_instance(rng, 7)
            opt, tour = opt_pctsp(dist, pen)
            self.assertEqual(opt, brute_opt(dist, pen))
            self.assertEqual(solution_cost(dist, pen, tour), opt)

    def test_held_karp_square(self):
        dist = dist_matrix([(0, 0), (0, 2), (2, 2), (2, 0)])
        cost, order = held_karp(dist, [0, 1, 2, 3])
        self.assertEqual(cost, 8)
        self.assertEqual(sorted(order), [0, 1, 2, 3])

    def test_huge_penalties_visit_all(self):
        rng = random.Random(3)
        dist, _ = random_instance(rng, 8)
        pen = [Fraction(0)] + [Fraction(10 ** 6)] * 7
        opt, tour = opt_pctsp(dist, pen)
        self.assertEqual(len(tour), 8)
        self.assertEqual(opt, held_karp(dist, list(range(8)))[0])

    def test_tiny_penalties_stay_home(self):
        dist = dist_matrix([(0, 0), (10, 0), (0, 10)])
        pen = [Fraction(0), Fraction(1), Fraction(1)]
        opt, tour = opt_pctsp(dist, pen)
        self.assertEqual(opt, 2)
        self.assertEqual(tour, [0])


class TestCutLP(unittest.TestCase):
    def test_lp_below_opt_with_certificate(self):
        # cut_lp internally asserts primal/dual feasibility + equality
        rng = random.Random(7)
        for _ in range(10):
            dist, pen = random_instance(rng, 8)
            opt, _ = opt_pctsp(dist, pen)
            lp = cut_lp(dist, pen)
            self.assertLessEqual(lp["value"], opt)
            self.assertLessEqual(lp["value"], Fraction(3, 2) * opt)

    def test_petersen_gap(self):
        dist = petersen_metric()
        pen = [Fraction(0)] + [Fraction(3)] * 9
        opt, _ = opt_pctsp(dist, pen)
        lp = cut_lp(dist, pen)
        self.assertEqual(opt, 11)
        self.assertEqual(lp["value"], 10)
        self.assertEqual(opt / lp["value"], Fraction(11, 10))

    def test_weak_lp_can_break_three_halves(self):
        # regression instance found by the lab: weak LP gap 68/45 > 3/2,
        # strong (per-vertex) LP is integral here
        rng = random.Random(7)
        found = None
        for trial in range(48):
            plo, phi = (1, 5) if trial < 24 else (1, 40)
            dist, pen = random_instance(rng, 9, 20, plo, phi)
            opt, _ = opt_pctsp(dist, pen)
            weak = cut_lp_weak(dist, pen)
            if opt / weak > Fraction(3, 2):
                found = (dist, pen, opt, weak)
                break
        self.assertIsNotNone(found)
        dist, pen, opt, weak = found
        self.assertEqual(opt / weak, Fraction(68, 45))
        self.assertEqual(cut_lp(dist, pen)["value"], opt)

    def test_weak_below_strong(self):
        rng = random.Random(9)
        for _ in range(6):
            dist, pen = random_instance(rng, 8)
            self.assertLessEqual(cut_lp_weak(dist, pen),
                                 cut_lp(dist, pen)["value"])

    def test_single_vertex_lp(self):
        dist = [[0, 5], [5, 0]]
        pen = [Fraction(0), Fraction(6)]
        # tour 10 vs penalty 6; LP: 10(1-z) + 6z minimized at z=1
        self.assertEqual(cut_lp(dist, pen)["value"], 6)
        pen = [Fraction(0), Fraction(12)]
        self.assertEqual(cut_lp(dist, pen)["value"], 10)


class TestHeuristics(unittest.TestCase):
    def test_christofides_valid(self):
        rng = random.Random(5)
        for _ in range(6):
            dist, pen = random_instance(rng, 9)
            cost, tour = christofides(dist, pen)
            self.assertEqual(solution_cost(dist, pen, tour), cost)
            opt, _ = opt_pctsp(dist, pen)
            self.assertGreaterEqual(cost, opt)

    def test_gw_valid_and_pruning_helps(self):
        rng = random.Random(5)
        for _ in range(6):
            dist, pen = random_instance(rng, 9, 20, 1, 5)
            cost, tour, _ = gw_primal_dual(dist, pen, prune=True)
            cost0, _, _ = gw_primal_dual(dist, pen, prune=False)
            self.assertEqual(solution_cost(dist, pen, tour), cost)
            self.assertLessEqual(cost, cost0)

    def test_threshold_rounding_valid(self):
        rng = random.Random(5)
        dist, pen = random_instance(rng, 9)
        lp = cut_lp(dist, pen)
        for t in range(1, 20):
            cost, tour = threshold_rounding(dist, pen, Fraction(t, 20), lp)
            self.assertEqual(solution_cost(dist, pen, tour), cost)

    def test_local_search_never_worse_and_local_opt(self):
        rng = random.Random(5)
        dist, pen = random_instance(rng, 9)
        _, tour = christofides(dist, pen)
        cost, tour2 = local_search(dist, pen, tour)
        self.assertLessEqual(cost, solution_cost(dist, pen, tour))
        # no single drop/add improves
        cur = set(tour2)
        for v in range(1, 9):
            cand = sorted(cur ^ {v})
            tc, _ = held_karp(dist, cand)
            total = tc + sum(pen[u] for u in range(1, 9) if u not in cand)
            self.assertGreaterEqual(total, cost)

    def test_mst_and_matching(self):
        dist = dist_matrix([(0, 0), (0, 2), (2, 2), (2, 0)])
        _, cost = mst(dist, [0, 1, 2, 3])
        self.assertEqual(cost, 6)
        _, mcost = min_matching(dist, [0, 1, 2, 3])
        self.assertEqual(mcost, 4)


class TestDetourJoin(unittest.TestCase):
    def test_detour_saves_penalty(self):
        # odd = {1, 3} far apart; outside vertex 2 sits on the way with
        # a large penalty: detour 1-2-3 saves pi_2
        dist = dist_matrix([(0, 0), (10, 0), (10, 5), (10, 10)])
        pen = [Fraction(0), Fraction(0), Fraction(30), Fraction(0)]
        net, plain = detour_join_oracle(dist, pen, [1, 3], [2])
        self.assertEqual(plain, 10)
        self.assertEqual(net, 10 - 30)

    def test_detour_never_worse_than_plain(self):
        rng = random.Random(4)
        for _ in range(8):
            dist, pen = random_instance(rng, 9)
            net, plain = detour_join_oracle(dist, pen, [1, 2, 3, 4],
                                            [5, 6, 7, 8])
            self.assertLessEqual(net, plain)


class TestMisc(unittest.TestCase):
    def test_epsilon_reduction(self):
        self.assertEqual(epsilon_reduction(Fraction(1, 2)),
                         Fraction(1, 128))
        # KKG-scale epsilon: gain shrinks cubically
        self.assertLess(epsilon_reduction(Fraction(1, 100)),
                        Fraction(1, 10 ** 7))

    def test_graph_metric_petersen_diameter(self):
        dist = petersen_metric()
        self.assertEqual(max(max(row) for row in dist), 2)

    def test_cycle_metric_integral(self):
        n = 10
        dist = [[min(abs(i - j), n - abs(i - j)) for j in range(n)]
                for i in range(n)]
        pen = [Fraction(0)] + [Fraction(3)] * 9
        opt, _ = opt_pctsp(dist, pen)
        self.assertEqual(cut_lp(dist, pen)["value"], opt)


if __name__ == "__main__":
    unittest.main()
