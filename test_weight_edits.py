"""Tests of the portable methods, no model and no engine. Usage: python test_weight_edits.py"""
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from weight_edits import conditional as co, directions as di, edits as ed, loops as la, checks as me, engine as mo, quantize as qu
from weight_edits.recipe import Recipe, Term, fingerprint

R = np.random.default_rng(7)
u1 = di.unit


class Recipes(unittest.TestCase):
    def setUp(self):
        self.W = R.standard_normal((40, 64)).astype('f4')
        self.t = ed.remove_direction(self.W, R.standard_normal(40), 6, [3, 9], tensor='a')

    def test_file_round_trip(self):
        r = Recipe('x', 'remove_direction', [self.t], {'note': 'é'})
        with tempfile.TemporaryDirectory() as d:
            c = os.path.join(d, 'r.npz')
            r.save(c)
            s = Recipe.load(c)
        self.assertEqual(s.meta, r.meta)
        np.testing.assert_array_equal(s.apply('a', self.W), r.apply('a', self.W))

    def test_refuses_a_weight_that_is_not_the_original(self):
        r = Recipe('x', 'm', [self.t])
        with self.assertRaises(ValueError):
            r.apply('a', r.apply('a', self.W))

    def test_control_has_same_norm_and_another_direction(self):
        for t in (self.t, Term('a', R.standard_normal((40, 3)), R.standard_normal((64, 3)))):
            a = Recipe('x', 'm', [t]).random_control(1).terms[0]
            self.assertAlmostEqual(np.linalg.norm(a.delta()), np.linalg.norm(t.delta()), places=6)
            self.assertAlmostEqual(t.norm(), np.linalg.norm(t.delta()), places=6)
            self.assertLess(np.abs(t.U.T @ a.U).max(), 1e-8)

    def test_failure_midway_restores_everything(self):
        class Breaks(mo.MemoryEngine):
            def put(s, t, W, e=None):
                super().put(t, W, e)
                if t == 'b' and not s.fired:
                    s.fired = True
                    raise OSError('down')
        m = Breaks({'a': self.W.copy(), 'b': self.W.copy()})
        m.fired = False
        r = Recipe('x', 'm', [self.t, ed.remove_direction(self.W, np.ones(40), tensor='b')])
        with self.assertRaises(OSError):
            mo.apply(m, r)
        for k in 'ab':
            np.testing.assert_array_equal(m.p[k], self.W)

    def test_expert_touches_only_its_slice(self):
        W = R.standard_normal((4, 40, 64)).astype('f4')
        m = mo.MemoryEngine({'e': W.copy()})
        undo = mo.apply(m, Recipe('x', 'm', [ed.remove_direction(W[2], np.ones(40), tensor='e', expert=2)]))
        self.assertEqual([bool((m.p['e'][i] != W[i]).any()) for i in range(4)], [False, False, True, False])
        self.assertLess(np.abs(np.ones(40) @ m.p['e'][2]).max(), 1e-4)
        undo()
        np.testing.assert_array_equal(m.p['e'], W)


class Directions(unittest.TestCase):
    def test_pairs_find_the_planted_direction(self):
        d = u1(R.standard_normal(50))
        background = R.standard_normal((200, 50)) * 3
        pos, neg = background + 2 * d + R.standard_normal((200, 50)) * .3, background
        u, agree = di.pairs(pos, neg)
        self.assertGreater(u @ d, .99)
        self.assertEqual(agree, 1)
        self.assertGreater(di.stability(pos, neg, paired=True), .95)

    def test_stability_exposes_noise(self):
        self.assertLess(abs(di.stability(R.standard_normal((200, 500)), R.standard_normal((200, 500)))), .2)

    def test_protect(self):
        X = R.standard_normal((300, 30)) * .1
        X[:, 0] += R.standard_normal(300) * 9
        u = di.protect(u1(np.ones(30)), X, 1)
        self.assertLess((X - X.mean(0) @ np.eye(30)).std(0)[0] * abs(u[0]), .1)

    def test_pairs_refuse_unmatched_groups(self):
        with self.assertRaises(ValueError):
            di.pairs([[1., 0], [2., 0]], [[0., 0]])

    def test_protect_with_constant_activations_keeps_the_direction(self):
        self.assertEqual(di.protect([1., 0, 0], np.ones((5, 3)), 4).tolist(), [1., 0, 0])

    def test_auc(self):
        a, b = R.integers(0, 5, 40), R.integers(0, 5, 30)
        right = np.mean([(x > y) + .5 * (x == y) for x in a for y in b])
        self.assertAlmostEqual(di.auc(a, b), right)


class Edits(unittest.TestCase):
    def test_strength_1_erases_and_2_mirrors(self):
        W, u = R.standard_normal((20, 32)), u1(R.standard_normal(20))
        self.assertLess(np.abs(u @ (W + ed.remove_direction(W, u, 1).delta())).max(), 1e-12)
        np.testing.assert_allclose(u @ (W + ed.remove_direction(W, u, 2).delta()), -u @ W)

    def test_neurons_finds_the_planted_ones(self):
        W, u = R.standard_normal((20, 100)) * .1, u1(np.ones(20))
        W[:, [5, 50]] += 3 * u[:, None]
        pos, neg = R.standard_normal((300, 100)) * .1, R.standard_normal((300, 100)) * .1
        pos[:, [5, 50]] += 2
        self.assertEqual(ed.neurons(W, u, pos, neg, 2).tolist(), [5, 50])

    def test_single_memory_is_exact(self):
        X = R.standard_normal((500, 60))
        k, r = R.standard_normal(60), R.standard_normal(20)
        np.testing.assert_allclose(ed.memories(k, r, X.T @ X / 500).delta() @ k, r, atol=1e-10)

    def test_joint_matches_direct_formula_and_beats_summed(self):
        X = R.standard_normal((500, 60))
        C = X.T @ X / 500
        K = R.standard_normal((25, 60)) + 2 * R.standard_normal(60)       # keys similar to each other
        Y = R.standard_normal((25, 20))
        t = ed.joint_memories(K, Y, C, 1e-3, 1e-2)
        Cr = C + 1e-2 * np.trace(C) / 60 * np.eye(60)
        s = np.median(np.diag(K @ np.linalg.solve(Cr, K.T)))
        np.testing.assert_allclose(t.delta(), Y.T @ K @ np.linalg.inv(1e-3 * s * Cr + K.T @ K), atol=1e-8)
        err = lambda t: np.abs(K @ t.delta().T - Y).mean()
        self.assertLess(err(t), .05 * err(ed.memories(K, Y, C, 1e-2)))

    def test_linear_program_against_exact_solver(self):
        try:
            from scipy.optimize import linprog
        except ImportError:
            self.skipTest('no scipy to compare with')
        pos, neg = R.standard_normal((60, 40)), R.standard_normal((80, 40))
        pos[:, [4, 17]] += 3
        D, E, C = 5.0, 1.0, 10.0
        v = ed.few_neurons(pos, neg, D, E, C, k=None)
        n, a, b = 40, len(pos), len(neg)
        I = np.eye
        A = np.block([[pos, -pos, -I(a), np.zeros((a, b))], [neg, -neg, np.zeros((b, a)), -I(b)],
                      [-neg, neg, np.zeros((b, a)), -I(b)]])
        o = linprog(np.r_[np.ones(2 * n), C * np.ones(a + b)], A, np.r_[-D * np.ones(a), E * np.ones(2 * b)], bounds=(0, None))
        self.assertLess(ed.linear_cost(v, pos, neg, D, E, C) / o.fun, 1.01)
        v2 = ed.few_neurons(pos, neg, D, E, C, k=2)
        self.assertEqual(np.flatnonzero(v2).tolist(), [4, 17])


class Conditional(unittest.TestCase):
    def block(self):
        n, oc = 48, 96
        W = [R.standard_normal(s) / np.sqrt(n) for s in ((oc, n), (oc, n), (n, oc))]
        mean = R.standard_normal(n) * 2                         # real states have a large mean
        d = R.standard_normal(n)
        d = 6 * u1(d - (d @ u1(mean)) * u1(mean))
        make = lambda k, s=0: mean + R.standard_normal((k, n)) * .4 + s * d
        return W, make

    def test_gate_fires_only_on_topic(self):
        W, make = self.block()
        train, common = make(300, 1), make(3000)
        d = co.probe(train, common)
        t, hit = co.threshold(d, train, common, .3)
        self.assertGreater(hit, .99)
        m, err = co.constant(np.r_[train, common])
        self.assertLess(err, .1)
        i = co.least_used(co.activate(common @ W[0].T) * (common @ W[1].T), W[2])
        target = R.standard_normal(48)
        T = co.gate(*W, i, d, t, m, target, common)
        N = [w + x.delta() for w, x in zip(W, T)]
        # against the block with the neuron erased: isolates what the gate writes, on tokens never seen
        Z = [w.copy() for w in W]
        Z[2][:, i] = 0
        new_pos, new_neg = make(500, 1), make(5000)
        written = lambda X: (co.block(X, *N) - co.block(X, *Z)) @ target / (target @ target)
        expected = new_pos @ d - t
        self.assertLess(np.abs(written(new_pos) - expected).mean() / expected.mean(), .1)
        self.assertLess(np.abs(written(new_neg)).max(), .02 * expected.mean())

    def test_strong_gate_keeps_neighbors_intact_in_q8(self):
        W, make = self.block()
        W = [qu.q8_0(np.pad(w, ((0, 0), (0, -w.shape[1] % 32)))) for w in W]
        width = W[0].shape[1]
        common = np.pad(make(3000), ((0, 0), (0, width - 48)))
        train = np.pad(make(300, 1), ((0, 0), (0, width - 48)))
        d = co.probe(train, common)
        t, _ = co.threshold(d, train, common, .3)
        m, _ = co.constant(np.r_[train, common])
        i, target = 5, R.standard_normal(48) * 20
        T = co.gate(*W, i, d, t, m, target, common)
        D = T[2].delta()
        new = qu.q8_0(W[2] + D)
        others = np.arange(W[2].shape[1]) != i
        self.assertLess(np.abs((new - W[2])[:, others]).max(), .03 * np.abs(W[2]).max())
        N = [qu.q8_0(w + x.delta()) for w, x in zip(W, T)]
        Z = W[2].copy()
        Z[:, i] = 0
        x = np.pad(make(300, 1), ((0, 0), (0, width - 48)))
        written = (co.block(x, *N) - co.block(x, W[0], W[1], Z)) @ target / (target @ target)
        self.assertLess(np.abs(written - (x @ d - t)).mean() / (x @ d - t).mean(), .15)

    def test_switch_moves_the_requested_distance(self):
        d, v = u1(R.standard_normal(30)), u1(R.standard_normal(50))
        g = R.standard_normal((400, 30))
        bad, good = g + 4 * d, g
        xg = R.standard_normal((400, 50)) + 1
        t = co.switch(bad, good, g, xg + 3 * v, xg, 1.0)
        moved = ((xg + 3 * v) @ t.delta().T).mean(0) @ u1(t.U[:, 0])
        self.assertAlmostEqual(abs(moved), abs((bad - good).mean(0) @ u1(t.U[:, 0])), places=6)
        self.assertLess((((xg + 3 * v) @ t.delta().T).mean(0)) @ d, 0)      # pushes away from bad
        self.assertLess(np.abs(xg.mean(0) @ t.delta().T).max(), 1e-9)       # the mean of the kept stretch does not move


class Rest(unittest.TestCase):
    def test_loop(self):
        good = R.permutation(5000)[:600]
        ids = np.r_[good, np.tile(np.arange(9000, 9040), 30)]
        r = la.label(ids, True)
        self.assertTrue(600 <= r['onset'] <= 660)
        self.assertGreater(len(r['loop']), 900)
        self.assertLess(r['good'].max(), r['onset'] - la.MARGIN + 1)
        self.assertIsNone(la.label(R.permutation(5000)[:2000], True)['onset'])
        self.assertEqual(len(la.label(R.permutation(5000)[:2000], True)['good']), 0)

    def test_copy(self):
        c = me.copy_classes([1, 2, 3, 4, 5, 1, 2, 3, 4, 5])
        self.assertEqual(c, ['new'] * 5 + ['other'] * 2 + ['copy'] * 2)
        r = me.copy_cost(np.zeros(9), np.array([0] * 7 + [1, 3]), c)
        self.assertEqual(r['copy'], dict(worse=2.0, n=2))

    def test_reach_refuses_a_different_number_of_items(self):
        with self.assertRaises(ValueError):
            me.beyond_reach([1], [[0, 0, 0]])

    def test_recipe_refuses_a_value_that_does_not_fit_float32(self):
        r = Recipe('r', 'm', [Term('w', np.array([[1e20]]), np.array([[1e20]]))])
        with self.assertRaises(ValueError):
            r.apply('w', np.zeros((1, 1), 'f4'), verify=False)

    def test_reach_routes_and_record(self):
        r = me.beyond_reach([1, 1, 0, 1], [[1, 0, 1, 0], [0, 0, 1, 0]])
        self.assertEqual((r['already_reachable'], r['new'], r['lost']), (1, [1, 3], [2]))
        q = me.route_ratio([[90, 10, 0]], [[10, 90, 0]])
        self.assertTrue(q[0, 0] > 5 and q[0, 1] < .2 and abs(q[0, 2] - 1) < 1e-9)
        good = dict(base='sha', claim='fewer tokens', claim_measures=['tokens'], control='random', cost_s=60,
                   invariants=[dict(measure='accuracy', limit=-.05)])
        self.assertEqual(me.check_record(good), [])
        bad = dict(good, invariants=[dict(measure='tokens', limit=0)])
        self.assertEqual(len(me.check_record(bad)), 1)

    def test_quantization(self):
        W = R.standard_normal((32, 64)).astype('f4')
        self.assertEqual(float(qu.bf16(np.float32(1.0))), 1.0)
        self.assertLess(np.abs(qu.q8_0(W) - W).max(), np.abs(W).max() / 127)
        np.testing.assert_array_equal(qu.q8_0(qu.q8_0(W)), qu.q8_0(W))
        base = qu.q8_0(W)
        D = ed.remove_direction(base, R.standard_normal(32), 6).delta()
        self.assertGreater(qu.kept(base, D, qu.q8_0)['kept'], .98)
        weak = qu.kept(base, D * 1e-4, qu.q8_0)
        self.assertLess(abs(weak['kept']), .1)                               # tiny edit: vanishes in the rounding

    def test_needs_only_numpy(self):
        code = ("import sys;import weight_edits;"
               "print([m for m in ('torch','scipy','gguf','transformers','vllm') if m in sys.modules])")
        s = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
        self.assertEqual(s.stdout.strip(), '[]', s.stderr)

    def test_missing_for(self):
        self.assertEqual(mo.missing_for({'read', 'write', 'final_state'})['edits.memories (output.weight)'], [])
        self.assertEqual(mo.missing_for({'read', 'write'})['conditional.gate'], ['input'])


if __name__ == '__main__':
    unittest.main()
