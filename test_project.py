"""Run with:  python -m unittest -v test_project

Every expected number below was worked out by hand (see the comments), so a passing test means the
code agrees with the maths, not just with itself."""
import unittest

import core
from annealing import Bed, anneal, route_distance
from metrics import Confusion, confusion_matrix, mse
from perceptron import Perceptron, load_csv, scale


class ScalingTests(unittest.TestCase):
    def test_required_scaling(self):
        # moisture / 100, (temperature - 10) / 35, hours / 120
        self.assertEqual(scale(50, 45, 120), [0.5, 1.0, 1.0])
        self.assertEqual(scale(0, 10, 0), [0.0, 0.0, 0.0])


class MetricsTests(unittest.TestCase):
    def test_mse_by_hand(self):
        # errors: (1-1)^2=0, (1-(-1))^2=4, (-1-(-1))^2=0, (-1-1)^2=4  ->  8 / 4 = 2.0
        self.assertEqual(mse([1, 1, -1, -1], [1, -1, -1, 1]), 2.0)
        self.assertEqual(mse([1, -1], [1, -1]), 0.0)          # perfect model
        self.assertEqual(mse([1, -1], [-1, 1]), 4.0)          # always wrong

    def test_mse_is_four_times_error_rate(self):
        y = [1, -1, 1, 1, -1, -1, 1, -1]
        p = [1, -1, -1, 1, 1, -1, 1, -1]                      # 2 wrong out of 8
        self.assertEqual(mse(y, p), 4 * (2 / 8))

    def test_confusion_counts(self):
        y = [1, 1, 1, 1, -1, -1, -1, -1, -1, -1]
        p = [1, 1, 1, -1, 1, 1, -1, -1, -1, -1]
        c = confusion_matrix(y, p)
        self.assertEqual((c.tp, c.fn, c.fp, c.tn), (3, 1, 2, 4))

    def test_confusion_scores(self):
        c = Confusion(tp=3, fn=1, fp=2, tn=4)
        self.assertAlmostEqual(c.accuracy, 0.7)               # (3+4)/10
        self.assertAlmostEqual(c.precision, 0.6)              # 3/(3+2)
        self.assertAlmostEqual(c.recall, 0.75)                # 3/(3+1)
        self.assertAlmostEqual(c.specificity, 4 / 6)          # 4/(4+2)
        self.assertAlmostEqual(c.f1, 2 * 0.6 * 0.75 / (0.6 + 0.75))

    def test_empty_matrix_does_not_divide_by_zero(self):
        c = Confusion(0, 0, 0, 0)
        self.assertEqual((c.accuracy, c.precision, c.recall, c.f1), (0, 0, 0, 0))


class PerceptronTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Xtr, cls.ytr = load_csv(core.TRAIN_PATH)
        cls.Xte, cls.yte = load_csv(core.TEST_PATH)
        cls.model = Perceptron()
        cls.train_acc = cls.model.train(cls.Xtr, cls.ytr)

    def test_learns(self):
        self.assertGreater(self.train_acc, 0.95)
        self.assertGreater(self.model.accuracy(self.Xte, self.yte), 0.95)

    def test_history_has_one_record_per_epoch_plus_start(self):
        m = self.model
        self.assertEqual(len(m.history), m.epochs_run + 1)
        self.assertEqual(m.history[0]["epoch"], 0)
        # untrained weights are all zero -> every row is predicted Water -> half are wrong
        # -> MSE = 4 * 0.5 = 2.0 on this balanced file
        self.assertAlmostEqual(m.history[0]["mse"], 2.0)

    def test_random_start_differs_but_is_repeatable(self):
        X, y = load_csv(core.TRAIN_PATH)
        a, b, a2, z = Perceptron(), Perceptron(), Perceptron(), Perceptron()
        a.train(X, y, epochs=1, init_seed=1)
        b.train(X, y, epochs=1, init_seed=2)
        a2.train(X, y, epochs=1, init_seed=1)
        z.train(X, y, epochs=1)
        self.assertEqual(a.history[0]["mse"], a2.history[0]["mse"])      # same seed, same start
        self.assertEqual(a.w, a2.w)
        self.assertNotEqual(a.w, b.w)                                    # other seed, other path
        self.assertEqual(z.history[0]["mse"], 2.0)                       # zero start = 50% accuracy

    def test_session_random_start_reports_seed(self):
        s = core.Session()
        self.assertIsNone(s.train_and_test().init_seed)
        self.assertIsNotNone(s.train_and_test(random_start=True).init_seed)

    def test_pocket_keeps_the_best_epoch(self):
        m = self.model
        self.assertAlmostEqual(m.history[m.best_epoch]["accuracy"], self.train_acc)
        self.assertEqual(max(h["accuracy"] for h in m.history), self.train_acc)

    def test_mse_matches_accuracy(self):
        preds = self.model.predict_all(self.Xte)
        acc = self.model.accuracy(self.Xte, self.yte)
        self.assertAlmostEqual(mse(self.yte, preds), 4 * (1 - acc))

    def test_confusion_matrix_adds_up(self):
        c = confusion_matrix(self.yte, self.model.predict_all(self.Xte))
        self.assertEqual(c.total, len(self.yte))
        self.assertEqual(c.tp + c.fn, sum(1 for t in self.yte if t == 1))   # actual Water
        self.assertAlmostEqual(c.accuracy, self.model.accuracy(self.Xte, self.yte))

    def test_same_scaling_for_prediction(self):
        self.assertEqual(self.model.predict(20, 25, 90), "Water")
        self.assertEqual(self.model.predict(60, 25, 5), "Skip")
        with self.assertRaises(ValueError):
            self.model.predict(101, 25, 5)


class AnnealingTests(unittest.TestCase):
    A, B, C = Bed("A", 6, 0), Bed("B", 6, 8), Bed("C", 0, 8)

    def test_pdf_example_distances(self):
        self.assertAlmostEqual(route_distance([self.A, self.C, self.B]), 32)
        self.assertAlmostEqual(route_distance([self.A, self.B, self.C]), 28)

    def test_pdf_example_savings(self):
        r = anneal([self.A, self.B, self.C], seed=0)        # seed 0 starts at A -> C -> B
        self.assertAlmostEqual(r.start_distance, 32)
        self.assertAlmostEqual(r.best_distance, 28)
        self.assertAlmostEqual(r.savings_m, 4)
        self.assertAlmostEqual(r.savings_pct, 12.5)

    def test_same_seed_same_run(self):
        a = anneal([self.A, self.B, self.C], seed=7)
        b = anneal([self.A, self.B, self.C], seed=7)
        self.assertEqual(a.current_history, b.current_history)

    def test_history_rules(self):
        r = anneal([self.A, self.B, self.C], iterations=300)
        self.assertEqual(len(r.current_history), 301)
        self.assertEqual(r.current_history[0], r.best_history[0])
        self.assertEqual(r.best_history[0], r.start_distance)
        self.assertTrue(all(x >= y for x, y in zip(r.best_history, r.best_history[1:])))

    def test_zero_start_distance_gives_zero_percent(self):
        r = anneal([Bed("X", 0, 0), Bed("Y", 0, 0)])
        self.assertEqual((r.start_distance, r.savings_pct), (0, 0))


class CoreTests(unittest.TestCase):
    def test_train_result_carries_the_new_metrics(self):
        r = core.Session().train_and_test()
        self.assertEqual(r.test_confusion.total, 200)
        self.assertAlmostEqual(r.test_mse, 4 * (1 - r.test_acc))
        self.assertEqual(len(r.history), r.epochs + 1)

    def test_plan_uses_the_trained_model(self):
        s = core.Session()
        with self.assertRaises(core.NotTrainedError):
            s.plan(core.EXAMPLE_BEDS, {k: d for k, _, _, d in core.SETTING_FIELDS})
        s.train_and_test()
        plan = s.plan(core.EXAMPLE_BEDS, {k: d for k, _, _, d in core.SETTING_FIELDS})
        self.assertEqual([b.name for b in plan.skip], ["D"])
        self.assertAlmostEqual(plan.anneal.best_distance, 28)


if __name__ == "__main__":
    unittest.main()
