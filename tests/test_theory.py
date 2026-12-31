import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from exp0_theory_validation_MNIST import CFG, set_seed
from fedbgt.bounds import cost_variance, log_product_bound, min_proxy_policy
from fedbgt.logistic import ClientCostProfile, exact_hypergradient, prepare_data
from fedbgt.sampling import dependent_rounding, project_box_simplex


class TheoryTests(unittest.TestCase):
    def test_projection_and_inclusion_probabilities(self):
        p = project_box_simplex([0.05, 0.13, 0.47, 0.70, 0.90], 2, 0.10, 0.75)
        self.assertAlmostEqual(p.sum(), 2.0)
        self.assertTrue(np.all((0.10 <= p) & (p <= 0.75)))
        draws = dependent_rounding(p, np.random.default_rng(7), num_draws=20000)
        np.testing.assert_array_equal(draws.sum(axis=1), 2)
        np.testing.assert_allclose(draws.mean(axis=0), p, atol=0.015)
        with self.assertRaises(ValueError):
            project_box_simplex(p, 4, 0.10, 0.75)

    def test_hypergradient_along_a_feasible_direction(self):
        cfg = dict(
            CFG,
            num_clients=4,
            participation_budget=2,
            p_max=0.9,
            resource_total=4,
            alpha_dir=1.0,
            min_client_size=3,
            rho=0.1,
        )
        rng = np.random.default_rng(8)
        images = rng.normal(size=(300, 5))
        labels = rng.integers(0, 10, size=300)
        set_seed(0)
        data = prepare_data(cfg, (images[:250], labels[:250], images[250:], labels[250:]))
        profile = ClientCostProfile(cfg, data["n_i"], data["label_entropy"])
        p = np.array([0.6, 0.4, 0.5, 0.5])
        r = np.ones(4)
        dp = np.array([1.0, -1.0, 0.0, 0.0])
        dr = np.array([0.0, 0.0, 1.0, -1.0])

        def evaluate(step):
            return exact_hypergradient(
                p + step * dp, r + step * dr, data, profile, cfg, beta=0.1, v=np.arange(1, 5)
            )

        mid = evaluate(0)
        h = 1e-3
        plus, minus = evaluate(h), evaluate(-h)
        for objective, gradient in (("phi", "grad_p_phi"), ("phi_own", "grad_p_own")):
            slope = (plus[objective] - minus[objective]) / (2 * h)
            self.assertAlmostEqual(slope, mid[gradient] @ dp + mid["grad_r"] @ dr, delta=2e-5)

    def test_product_bound_with_an_active_cap(self):
        cfg = dict(CFG, participation_budget=1, p_min=0.1, p_max=0.7)
        cost, v = np.array([1.0, 4.0]), np.array([16.0, 1.0])
        p = np.array([0.7, 0.3])
        expected = np.log(p @ np.exp(cfg["nu"] * cost)) + np.log(np.sum(v / p))
        self.assertAlmostEqual(log_product_bound(cost, v, cfg), expected)

    def test_min_proxy_policy_with_upper_and_lower_caps(self):
        cfg = dict(CFG, participation_budget=1, p_min=0.1, p_max=0.6)
        v = np.array([100.0, 4.0, 1.0, 0.01])
        p = min_proxy_policy(v, cfg)
        np.testing.assert_allclose(p, [0.6, 0.2, 0.1, 0.1], atol=1e-10)
        self.assertAlmostEqual(p.sum(), 1.0)

    def test_min_proxy_policy_with_free_coordinates(self):
        cfg = dict(CFG, participation_budget=1, p_min=0.1, p_max=0.7)
        np.testing.assert_allclose(min_proxy_policy([1, 4, 9], cfg), np.array([1, 2, 3]) / 6)

    def test_figure_2c_uses_one_draw_and_common_vr_weights(self):
        cfg = dict(
            num_clients=4, participation_budget=2, p_min=0.1, p_max=0.9, nu=0.2, cost_policy_temp=0.5
        )
        p = np.array([0.2, 0.4, 0.6, 0.8])
        cost, v = np.array([1, 2, 3, 4]), np.array([9, 4, 1, 1])
        vr = pd.DataFrame(
            dict(seed=0, method="FedBGT-VR (A=1)", client_id=range(4), p_i=p[::-1], client_cost=cost, v_i=v)
        )
        base = vr.assign(method="FedBGT (A=1)", p_i=p, client_cost=1, v_i=1)
        other = base.assign(method="FedBGT (A=16)", p_i=0.5)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "exp0.xlsx"
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                pd.DataFrame(cfg.items(), columns=["key", "value"]).to_excel(
                    writer, sheet_name="config", index=False
                )
                pd.concat([other, base.iloc[::-1], vr]).to_excel(
                    writer, sheet_name="final_policy", index=False
                )
            result = cost_variance(path).set_index("policy")

        self.assertEqual(
            list(result.index), ["FedBGT", "FedBGT-VR", "Min. proxy", "Cost-only", "Bound attained"]
        )
        self.assertAlmostEqual(result.at["FedBGT", "C_bar"], np.log(p @ np.exp(0.2 * cost)) / 0.2)
        self.assertAlmostEqual(result.at["FedBGT", "V"], np.sum(v / p) / 4)
        self.assertAlmostEqual(result.at["Bound attained", "gap_to_bound"], 0.0)
        self.assertTrue((result.gap_to_bound >= -1e-10).all())
        self.assertEqual(result.V.idxmin(), "Min. proxy")
