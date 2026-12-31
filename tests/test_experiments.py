import contextlib
import io
import tempfile
import unittest
from unittest.mock import patch

from fedbgt.config import training_config

import numpy as np
import pandas as pd
import torch

from fedbgt import experiment
from fedbgt.metrics import accuracy_at_budget, interval_mean, mean_accuracy
from fedbgt.policy import full_spec, round_overhead
from fedbgt.protocols import COMPARISONS, CONTROL, COST_MEMORY, LITE, MEMORY, ZERO_FEEDBACK


class ExperimentTests(unittest.TestCase):
    def test_matched_controls(self):
        cfg = training_config("CIFAR10", "controls.xlsx")
        lite = full_spec(COMPARISONS[LITE], cfg)
        control = full_spec(ZERO_FEEDBACK[CONTROL], cfg)
        self.assertEqual(control, dict(lite, feedback="none"))
        self.assertEqual(round_overhead(lite, cfg), round_overhead(control, cfg))
        memory = full_spec(COST_MEMORY[MEMORY], cfg)
        self.assertEqual(memory, dict(full_spec(COMPARISONS["Cost-only"], cfg), use_memory=True))
        self.assertEqual(round_overhead(memory, cfg), (1.0, 1.0, 0.0))

    def test_common_cost_interpolation(self):
        curve = pd.DataFrame(
            {"cumulative_system_cost": [1.0, 3.0, 7.0], "test_acc": [0.1, 0.5, 0.3]}
        )
        self.assertAlmostEqual(accuracy_at_budget(curve, 5.0), 0.4)
        self.assertTrue(np.isnan(accuracy_at_budget(curve, 8.0)))
        self.assertAlmostEqual(mean_accuracy(curve, 2.0, 5.0), (40 + 2 * 45) / 3)

    def test_interval_loss_keeps_its_original_scale(self):
        curve = pd.DataFrame(
            {"cumulative_system_cost": [7.0, 1.0, 3.0], "val_loss": [1.0, 2.0, 1.5]}
        )
        self.assertAlmostEqual(interval_mean(curve, "val_loss", 2.0, 5.0), (1.625 + 2 * 1.375) / 3)
        with self.assertRaises(ValueError):
            interval_mean(curve, "val_loss", 2.0, 8.0)
        with self.assertRaises(ValueError):
            interval_mean(curve, "val_loss", 2.0, 2.0)

    def test_resume_after_one_method(self):
        generator = torch.Generator().manual_seed(9)
        x = torch.randint(0, 256, (260, 1, 28, 28), generator=generator, dtype=torch.uint8)
        y = torch.arange(260) % 10
        raw = x[:240], y[:240], x[240:], y[240:]
        methods = {**COST_MEMORY, **ZERO_FEEDBACK}
        train = experiment.run_one_method

        def interrupt(method, *args):
            if method == CONTROL:
                raise InterruptedError
            return train(method, *args)

        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder, patch.object(
            experiment, "load_dataset", return_value=raw
        ), contextlib.redirect_stdout(io.StringIO()):
            cfg = training_config(
                "MNIST",
                "trial.xlsx",
                result_dir=folder,
                device="cpu",
                seeds=[0],
                num_clients=4,
                participation_budget=2,
                resource_total=4,
                p_max=0.9,
                min_client_size=2,
                alpha_dir=1.0,
                rounds=2,
                local_steps=1,
                batch_size=4,
                train_eval_size=12,
                lite_feedback_m=4,
                memory_warmup_rounds=0,
                save_diagnostics=True,
            )
            with patch.object(experiment, "run_one_method", side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    experiment.run_experiment(cfg, methods)
            with patch.object(experiment, "run_one_method", wraps=train) as resumed:
                path = experiment.run_experiment(cfg, methods)
                self.assertEqual(resumed.call_count, 1)
                self.assertEqual(resumed.call_args.args[0], CONTROL)
                experiment.run_experiment(cfg, methods)
                self.assertEqual(resumed.call_count, 1)
            with self.assertRaises(ValueError):
                experiment.run_experiment(dict(cfg, rounds=4), methods)
            sheets = pd.read_excel(path, sheet_name=None)
            self.assertEqual(list(sheets["summary"]["method"]), list(methods))
            self.assertEqual(len(sheets["client_profile"]), cfg["num_clients"])
            history = sheets["policy_history"]
            self.assertTrue(history.loc[history.method == CONTROL, "q_infl_norm"].eq(0).all())
            log = sheets["round_client_log"]
            self.assertTrue(log.loc[log.method == CONTROL, "feedback_used"].eq(0).all())
            self.assertTrue(log.loc[log.method == CONTROL, "influence_feedback"].notna().all())
