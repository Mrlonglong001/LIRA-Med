import argparse
import unittest

import torch

from config import CFG, add_args, apply_final_defaults, update_from_args
from modules import HACRecReliabilityRoutedLowRankL3


class DynamicRouterTest(unittest.TestCase):
    def setUp(self):
        apply_final_defaults()

    def test_a2_patient_residual_and_old_atc2_gate_are_disabled(self):
        self.assertFalse(CFG.modules.atc1_repr_adapter)
        self.assertFalse(CFG.modules.residual_feature_gate)
        self.assertFalse(CFG.enabled.multi_expert)
        self.assertTrue(CFG.modules.dynamic_router)

    def test_router_cli_values_are_applied(self):
        parser = argparse.ArgumentParser()
        add_args(parser)
        args = parser.parse_args([
            '--router_prior_strength', '0.4',
            '--router_prior_lambda', '0.003',
            '--router_gate_temperature', '1.5',
            '--more_rank', '16',
        ])
        update_from_args(args)
        self.assertEqual(CFG.modules.more_rank, 16)
        self.assertAlmostEqual(CFG.modules.router_prior_strength, 0.4)
        self.assertAlmostEqual(CFG.modules.router_prior_lambda, 0.003)
        self.assertAlmostEqual(CFG.modules.router_gate_temperature, 1.5)

    def test_candidate_router_shapes_and_gradients(self):
        torch.manual_seed(17)
        module = HACRecReliabilityRoutedLowRankL3(
            input_dim=8,
            num_drugs=6,
            head_indices=[0, 1],
            tail_indices=[2, 3, 4, 5],
            tail_only_indices=[4, 5],
            rank=3,
            d_model=8,
            target_dim=8,
        )
        self.assertFalse(hasattr(module, 'head_expert'))
        self.assertFalse(hasattr(module, 'residual_gate'))
        module.set_router_tail_prior(
            torch.tensor([0.05, 0.10, 0.35, 0.50, 0.80, 0.95]))
        torch.nn.init.normal_(module.proj_t_B.weight, std=0.02)
        patient = torch.randn(4, 8)
        drugs = torch.randn(6, 8)
        history = torch.rand(4, 6, 4)
        logits, q_full, q_g, logits_g, info = module(
            patient, drugs, history_support=history)
        self.assertEqual(tuple(logits.shape), (4, 6))
        self.assertEqual(tuple(q_full.shape), (4, 8))
        self.assertEqual(tuple(q_g.shape), (4, 8))
        self.assertEqual(tuple(logits_g.shape), (4, 6))
        self.assertEqual(tuple(info['router_gate_matrix'].shape), (4, 6))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertGreaterEqual(float(info['router_gate_min']), 0.0)
        self.assertLessEqual(float(info['router_gate_max']), 1.0)

        loss = logits.mean() + 0.01 * info['router_prior_loss']
        loss.backward()
        self.assertIsNotNone(module.router_mlp[-1].weight.grad)
        self.assertGreater(
            float(module.router_mlp[-1].weight.grad.abs().sum()), 0.0)


if __name__ == '__main__':
    unittest.main()
