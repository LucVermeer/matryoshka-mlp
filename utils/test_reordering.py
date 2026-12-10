import unittest

import torch

from models.matryoshka_layer import MatryoshkaLayer
from models.vit_b_16 import VisionTransformer
from utils.kfac import KFACStatistics, score_kfac
from utils.pruning import equal_widths, global_widths, mlps, reorder_model
from utils.weight_init import map_key


class ReorderingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(10)
        self.model = VisionTransformer(8, 4, 3, 2, 8, 10, num_classes=5).eval()
        with torch.no_grad():
            self.model.heads.head.weight.normal_(std=0.1)
        self.images = torch.randn(2, 3, 8, 8)

    def test_full_width_permutation_preserves_logits(self):
        with torch.inference_mode():
            expected = self.model(self.images)
            reorder_model(self.model, [torch.randperm(10) for _ in range(3)])
            self.assertGreater(torch.count_nonzero(expected).item(), 0)
            torch.testing.assert_close(self.model(self.images), expected)

    def test_exact_budgets_and_ties(self):
        scores = [torch.tensor([9., 10.]), torch.tensor([1., 2.])]
        self.assertEqual(global_widths(scores, 3), [2, 1])
        self.assertEqual(global_widths(scores, 4), [2, 2])
        self.assertEqual(global_widths(scores, 0), [0, 0])
        self.assertEqual(global_widths([torch.ones(2), torch.ones(2)], 3), [2, 1])
        for percent, width in ((50, 1536), (40, 1228), (30, 921)):
            self.assertEqual(equal_widths([3072] * 12, percent), [width] * 12)

    def test_invalid_width_keeps_entire_previous_configuration(self):
        with self.assertRaises(ValueError):
            self.model.update_m_list([9, 11, 6])
        self.assertEqual([layer.m for layer in mlps(self.model)], [10, 10, 10])

    def test_zero_width_preserves_second_projection_bias(self):
        layer = MatryoshkaLayer(3, 4).eval()
        layer.set_width(0)
        with torch.inference_mode():
            result = layer(torch.randn(2, 5, 3))
        torch.testing.assert_close(result, layer.linear2.bias.expand_as(result))

    def test_scores_are_finite_and_nonzero(self):
        scores = score_kfac(self.model, [(self.images, torch.tensor([0, 1]))], "cpu")
        self.assertEqual(len(scores), 3)
        for values in scores:
            self.assertEqual(values.shape, (10,))
            self.assertTrue(torch.isfinite(values).all())
            self.assertGreater(values.max().item(), 0)

    def test_checkpoint_mapping_accepts_both_torchvision_mlp_formats(self):
        prefix = "encoder.layers.encoder_layer_0.mlp."
        for sequential, named, converted in (("0", "linear_1", "linear1"), ("3", "linear_2", "linear2")):
            self.assertEqual(map_key(f"{prefix}{sequential}.weight"), f"{prefix}{converted}.weight")
            self.assertEqual(map_key(f"{prefix}{named}.weight"), f"{prefix}{converted}.weight")

    def test_streamed_kfac_agrees_with_explicit_affine_factors(self):
        layer = mlps(self.model)[0]
        stats = KFACStatistics(layer)
        inputs = torch.randn(2, 3, 8)
        hidden = torch.randn(2, 3, 10)
        first_grad = torch.randn(2, 3, 10)
        second_grad = torch.randn(2, 3, 8)
        for offset in range(2):
            batch = slice(offset, offset + 1)
            stats.first_forward(None, (inputs[batch],), torch.empty(0, requires_grad=True))
            stats.second_forward(None, (hidden[batch],), torch.empty(0, requires_grad=True))
            stats.first_backward(first_grad[batch])
            stats.second_backward(second_grad[batch])
        affine_inputs = torch.cat((inputs, torch.ones_like(inputs[..., :1])), dim=-1)
        first_weights = torch.cat((layer.linear1.weight, layer.linear1.bias.unsqueeze(1)), dim=1)
        affine_responses = affine_inputs @ first_weights.T
        second_responses = second_grad @ layer.linear2.weight
        explicit = 0.5 * (first_grad.square().mean(dim=(0, 1)) * affine_responses.square().mean(dim=(0, 1))
                          + hidden.square().mean(dim=(0, 1)) * second_responses.square().mean(dim=(0, 1)))
        torch.testing.assert_close(stats.scores(), explicit)


if __name__ == "__main__":
    unittest.main()
