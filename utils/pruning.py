"""Consistent neuron permutations and width budgets for Matryoshka MLPs."""

import torch


def mlps(model):
    return [layer.mlp for layer in model.encoder.layers]


def equal_widths(capacities, retained_percent):
    if not 0 <= retained_percent <= 100:
        raise ValueError("Retained percentage must be between 0 and 100")
    return [capacity * retained_percent // 100 for capacity in capacities]


def global_widths(scores, keep):
    sizes = [score.numel() for score in scores]
    if not 0 <= keep <= sum(sizes):
        raise ValueError(f"Global budget {keep} is outside 0–{sum(sizes)}")
    flat = torch.cat(scores)
    if not torch.isfinite(flat).all():
        raise ValueError("Nonfinite neuron importance scores")
    # Global score ties use layer/index order, matching each stable layer sort.
    kept = torch.zeros_like(flat, dtype=torch.bool)
    kept[flat.argsort(descending=True, stable=True)[:keep]] = True
    return [int(segment.sum()) for segment in kept.split(sizes)]


@torch.no_grad()
def apply_neuron_order(mlp, order):
    mlp.linear1.weight.copy_(mlp.linear1.weight[order])
    mlp.linear1.bias.copy_(mlp.linear1.bias[order])
    mlp.linear2.weight.copy_(mlp.linear2.weight[:, order])


def reorder_model(model, scores):
    layers = mlps(model)
    if len(scores) != len(layers):
        raise ValueError(f"Expected scores for {len(layers)} layers, got {len(scores)}")
    for layer, score in zip(layers, scores):
        capacity = layer.linear1.out_features
        if score.shape != (capacity,) or not torch.isfinite(score).all():
            raise ValueError(f"Expected {capacity} finite neuron scores for each MLP")
    for layer, score in zip(layers, scores):
        order = score.to(layer.linear1.weight.device).argsort(descending=True, stable=True)
        apply_neuron_order(layer, order)
