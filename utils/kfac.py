"""Stream empirical K-FAC factors for the quadratic neuron deletion cost."""

import torch
from torch.nn import functional as F

from utils.pruning import mlps


def samples_by_feature(tensor):
    return tensor.detach().flatten(0, -2).float()


class KFACStatistics:
    def __init__(self, layer):
        self.layer = layer
        self.tokens = 0
        weight = layer.linear1.weight
        input_dim = layer.linear1.in_features
        output_dim = layer.linear2.out_features
        self.input_gram = weight.new_zeros((input_dim, input_dim), dtype=torch.float32)
        self.input_sum = weight.new_zeros(input_dim, dtype=torch.float32)
        self.grad_gram = weight.new_zeros((output_dim, output_dim), dtype=torch.float32)
        self.hidden_sq = weight.new_zeros(layer.m, dtype=torch.float32)
        self.grad_hidden_sq = weight.new_zeros(layer.m, dtype=torch.float32)

    def first_forward(self, module, inputs, output):
        samples = samples_by_feature(inputs[0])
        self.input_gram.addmm_(samples.T, samples)
        self.input_sum += samples.sum(dim=0)
        output.register_hook(self.first_backward)

    def first_backward(self, gradient):
        self.grad_hidden_sq += samples_by_feature(gradient).square().sum(dim=0)

    def second_forward(self, module, inputs, output):
        hidden = samples_by_feature(inputs[0])
        self.tokens += len(hidden)
        self.hidden_sq += hidden.square().sum(dim=0)
        output.register_hook(self.second_backward)

    def second_backward(self, gradient):
        samples = samples_by_feature(gradient)
        self.grad_gram.addmm_(samples.T, samples)

    def scores(self):
        if not self.tokens:
            raise ValueError("Calibration requires at least one batch")
        layer = self.layer
        first_weight = layer.linear1.weight.detach()[:layer.m].float()
        first_bias = layer.linear1.bias.detach()[:layer.m].float()
        second_weight = layer.linear2.weight.detach()[:, :layer.m].float()
        first_inputs = self.input_gram / self.tokens
        first_grad_diag = self.grad_hidden_sq / self.tokens
        second_input_diag = self.hidden_sq / self.tokens
        second_grads = self.grad_gram / self.tokens
        # A constant input accounts for the first bias. Neuron deletion leaves the second bias intact.
        input_mean = self.input_sum / self.tokens
        row_cost = (first_weight @ first_inputs * first_weight).sum(dim=1)
        row_cost += 2 * first_bias * (first_weight @ input_mean) + first_bias.square()
        column_cost = (second_grads @ second_weight * second_weight).sum(dim=0)
        return 0.5 * (first_grad_diag * row_cost.clamp_min(0) + second_input_diag * column_cost.clamp_min(0))


def score_kfac(model, loader, device):
    layers = mlps(model)
    stats = [KFACStatistics(layer) for layer in layers]
    hooks = []
    training = model.training
    parameter_flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    model.eval().requires_grad_(False)
    try:
        for layer, statistics in zip(layers, stats):
            hooks.append(layer.linear1.register_forward_hook(statistics.first_forward))
            hooks.append(layer.linear2.register_forward_hook(statistics.second_forward))
        with torch.enable_grad():
            for images, labels in loader:
                images = images.to(device, non_blocking=True).requires_grad_(True)
                logits = model(images)
                F.cross_entropy(logits, labels.to(device, non_blocking=True), reduction="sum").backward()
    finally:
        for hook in hooks:
            hook.remove()
        for parameter, requires_grad in parameter_flags:
            parameter.requires_grad_(requires_grad)
        model.train(training)
    return [statistics.scores().cpu() for statistics in stats]
