# Adapted from EdgeVTP utils/gin_conv2.py, Apache-2.0.
"""Native PyTorch equivalent of upstream additive message passing."""
import torch
from torch import nn


class GINConv(nn.Module):
    def __init__(self, nn, nn2, eps=0, train_eps=False, **kwargs):
        super().__init__()
        self.nn, self.nn2 = nn, nn2
        self.initial_eps = eps
        value = torch.tensor([float(eps)])
        if train_eps:
            self.eps = torch.nn.Parameter(value)
        else:
            self.register_buffer('eps', value)
        self.reset_parameters()

    def reset_parameters(self):
        # Match PyG reset: call a module's reset, otherwise recurse over children.
        def reset(module):
            method = getattr(module, 'reset_parameters', None)
            if callable(method):
                method()
            else:
                for child in module.children():
                    reset(child)
        reset(self.nn)
        reset(self.nn2)
        self.eps.data.fill_(self.initial_eps)

    def forward(self, x, edge_index, edge_weight=None):
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        source, target = edge_index
        keep = source != target
        source, target = source[keep], target[keep]
        messages = x[source].float()
        if edge_weight is not None:
            messages = messages * edge_weight[keep, None].float()
        aggregate = messages.new_zeros(x.shape).index_add_(0, target, messages)
        return self.nn((1 + self.eps) * x) + self.nn2(aggregate.to(x.dtype))
