"""The graph operations used by NDPNet, implemented with native PyTorch.

Radius queries are padded within scene/time groups, never across scenes.
There is no PyG/torch-cluster installation or global module monkey-patching.
"""
from __future__ import annotations

import math
import torch


class Batch(dict):
    def __init__(self, num_graphs):
        super().__init__()
        self.num_graphs = num_graphs


HeteroData = Batch


def wrap_angle(angle, min_val=-math.pi, max_val=math.pi):
    wrapped = min_val + (angle + max_val) % (max_val - min_val)
    return torch.where(wrapped.abs() > math.pi - 1e-5, -math.pi, wrapped)


def angle_between_2d_vectors(ctr_vector, nbr_vector):
    cross = ctr_vector[..., 0] * nbr_vector[..., 1] - ctr_vector[..., 1] * nbr_vector[..., 0]
    dot = (ctr_vector[..., :2] * nbr_vector[..., :2]).sum(-1)
    # Masked/zero motion has no bearing. Avoid atan2(0,0) and +/-pi flips.
    return wrap_angle(torch.atan2(cross, dot))


def bipartite_dense_to_sparse(adj):
    index = adj.nonzero(as_tuple=True)
    if adj.dim() == 3:
        group, src, dst = index
        return torch.stack([group * adj.size(1) + src, group * adj.size(2) + dst])
    return torch.stack(index)


def dense_to_sparse(adj):
    return bipartite_dense_to_sparse(adj), adj[adj != 0]


def subgraph(subset, edge_index):
    return edge_index[:, subset[edge_index[0]] & subset[edge_index[1]]], None


@torch.no_grad()
def _pad_groups(values, groups, group_count):
    counts = torch.bincount(groups, minlength=group_count)
    width = int(counts.max().item()) if len(counts) else 0
    order = torch.argsort(groups, stable=True)
    starts = counts.cumsum(0) - counts
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(len(order), device=order.device) - starts[groups[order]]
    padded = values.new_zeros(group_count, width, values.size(-1))
    indices = groups.new_full((group_count, width), -1)
    padded[groups, ranks] = values
    indices[groups, ranks] = torch.arange(len(values), device=groups.device)
    return padded, indices


@torch.no_grad()
def radius(x, y, r, batch_x=None, batch_y=None, max_num_neighbors=300):
    if not len(x) or not len(y):
        return torch.empty(2, 0, device=x.device, dtype=torch.long)
    if batch_x is None:
        batch_x = torch.zeros(len(x), device=x.device, dtype=torch.long)
    if batch_y is None:
        batch_y = torch.zeros(len(y), device=y.device, dtype=torch.long)
    groups = int(torch.maximum(batch_x.max(), batch_y.max()).item()) + 1
    px, ix = _pad_groups(x, batch_x, groups)
    py, iy = _pad_groups(y, batch_y, groups)
    distance = (py[:, :, None] - px[:, None]).square().sum(-1)
    mask = (distance < r * r) & (iy[:, :, None] >= 0) & (ix[:, None] >= 0)
    if ix.size(1) > max_num_neighbors:
        mask &= mask.long().cumsum(-1) <= max_num_neighbors
    group, dest, source = mask.nonzero(as_tuple=True)
    # torch_cluster.radius returns [query/y index, database/x index].
    return torch.stack([iy[group, dest], ix[group, source]])


def radius_graph(x, r, batch=None, loop=False, max_num_neighbors=300):
    edges = radius(x, x, r, batch, batch, max_num_neighbors + int(not loop)).flip(0)
    if not loop:
        edges = edges[:, edges[0] != edges[1]]
    return edges


def merge_edges(edge_indices, edge_attrs, reduce='max'):
    edges = torch.cat(edge_indices, 1)
    attrs = torch.cat(edge_attrs)
    if not edges.numel():
        return edges, attrs
    unique, inverse = torch.unique(edges.t(), dim=0, return_inverse=True)
    result = attrs.new_zeros(len(unique))
    result.scatter_reduce_(0, inverse, attrs, reduce='amax', include_self=True)
    return unique.t().contiguous(), result


def softmax(src, index, ptr=None):
    if not src.numel():
        return src
    src = src.float()
    expanded = index[:, None].expand_as(src)
    size = int(index.max().item()) + 1
    maximum = src.new_full((size, src.size(1)), -float('inf'))
    maximum.scatter_reduce_(0, expanded, src.detach(), reduce='amax', include_self=True)
    exp = (src - maximum[index]).exp()
    total = src.new_zeros(size, src.size(1)).scatter_add(0, expanded, exp)
    return exp / total[index].clamp_min(1e-12)
