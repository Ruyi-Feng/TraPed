# From EdgeVTP utils/bezier.py, Apache-2.0.
import torch

def bezier_sample_degree4_torch(p0, p1, p2, p3, p4, num_points):
    """
    Differentiable degree 4 Bezier sampling. PyTorch ops only.
    B(t) = (1-t)^4*P0 + 4(1-t)^3*t*P1 + 6(1-t)^2*t^2*P2 + 4(1-t)*t^3*P3 + t^4*P4

    Samples at t=1/N, 2/N, ..., 1 so output aligns with pred_traj_gt.

    Args:
        p0: (batch, 2) start point
        p1, p2, p3, p4: (batch, 2) control points
        num_points: int, number of samples (e.g. 25)

    Returns:
        sampled: (batch, num_points, 2)
    """
    t = torch.linspace(1.0 / num_points, 1.0, num_points, device=p0.device, dtype=p0.dtype)
    t = t.unsqueeze(0).unsqueeze(-1)  # (1, num_points, 1)
    one_minus_t = 1 - t
    b0 = one_minus_t ** 4
    b1 = 4 * (one_minus_t ** 3) * t
    b2 = 6 * (one_minus_t ** 2) * (t ** 2)
    b3 = 4 * one_minus_t * (t ** 3)
    b4 = t ** 4
    
    pts = (
        b0 * p0.unsqueeze(1)
        + b1 * p1.unsqueeze(1)
        + b2 * p2.unsqueeze(1)
        + b3 * p3.unsqueeze(1)
        + b4 * p4.unsqueeze(1)
    )
    return pts
