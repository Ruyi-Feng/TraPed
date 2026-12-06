"""Standalone candidate-set selector trained on frozen generator proposals."""
from __future__ import annotations

import torch
import torch.nn as nn


SELECTOR_FEATURE_PROFILES = ("full", "no_interaction", "intent_map", "trajectory_only")


def profile_indices(profile: str, explicit_dim: int) -> list[int]:
    """Return explicit feature indices; the 128-D frozen query is always retained."""
    if explicit_dim not in (5, 17):
        raise ValueError(f"expected 5 or 17 explicit features, got {explicit_dim}")
    if explicit_dim == 5:
        return list(range(5))
    if profile == "full":
        return list(range(17))
    if profile == "no_interaction":
        # endpoint/uncertainty/prior + lane intent and map-fit terms; remove
        # neighbor speed, front/rear gap and predicted clearance (5--9).
        return [0, 1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 16]
    if profile == "intent_map":
        return [0, 1, 5, 11, 12, 13, 14, 15, 16]
    if profile == "trajectory_only":
        return list(range(5))
    raise ValueError(f"unknown selector feature profile {profile!r}")


class CandidateSetSelector(nn.Module):
    """Contextual scorer over a *set* of frozen candidate representations.

    Unlike the legacy per-candidate MLP, self-attention lets each score depend
    on the alternatives it competes with.  The generator is not a submodule:
    its query/features are tensors detached by the training loop.
    """

    def __init__(self, query_dim: int = 128, explicit_dim: int = 17, *,
                 profile: str = "full", width: int = 128, layers: int = 2,
                 heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if profile not in SELECTOR_FEATURE_PROFILES:
            raise ValueError(f"unknown selector feature profile {profile!r}")
        self.profile = profile
        self.explicit_indices = profile_indices(profile, explicit_dim)
        self.query_dim = int(query_dim)
        self.explicit_dim = int(explicit_dim)
        self.width = int(width)
        self.query_encoder = nn.Sequential(
            nn.LayerNorm(query_dim), nn.Linear(query_dim, width), nn.GELU(),
            nn.Dropout(dropout),
        )
        self.feature_encoder = nn.Sequential(
            nn.LayerNorm(len(self.explicit_indices)), nn.Linear(len(self.explicit_indices), width),
            nn.GELU(), nn.Dropout(dropout),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=4 * width,
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True,
        )
        self.candidate_set_encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.score_head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width // 2), nn.GELU(),
            nn.Linear(width // 2, 1),
        )

    def forward(self, candidate_query: torch.Tensor,
                explicit_features: torch.Tensor) -> torch.Tensor:
        if candidate_query.ndim != 3 or explicit_features.ndim != 3:
            raise ValueError("selector inputs must be [batch, candidates, features]")
        if candidate_query.shape[:2] != explicit_features.shape[:2]:
            raise ValueError("query and explicit features must share batch/candidate axes")
        if candidate_query.size(-1) != self.query_dim:
            raise ValueError(f"expected query width {self.query_dim}")
        if explicit_features.size(-1) != self.explicit_dim:
            raise ValueError(f"expected explicit width {self.explicit_dim}")
        picked = explicit_features[..., self.explicit_indices]
        tokens = self.query_encoder(candidate_query) + self.feature_encoder(picked)
        return self.score_head(self.candidate_set_encoder(tokens)).squeeze(-1)
