"""YAML + dataclass config."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, List, Optional

import yaml


@dataclass
class WindowCfg:
    target_fps: float = 10.0
    t_input_s: float = 8.0
    t_horizon_s: float = 6.0
    n_agents: int = 12
    stride_s: float = 1.0
    max_neighbor_m: float = 80.0
    map_radius_m: float = 100.0
    n_map_tokens: int = 48
    n_pts_polyline: int = 20
    savgol_window: int = 11
    savgol_poly: int = 3


@dataclass
class SplitCfg:
    train: float = 0.70
    val: float = 0.15
    test: float = 0.15


@dataclass
class AblationCfg:
    """Switches used to ablate the generative map-aware backbone."""

    use_map: bool = True
    use_polyline_order: bool = True
    use_map_gate: bool = True
    use_map_source_embedding: bool = True
    use_marking_embedding: bool = True
    use_social_context: bool = True
    use_cv_anchor: bool = True
    use_cumulative_residual: bool = True


@dataclass
class QCNetCfg:
    """QCNet settings serialized with each checkpoint."""

    num_freq_bands: int = 64
    head_dim: int = 16
    num_recurrent_steps: int = 3
    time_span: int = 10
    num_t2m_steps: int = 80
    pl2pl_radius: float = 150.0
    pl2a_radius: float = 50.0
    a2a_radius: float = 50.0
    pl2m_radius: float = 150.0
    a2m_radius: float = 150.0


@dataclass
class NDPNetCfg:
    """NDPNet source architecture and explicit TraPed data adaptations."""

    historical_steps: int = 80
    proximal_steps: int = 30
    recurrent_proximal: int = 2
    recurrent_distant: int = 2
    num_freq_bands: int = 64
    head_dim: int = 16
    time_span: int = 10
    pl2pl_radius: float = 200.0
    pl2a_radius: float = 25.0
    a2a_radius: float = 25.0
    pl2m_radius: float = 200.0
    a2m_radius: float = 200.0
    pose_weight: float = 0.5
    heading_weight: float = 0.1
    heading_min_speed: float = 0.5
    activation_checkpointing: bool = False


@dataclass
class TambaCfg:
    """Independent paper-inspired Tamba adaptation, not official source."""

    historical_steps: int = 80
    state_dim: int = 16
    expand: int = 2
    conv_kernel: int = 4
    temporal_layers: int = 2
    interaction_layers: int = 2
    map_layers: int = 1
    decoder_layers: int = 2
    recurrent_steps: int = 3
    classification_weight: float = 1.0


@dataclass
class EdgeVTPCfg:
    """Pinned upstream one-shot Bezier vehicle model, with native single output."""

    historical_steps: int = 80
    radius: float = 30.0
    residual_separation: bool = True
    num_heads: int = 2
    num_layers: int = 2
    feedforward_dim: int = 16
    dropout: float = 0.2
    reduction_ratio: int = 16


@dataclass
class RRBCfg:
    """RRB_M keeps the paper's two modes; only data dimensions are adapted."""

    n_obs: int = 80
    site_names: List[str] = field(default_factory=lambda: ["default"])
    residual_bounds: List[float] = field(default_factory=lambda: [1.8])


@dataclass
class RRBAdaptedCfg(RRBCfg):
    """Explicitly adapted wide RRB, kept separate from the paper baseline."""

    max_long_accel: float = 3.0
    lateral_bound_scale: float = 1.5
    auxiliary_weight: float = 0.25
    speed_weight: float = 0.2
    classification_weight: float = 0.2


@dataclass
class ModelCfg:
    d_model: int = 128
    nhead: int = 4
    n_temporal_layers: int = 2
    n_social_layers: int = 2
    n_decoder_layers: int = 1
    n_modes: int = 6
    dropout: float = 0.1
    ffn_mult: int = 4
    n_map_layers: int = 2
    latent_dim: int = 24
    # Reverse-addition controls. Defaults preserve the production model.
    use_latent_prior: bool = True
    use_enhanced_scorer: bool = True
    constrained_decoder: bool = False
    max_long_accel: float = 5.0
    max_lateral_accel: float = 3.5
    max_lateral_speed: float = 8.0
    maneuver_conditioning: bool = False
    structured_intent: bool = False
    lane_width: float = 3.6
    structured_residual_scale: float = 0.5
    interaction_refinement_scale: float = 0.1
    selector_feature_profile: str = "full"
    ablation: AblationCfg = field(default_factory=AblationCfg)
    qcnet: QCNetCfg = field(default_factory=QCNetCfg)
    ndpnet: NDPNetCfg = field(default_factory=NDPNetCfg)
    tamba: TambaCfg = field(default_factory=TambaCfg)
    edgevtp: EdgeVTPCfg = field(default_factory=EdgeVTPCfg)
    rrb: RRBCfg = field(default_factory=RRBCfg)
    rrb_adapted: RRBAdaptedCfg = field(default_factory=RRBAdaptedCfg)


@dataclass
class TrainCfg:
    batch_size: int = 4
    epochs: int = 30
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    warmup_epochs: int = 2
    grad_clip: float = 1.0
    num_workers: int = 0
    seed: int = 42
    max_windows: Optional[int] = None
    amp: bool = True
    grad_accum: int = 16
    balance_sites: bool = True
    loss_endpoint_weight: float = 1.0
    # Direct winner-trajectory L1 term.  Unlike the Laplace NLL, this gradient
    # cannot be weakened by inflating the predicted uncertainty scale.
    loss_regression_weight: float = 0.0
    loss_diversity_weight: float = 0.0
    loss_lateral_diversity_weight: float = 0.0
    loss_lateral_diversity_margin: float = 1.5
    loss_soft_cls_temp: float = 0.0
    loss_winner_fde_weight: float = 0.0
    loss_cls_weight: float = 0.5
    loss_kl_weight: float = 0.0
    loss_kl_free_bits: float = 0.0
    loss_kl_warmup_epochs: int = 0
    loss_confidence_regret_weight: float = 0.0
    # Optional inference-aligned supervision for more than the best-of-K
    # winner.  Defaults are zero so historical experiments are unchanged.
    loss_all_mode_regression_weight: float = 0.0
    loss_all_mode_temperature: float = 1.0
    loss_all_mode_uniform_floor: float = 0.0
    loss_auxiliary_regression: str = "oracle_topk"
    loss_awta_initial_temperature: float = 8.0
    loss_awta_decay: float = 0.834
    loss_awta_min_temperature: float = 0.001
    loss_selected_mode_regression_weight: float = 0.0
    loss_selected_mode_temperature: float = 1.0
    loss_pairwise_ranking_weight: float = 0.0
    loss_pairwise_ranking_temperature: float = 1.0
    # 0 supervises all modes; a positive value restricts the auxiliary
    # regression/ranking objectives to that many candidates.
    loss_candidate_topk: int = 0
    loss_smooth_weight: float = 0.0
    loss_maneuver_weight: float = 0.0
    loss_maneuver_threshold: float = 1.5
    loss_intent_weight: float = 0.0
    loss_style_weight: float = 0.0
    loss_hypothesis_weight: float = 0.0
    loss_structured_diversity_weight: float = 0.0
    loss_physics_weight: float = 0.0
    loss_map_weight: float = 0.0
    loss_diversity_margin: float = 2.0
    checkpoint_metric: str = "minADE"
    early_stopping_patience: int = 0


@dataclass
class SiteCfg:
    name: str = "ExpresswayA"
    data_dir: str = "data/expresswayAsample"
    source_fps: float = 30.0
    pixel_per_meter: Optional[float] = None
    trajectory_dir: Optional[str] = None
    csv_glob: str = "*.csv"
    exclude_globs: List[str] = field(default_factory=lambda: [
        "metadata.csv", "._*.csv", "*_located.csv",
    ])
    lanes_npy: Optional[str] = None
    background: Optional[str] = None
    lane_png: Optional[str] = None


@dataclass
class Cfg:
    site: SiteCfg = field(default_factory=SiteCfg)
    sites: List[SiteCfg] = field(default_factory=list)
    window: WindowCfg = field(default_factory=WindowCfg)
    split: SplitCfg = field(default_factory=SplitCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    output_dir: str = "outputs"

    @property
    def data_path(self) -> Path:
        return Path(self.site.data_dir)

    @property
    def out_path(self) -> Path:
        return Path(self.output_dir) / self.site.name

    @property
    def site_configs(self) -> List[SiteCfg]:
        return self.sites if self.sites else [self.site]


def _merge(dc, raw: dict) -> None:
    for k, v in raw.items():
        if not hasattr(dc, k):
            continue
        cur = getattr(dc, k)
        if hasattr(cur, "__dataclass_fields__") and isinstance(v, dict):
            _merge(cur, v)
        else:
            setattr(dc, k, v)


def load_config(path: str | Path) -> Cfg:
    cfg = Cfg()
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    raw_sites = raw.pop("sites", None)
    _merge(cfg, raw)
    if raw_sites is not None:
        cfg.sites = []
        for item in raw_sites:
            site = SiteCfg()
            _merge(site, item or {})
            cfg.sites.append(site)
    return cfg


def dump_config(cfg: Cfg, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(asdict(cfg), sort_keys=False), encoding="utf-8")
