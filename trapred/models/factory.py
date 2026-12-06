"""Build / serialize models by architecture name."""
from __future__ import annotations

from pathlib import Path
from dataclasses import asdict
from typing import Any

import torch.nn as nn

from trapred.config import ModelCfg
from trapred.models.baselines import AgentCVAE, AgentLSTM, AgentTransformer
from trapred.models.naive_baselines import LSTMNaive, TransformerNaive
from trapred.models.mat import MapAwareAgentTransformer
from trapred.models.mat_cvae import GenerativeMapTrajectoryTransformer
from trapred.models.sota_baselines import HiVTAdapted, LaneGCNAdapted
from trapred.models.qcnet import QCNetAdapted
from trapred.models.ndpnet import NDPNetAdapted
from trapred.models.edgevtp import EdgeVTPAdapted
from trapred.models.tamba import TambaAdapted
from trapred.models.rrb import RealisticResidualBlock
from trapred.models.rrb_adapted import AdaptedWideRRB

ARCHES = (
    "mat", "mat_large", "mat_cvae", "transformer", "lstm", "cvae",
    "transformer_naive", "lstm_naive",
    "lanegcn", "hivt", "qcnet", "ndpnet", "edgevtp", "tamba_adapted", "rrb", "rrb_adapted",
)


def ckpt_filename(arch: str) -> str:
    return "best.pt" if arch == "mat" else f"best_{arch}.pt"


def ckpt_path(out_dir: Path, arch: str) -> Path:
    return Path(out_dir) / ckpt_filename(arch)


def history_filename(arch: str) -> str:
    return "history.json" if arch == "mat" else f"history_{arch}.json"


def model_kwargs(model: ModelCfg, *, t_out: int, dt: float) -> dict[str, Any]:
    return {
        "t_out": t_out,
        "d_model": model.d_model,
        "nhead": model.nhead,
        "n_temporal_layers": model.n_temporal_layers,
        "n_social_layers": model.n_social_layers,
        "n_decoder_layers": model.n_decoder_layers,
        "n_modes": model.n_modes,
        "dropout": model.dropout,
        "ffn_mult": model.ffn_mult,
        "n_map_layers": model.n_map_layers,
        "latent_dim": model.latent_dim,
        "use_latent_prior": model.use_latent_prior,
        "use_enhanced_scorer": model.use_enhanced_scorer,
        "constrained_decoder": model.constrained_decoder,
        "max_long_accel": model.max_long_accel,
        "max_lateral_accel": model.max_lateral_accel,
        "max_lateral_speed": model.max_lateral_speed,
        "maneuver_conditioning": model.maneuver_conditioning,
        "structured_intent": model.structured_intent,
        "lane_width": model.lane_width,
        "structured_residual_scale": model.structured_residual_scale,
        "interaction_refinement_scale": model.interaction_refinement_scale,
        "selector_feature_profile": model.selector_feature_profile,
        "ablation": asdict(model.ablation),
        "qcnet_config": asdict(model.qcnet),
        "ndpnet_config": asdict(model.ndpnet),
        "edgevtp_config": asdict(model.edgevtp),
        "tamba_config": asdict(model.tamba),
        "rrb_config": asdict(model.rrb),
        "rrb_adapted_config": asdict(model.rrb_adapted),
        "dt": dt,
    }


def build_model(arch: str, *, t_out: int, dt: float, model: ModelCfg) -> nn.Module:
    kw = model_kwargs(model, t_out=t_out, dt=dt)
    qcnet_config = kw.pop("qcnet_config")
    ndpnet_config = kw.pop("ndpnet_config")
    edgevtp_config = kw.pop("edgevtp_config")
    tamba_config = kw.pop("tamba_config")
    rrb_config = kw.pop("rrb_config")
    adapted_config = kw.pop("rrb_adapted_config")
    if arch == "transformer_naive":
        return TransformerNaive(**kw)
    if arch == "lstm_naive":
        return LSTMNaive(**kw)
    if arch == "rrb_adapted":
        return AdaptedWideRRB(t_out=t_out, dt=dt, **adapted_config)
    if arch == "rrb":
        return RealisticResidualBlock(t_out=t_out, dt=dt, **rrb_config)
    if arch == "qcnet":
        return QCNetAdapted(**kw, qcnet_config=qcnet_config)
    if arch == "ndpnet":
        return NDPNetAdapted(**kw, ndpnet_config=ndpnet_config)
    if arch == "edgevtp":
        return EdgeVTPAdapted(**kw, edgevtp_config=edgevtp_config)
    if arch == "tamba_adapted":
        return TambaAdapted(**kw, tamba_config=tamba_config)
    if arch in ("mat", "mat_large"):
        kw.pop("n_map_layers", None)
        kw.pop("latent_dim", None)
        kw.pop("use_latent_prior", None)
        kw.pop("use_enhanced_scorer", None)
        kw.pop("ablation", None)
        kw.pop("constrained_decoder", None)
        kw.pop("max_long_accel", None)
        kw.pop("max_lateral_accel", None)
        kw.pop("max_lateral_speed", None)
        kw.pop("maneuver_conditioning", None)
        kw.pop("structured_intent", None)
        kw.pop("lane_width", None)
        kw.pop("structured_residual_scale", None)
        kw.pop("interaction_refinement_scale", None)
        kw.pop("selector_feature_profile", None)
        return MapAwareAgentTransformer(**kw)
    if arch == "mat_cvae":
        return GenerativeMapTrajectoryTransformer(**kw)
    if arch == "transformer":
        kw.pop("n_map_layers", None)
        kw.pop("latent_dim", None)
        kw.pop("use_latent_prior", None)
        kw.pop("use_enhanced_scorer", None)
        kw.pop("ablation", None)
        kw.pop("constrained_decoder", None)
        kw.pop("max_long_accel", None)
        kw.pop("max_lateral_accel", None)
        kw.pop("max_lateral_speed", None)
        kw.pop("maneuver_conditioning", None)
        kw.pop("structured_intent", None)
        kw.pop("lane_width", None)
        kw.pop("structured_residual_scale", None)
        kw.pop("interaction_refinement_scale", None)
        kw.pop("selector_feature_profile", None)
        return AgentTransformer(**kw)
    if arch == "lstm":
        kw.pop("n_map_layers", None)
        kw.pop("latent_dim", None)
        kw.pop("use_latent_prior", None)
        kw.pop("use_enhanced_scorer", None)
        kw.pop("ablation", None)
        kw.pop("constrained_decoder", None)
        kw.pop("max_long_accel", None)
        kw.pop("max_lateral_accel", None)
        kw.pop("max_lateral_speed", None)
        kw.pop("maneuver_conditioning", None)
        kw.pop("structured_intent", None)
        kw.pop("lane_width", None)
        kw.pop("structured_residual_scale", None)
        kw.pop("interaction_refinement_scale", None)
        kw.pop("selector_feature_profile", None)
        return AgentLSTM(**kw)
    if arch == "cvae":
        return AgentCVAE(**kw)
    if arch == "lanegcn":
        return LaneGCNAdapted(**kw)
    if arch == "hivt":
        return HiVTAdapted(**kw)
    raise ValueError(f"unknown arch {arch!r}; expected one of {ARCHES}")


def load_model_from_ckpt(ckpt_path: Path, device) -> nn.Module:
    blob = torch_load(ckpt_path, device)
    arch = blob.get("arch", "mat")
    cfg = dict(blob["cfg"])
    t_out = cfg.pop("t_out")
    ablation = cfg.pop("ablation", None)
    qcnet_config = cfg.pop("qcnet_config", None)
    ndpnet_config = cfg.pop("ndpnet_config", None)
    edgevtp_config = cfg.pop("edgevtp_config", None)
    tamba_config = cfg.pop("tamba_config", None)
    rrb_config = cfg.pop("rrb_config", None)
    adapted_config = cfg.pop("rrb_adapted_config", None)
    dummy = ModelCfg()
    for k, v in cfg.items():
        if hasattr(dummy, k):
            setattr(dummy, k, v)
    if isinstance(ablation, dict):
        for k, v in ablation.items():
            if hasattr(dummy.ablation, k):
                setattr(dummy.ablation, k, v)
    if isinstance(qcnet_config, dict):
        for k, v in qcnet_config.items():
            if hasattr(dummy.qcnet, k):
                setattr(dummy.qcnet, k, v)
    if isinstance(ndpnet_config, dict):
        for k, v in ndpnet_config.items():
            if hasattr(dummy.ndpnet, k):
                setattr(dummy.ndpnet, k, v)
    if isinstance(edgevtp_config, dict):
        for k, v in edgevtp_config.items():
            if hasattr(dummy.edgevtp, k):
                setattr(dummy.edgevtp, k, v)
    if isinstance(tamba_config, dict):
        for k, v in tamba_config.items():
            if hasattr(dummy.tamba, k):
                setattr(dummy.tamba, k, v)
    if isinstance(rrb_config, dict):
        for k, v in rrb_config.items():
            if hasattr(dummy.rrb, k):
                setattr(dummy.rrb, k, v)
    if isinstance(adapted_config, dict):
        for k, v in adapted_config.items():
            if hasattr(dummy.rrb_adapted, k):
                setattr(dummy.rrb_adapted, k, v)
    dt = float(cfg.get("dt", 0.1))
    net = build_model(arch, t_out=t_out, dt=dt, model=dummy)
    net.load_state_dict(blob["model"])
    return net.to(device).eval()


def torch_load(path: Path, device):
    import torch
    return torch.load(path, map_location=device, weights_only=False)
