"""Train the map-aware trajectory Transformer."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from trapred.ablations import ABLATION_PROFILES, ablation_dict, ablation_run_name, apply_ablation
from trapred.config import Cfg, dump_config, load_config
from trapred.data.dataset import SceneDataset, build_cache
from trapred.eval.metrics import batch_metrics, cv_metrics
from trapred.models.factory import (
    ARCHES, build_model, ckpt_path, history_filename, model_kwargs, torch_load,
)
from trapred.models.attention import ATTENTION_BACKENDS, configure_attention_backend
from trapred.models.losses import awta_temperature, multimodal_loss
from trapred.models.mat import constant_velocity
from trapred.models.constraints import (
    add_constraint_loss, constraint_batch_metrics,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _move(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate_loader(model, loader, device, dt: float) -> dict:
    model.eval()
    acc = {}
    n = 0
    for batch in loader:
        batch = _move(batch, device)
        out = model(batch)
        m = batch_metrics(out, batch["future"], batch["future_valid"])
        m.update(constraint_batch_metrics(out, batch, dt))
        cv = constant_velocity(batch["agents"], model.t_out, dt)
        c = cv_metrics(cv, batch["future"], batch["future_valid"])
        bs = batch["future"].size(0)
        for k, v in {**m, **c}.items():
            acc[k] = acc.get(k, 0.0) + v * bs
        n += bs
    return {k: v / max(n, 1) for k, v in acc.items()}


def _float_outputs(out: dict) -> dict:
    """Cast model outputs to fp32 so Laplace NLL stays numerically stable under AMP."""
    return {
        k: (v.float() if torch.is_tensor(v) and torch.is_floating_point(v) else v)
        for k, v in out.items()
    }


def _grads_finite(model: torch.nn.Module) -> bool:
    for p in model.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            return False
    return True


def _training_objective(model, out: dict, batch: dict, loss_kwargs: dict) -> dict:
    """Use a baseline's published objective when it defines one."""
    native = getattr(model, "training_loss", None)
    if callable(native):
        return native(out, batch)
    return multimodal_loss(
        out, batch["future"], batch["future_valid"], **loss_kwargs
    )


def _build_optimizer_and_scheduler(model, parameters, train_cfg):
    """Allow published baselines to retain their native optimization recipe."""
    native = getattr(model, "build_optimizer", None)
    if callable(native):
        return native(parameters, train_cfg)
    optimizer = torch.optim.AdamW(
        parameters, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
    )
    warmup = max(0, int(train_cfg.warmup_epochs))

    def lr_factor(epoch: int) -> float:
        if warmup and epoch < warmup:
            return float(epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, train_cfg.epochs - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    return optimizer, scheduler


def _recompute_resumed_lambda_lr(scheduler, optimizer) -> list[float] | None:
    """Re-evaluate LambdaLR after extending the configured epoch horizon.

    A run completed at the end of a cosine schedule has lr=0 in both the
    optimizer and scheduler checkpoint.  When the same run is resumed with a
    larger ``--epochs`` value, the newly constructed lambda closes over that
    larger horizon, but loading the old scheduler state also restores the old
    zero learning rate.  Recomputing at the saved epoch lets the continuation
    use the extended cosine curve immediately instead of wasting its first
    epoch at lr=0.
    """
    if not isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR):
        return None
    epoch = int(scheduler.last_epoch)
    rates = [
        float(base_lr) * float(function(epoch))
        for base_lr, function in zip(
            scheduler.base_lrs, scheduler.lr_lambdas, strict=True
        )
    ]
    for group, rate in zip(optimizer.param_groups, rates, strict=True):
        group["lr"] = rate
    scheduler._last_lr = rates
    return rates


def _limited_subset(dataset, limit: int | None, seed: int):
    """Deterministic subset used by parameter sweeps without rebuilding cache."""
    if limit is None or limit <= 0 or limit >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(int(seed))
    indices = torch.randperm(len(dataset), generator=generator)[:limit].tolist()
    return Subset(dataset, indices)


def _checkpoint_score(metrics: dict, name: str) -> float:
    if name == "minADE":
        return float(metrics["minADE"])
    if name == "mlADE":
        return float(metrics["mlADE"])
    if name == "reliable":
        # Selected trajectory quality, with extra emphasis on its endpoint.
        return float(metrics["mlADE"] + 0.25 * metrics["mlFDE"])
    raise ValueError(f"unknown checkpoint metric {name!r}")


def configure_ranker_only(model) -> list[str]:
    """Freeze proposal generation and leave inference-time scoring heads trainable."""
    if not getattr(model, "is_generative", False):
        raise ValueError("ranker-only training requires a generative model")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainable_modules = []
    for name in ("pi_head", "goal_head", "style_head", "maneuver_head"):
        module = getattr(model, name, None)
        if module is None:
            continue
        module.requires_grad_(True)
        trainable_modules.append(name)
    if not trainable_modules:
        raise ValueError("model has no ranking heads to train")
    return trainable_modules


def reset_ranker_modules(model, names: list[str]) -> None:
    """Give feature-ablation rankers the same fresh initialization."""
    for name in names:
        module = getattr(model, name)
        for child in module.modules():
            reset = getattr(child, "reset_parameters", None)
            if callable(reset):
                reset()


def set_epoch_training_mode(model, ranker_only: bool) -> None:
    if not ranker_only:
        model.train()
        return
    # Frozen proposal generation must stay deterministic and identical to eval.
    model.eval()
    for name in ("pi_head", "goal_head", "style_head", "maneuver_head"):
        module = getattr(model, name, None)
        if module is not None:
            module.train()


def train_one_epoch(
    model, loader, opt, scaler, device, amp: bool, *,
    amp_dtype: torch.dtype = torch.float16,
    grad_accum: int = 1, grad_clip: float = 1.0,
    loss_kwargs: dict | None = None,
    dt: float = 0.1,
    physics_weight: float = 0.0,
    map_weight: float = 0.0,
    ranker_only: bool = False,
    prior_only: bool = False,
) -> dict:
    set_epoch_training_mode(model, ranker_only)
    tot = {}
    n = 0
    skipped = 0
    grad_accum = max(1, int(grad_accum))
    loss_kwargs = loss_kwargs or {}
    use_scaler = bool(amp and device.type == "cuda" and scaler.is_enabled())
    opt.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader):
        batch = _move(batch, device)
        if amp and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                if getattr(model, "is_generative", False):
                    out = model(
                        batch,
                        use_posterior=not (ranker_only or prior_only),
                        stochastic=not (ranker_only or prior_only),
                    )
                else:
                    out = model(batch)
            # Loss outside autocast: log/div on Laplace scale is unsafe in fp16.
            float_batch = dict(batch)
            float_batch["future"] = batch["future"].float()
            stats = _training_objective(
                model, _float_outputs(out), float_batch, loss_kwargs
            )
            stats = add_constraint_loss(
                stats, _float_outputs(out)["traj"], batch, dt,
                physics_weight=physics_weight, map_weight=map_weight,
            )
            loss = stats["loss"] / grad_accum
        else:
            if getattr(model, "is_generative", False):
                out = model(
                    batch,
                    use_posterior=not (ranker_only or prior_only),
                    stochastic=not (ranker_only or prior_only),
                )
            else:
                out = model(batch)
            stats = _training_objective(model, out, batch, loss_kwargs)
            stats = add_constraint_loss(
                stats, out["traj"], batch, dt,
                physics_weight=physics_weight, map_weight=map_weight,
            )
            loss = stats["loss"] / grad_accum
        do_step = (step + 1) % grad_accum == 0 or step + 1 == len(loader)
        if not torch.isfinite(loss).all():
            skipped += 1
            if do_step:
                opt.zero_grad(set_to_none=True)
                if use_scaler:
                    scaler.update()
            continue
        if use_scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if do_step:
            if use_scaler:
                scaler.unscale_(opt)
            if not _grads_finite(model):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                if use_scaler:
                    scaler.update()
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if use_scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
        bs = batch["future"].size(0)
        for k, v in stats.items():
            tot[k] = tot.get(k, 0.0) + float(v) * bs
        n += bs
    out_stats = {k: v / max(n, 1) for k, v in tot.items()}
    out_stats["skipped_steps"] = float(skipped)
    return out_stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/expresswayA_sample.yaml"))
    parser.add_argument("--force-cache", action="store_true")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--train-samples", type=int, default=None,
                        help="deterministic training subset; cache is unchanged")
    parser.add_argument("--val-samples", type=int, default=None,
                        help="deterministic validation subset; cache is unchanged")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--seed", type=int, default=None,
        help="override the training random seed from the config",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--nhead", type=int, default=None)
    parser.add_argument("--temporal-layers", type=int, default=None)
    parser.add_argument("--social-layers", type=int, default=None)
    parser.add_argument("--decoder-layers", type=int, default=None)
    parser.add_argument("--map-layers", type=int, default=None)
    parser.add_argument("--n-modes", type=int, default=None)
    parser.add_argument("--latent-dim", type=int, default=None)
    latent_group = parser.add_mutually_exclusive_group()
    latent_group.add_argument(
        "--latent-prior", dest="use_latent_prior", action="store_true",
        help="enable the learned conditional latent prior",
    )
    latent_group.add_argument(
        "--no-latent-prior", dest="use_latent_prior", action="store_false",
        help="remove latent conditioning while retaining independent mode queries",
    )
    scorer_group = parser.add_mutually_exclusive_group()
    scorer_group.add_argument(
        "--enhanced-scorer", dest="use_enhanced_scorer", action="store_true",
        help="score modes using endpoint, uncertainty and contextual features",
    )
    scorer_group.add_argument(
        "--simple-scorer", dest="use_enhanced_scorer", action="store_false",
        help="use the Transformer-style linear mode scorer",
    )
    parser.set_defaults(use_latent_prior=None, use_enhanced_scorer=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument(
        "--constrained-decoder", action="store_true", default=None,
        help="decode bounded accelerations with non-negative longitudinal speed",
    )
    parser.add_argument(
        "--maneuver-conditioning", action="store_true", default=None,
        help="condition balanced candidate groups on keep/positive/negative lateral intent",
    )
    structured_group = parser.add_mutually_exclusive_group()
    structured_group.add_argument(
        "--structured-intent", dest="structured_intent", action="store_true",
        help="generate 5 lane goals x 3 driving styles and interaction-aware ranking",
    )
    structured_group.add_argument(
        "--no-structured-intent", dest="structured_intent", action="store_false",
        help="disable structured intent when the source config enables it",
    )
    parser.set_defaults(structured_intent=None)
    parser.add_argument("--lane-width", type=float, default=None)
    parser.add_argument("--structured-residual-scale", type=float, default=None)
    parser.add_argument("--interaction-refinement-scale", type=float, default=None)
    parser.add_argument(
        "--selector-feature-profile",
        choices=("full", "no_interaction", "intent_map", "trajectory_only"),
        default=None,
    )
    parser.add_argument("--max-long-accel", type=float, default=None)
    parser.add_argument("--max-lateral-accel", type=float, default=None)
    parser.add_argument("--max-lateral-speed", type=float, default=None)
    parser.add_argument("--endpoint-weight", type=float, default=None)
    parser.add_argument(
        "--regression-weight", type=float, default=None,
        help="direct winner-trajectory L1 weight, independent of predicted scale",
    )
    parser.add_argument("--diversity-weight", type=float, default=None)
    parser.add_argument("--lateral-diversity-weight", type=float, default=None)
    parser.add_argument("--lateral-diversity-margin", type=float, default=None)
    parser.add_argument("--soft-cls-temp", type=float, default=None)
    parser.add_argument("--winner-fde-weight", type=float, default=None)
    parser.add_argument("--cls-weight", type=float, default=None)
    parser.add_argument("--kl-weight", type=float, default=None)
    parser.add_argument("--kl-free-bits", type=float, default=None)
    parser.add_argument("--kl-warmup-epochs", type=int, default=None)
    parser.add_argument("--confidence-regret-weight", type=float, default=None)
    parser.add_argument("--auxiliary-regression", choices=("oracle_topk", "awta"), default=None)
    parser.add_argument("--awta-initial-temperature", type=float, default=None)
    parser.add_argument("--awta-decay", type=float, default=None)
    parser.add_argument("--awta-min-temperature", type=float, default=None)
    parser.add_argument(
        "--all-mode-regression-weight", type=float, default=None,
        help="soft-responsibility weighted trajectory loss over every mode",
    )
    parser.add_argument(
        "--all-mode-temperature", type=float, default=None,
        help="temperature for oracle-cost responsibilities in all-mode loss",
    )
    parser.add_argument(
        "--all-mode-uniform-floor", type=float, default=None,
        help="uniform responsibility mixture in [0,1] so every mode is corrected",
    )
    parser.add_argument(
        "--selected-mode-regression-weight", type=float, default=None,
        help="trajectory correction weighted by the model's selection probabilities",
    )
    parser.add_argument(
        "--selected-mode-temperature", type=float, default=None,
        help="temperature for selection-weighted trajectory correction",
    )
    parser.add_argument(
        "--pairwise-ranking-weight", type=float, default=None,
        help="gap-weighted pairwise ordering loss across all candidates",
    )
    parser.add_argument(
        "--pairwise-ranking-temperature", type=float, default=None,
        help="cost-gap scale for pairwise candidate ranking",
    )
    parser.add_argument(
        "--candidate-loss-topk", type=int, default=None,
        help=(
            "restrict auxiliary candidate regression/ranking to top K; "
            "0 uses every mode"
        ),
    )
    parser.add_argument("--smooth-weight", type=float, default=None)
    parser.add_argument("--maneuver-weight", type=float, default=None)
    parser.add_argument("--maneuver-threshold", type=float, default=None)
    parser.add_argument("--intent-weight", type=float, default=None)
    parser.add_argument("--style-weight", type=float, default=None)
    parser.add_argument("--hypothesis-weight", type=float, default=None)
    parser.add_argument("--structured-diversity-weight", type=float, default=None)
    parser.add_argument("--physics-weight", type=float, default=None)
    parser.add_argument("--map-constraint-weight", type=float, default=None)
    parser.add_argument("--diversity-margin", type=float, default=None)
    parser.add_argument(
        "--early-stopping-patience", type=int, default=None,
        help="stop after this many epochs without checkpoint improvement; 0 disables",
    )
    parser.add_argument(
        "--checkpoint-metric", choices=("minADE", "mlADE", "reliable"),
        default=None,
        help="metric used to save best checkpoint; reliable=mlADE+0.25*mlFDE",
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--prior-only", action="store_true",
        help="jointly train generator and scorer on deterministic inference prior anchors",
    )
    parser.add_argument(
        "--ranker-only", action="store_true",
        help=(
            "freeze proposal generation and train scoring heads on deterministic "
            "prior-anchor candidates, matching inference"
        ),
    )
    parser.add_argument(
        "--reset-ranker", action="store_true",
        help="reinitialize trainable ranking heads after loading proposal weights",
    )
    parser.add_argument(
        "--init-checkpoint", type=Path, default=None,
        help="initialize model weights from a checkpoint, but start a fresh optimizer/run",
    )
    parser.add_argument(
        "--amp", dest="amp", action="store_true", default=None,
        help="enable CUDA AMP (default: config)",
    )
    parser.add_argument(
        "--no-amp", dest="amp", action="store_false",
        help="disable CUDA AMP",
    )
    parser.add_argument(
        "--amp-dtype", choices=("auto", "fp16", "bf16"), default="auto",
        help="AMP compute dtype; auto prefers bf16 when supported",
    )
    parser.add_argument(
        "--attention-backend", choices=ATTENTION_BACKENDS, default="auto",
        help="math is slower but avoids unstable fused CUDA attention kernels",
    )
    parser.add_argument("--arch", choices=ARCHES, default="mat",
                        help="mat_cvae = conditional generative multi-trajectory model")
    parser.add_argument(
        "--ablation", choices=tuple(ABLATION_PROFILES), default=None,
        help="named MAT-CVAE component ablation",
    )
    args = parser.parse_args(argv)

    if args.ranker_only and args.arch != "mat_cvae":
        parser.error("--ranker-only requires --arch mat_cvae")
    if args.ranker_only and args.init_checkpoint is None and not args.resume:
        parser.error("--ranker-only requires --init-checkpoint for a fresh run")
    if args.reset_ranker and not args.ranker_only:
        parser.error("--reset-ranker requires --ranker-only")

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg.train.seed = int(args.seed)
    if args.max_windows is not None:
        cfg.train.max_windows = args.max_windows
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.amp is not None:
        cfg.train.amp = bool(args.amp)
    train_overrides = {
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "num_workers": args.num_workers,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "grad_clip": args.grad_clip,
        "loss_endpoint_weight": args.endpoint_weight,
        "loss_regression_weight": args.regression_weight,
        "loss_diversity_weight": args.diversity_weight,
        "loss_lateral_diversity_weight": args.lateral_diversity_weight,
        "loss_lateral_diversity_margin": args.lateral_diversity_margin,
        "loss_soft_cls_temp": args.soft_cls_temp,
        "loss_winner_fde_weight": args.winner_fde_weight,
        "loss_cls_weight": args.cls_weight,
        "loss_kl_weight": args.kl_weight,
        "loss_kl_free_bits": args.kl_free_bits,
        "loss_kl_warmup_epochs": args.kl_warmup_epochs,
        "loss_confidence_regret_weight": args.confidence_regret_weight,
        "loss_all_mode_regression_weight": args.all_mode_regression_weight,
        "loss_all_mode_temperature": args.all_mode_temperature,
        "loss_all_mode_uniform_floor": args.all_mode_uniform_floor,
        "loss_auxiliary_regression": args.auxiliary_regression,
        "loss_awta_initial_temperature": args.awta_initial_temperature,
        "loss_awta_decay": args.awta_decay,
        "loss_awta_min_temperature": args.awta_min_temperature,
        "loss_selected_mode_regression_weight": args.selected_mode_regression_weight,
        "loss_selected_mode_temperature": args.selected_mode_temperature,
        "loss_pairwise_ranking_weight": args.pairwise_ranking_weight,
        "loss_pairwise_ranking_temperature": args.pairwise_ranking_temperature,
        "loss_candidate_topk": args.candidate_loss_topk,
        "loss_smooth_weight": args.smooth_weight,
        "loss_maneuver_weight": args.maneuver_weight,
        "loss_maneuver_threshold": args.maneuver_threshold,
        "loss_intent_weight": args.intent_weight,
        "loss_style_weight": args.style_weight,
        "loss_hypothesis_weight": args.hypothesis_weight,
        "loss_structured_diversity_weight": args.structured_diversity_weight,
        "loss_physics_weight": args.physics_weight,
        "loss_map_weight": args.map_constraint_weight,
        "loss_diversity_margin": args.diversity_margin,
        "checkpoint_metric": args.checkpoint_metric,
        "early_stopping_patience": args.early_stopping_patience,
    }
    for name, value in train_overrides.items():
        if value is not None:
            setattr(cfg.train, name, value)
    if cfg.train.loss_auxiliary_regression == "awta":
        awta_temperature(1, cfg.train.loss_awta_initial_temperature,
                         cfg.train.loss_awta_decay, cfg.train.loss_awta_min_temperature)
        if cfg.train.loss_candidate_topk != 0 or cfg.train.loss_all_mode_uniform_floor != 0.0:
            parser.error("aWTA requires --candidate-loss-topk 0 --all-mode-uniform-floor 0")
    if os.name == "nt" and cfg.train.num_workers > 0:
        # SceneDataset keeps several large memory-mapped arrays.  Re-spawning
        # Windows workers for the validation loader can fail while pickling
        # those handles (Errno 22 followed by a truncated pickle).  In-process
        # loading is reliable and mmap still avoids copying the full cache.
        print(
            f"Windows mmap safety: num_workers={cfg.train.num_workers} -> 0",
            flush=True,
        )
        cfg.train.num_workers = 0
    model_overrides = {
        "d_model": args.d_model,
        "nhead": args.nhead,
        "n_temporal_layers": args.temporal_layers,
        "n_social_layers": args.social_layers,
        "n_decoder_layers": args.decoder_layers,
        "n_map_layers": args.map_layers,
        "n_modes": args.n_modes,
        "latent_dim": args.latent_dim,
        "use_latent_prior": args.use_latent_prior,
        "use_enhanced_scorer": args.use_enhanced_scorer,
        "dropout": args.dropout,
        "constrained_decoder": args.constrained_decoder,
        "max_long_accel": args.max_long_accel,
        "max_lateral_accel": args.max_lateral_accel,
        "max_lateral_speed": args.max_lateral_speed,
        "maneuver_conditioning": args.maneuver_conditioning,
        "structured_intent": args.structured_intent,
        "lane_width": args.lane_width,
        "structured_residual_scale": args.structured_residual_scale,
        "interaction_refinement_scale": args.interaction_refinement_scale,
        "selector_feature_profile": args.selector_feature_profile,
    }
    for name, value in model_overrides.items():
        if value is not None:
            setattr(cfg.model, name, value)
    if args.ablation is not None:
        if args.arch != "mat_cvae":
            parser.error("--ablation requires --arch mat_cvae")
        apply_ablation(cfg, args.ablation)

    set_seed(cfg.train.seed)
    device = _device()
    configure_attention_backend(args.attention_backend)
    run_name = args.run_name
    if run_name is None and args.ablation is not None:
        run_name = ablation_run_name(args.ablation)
    out_dir = cfg.out_path / run_name if run_name else cfg.out_path
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, out_dir / "config.yaml")

    cache_dir = build_cache(cfg, force=args.force_cache)
    full_train_ds = SceneDataset(cache_dir, "train")
    full_val_ds = SceneDataset(cache_dir, "val")
    t_out = full_train_ds.future.shape[1]
    fps = float(full_train_ds.meta.get("fps", cfg.window.target_fps))
    dt = 1.0 / fps
    train_ds = _limited_subset(full_train_ds, args.train_samples, cfg.train.seed)
    val_ds = _limited_subset(full_val_ds, args.val_samples, cfg.train.seed + 1)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.train.batch_size, shuffle=True,
        num_workers=cfg.train.num_workers, pin_memory=device.type == "cuda",
        drop_last=len(train_ds) >= cfg.train.batch_size,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.train.batch_size, shuffle=False,
        num_workers=cfg.train.num_workers, pin_memory=device.type == "cuda",
    )

    model = build_model(args.arch, t_out=t_out, dt=dt, model=cfg.model).to(device)
    ranker_modules = configure_ranker_only(model) if args.ranker_only else []
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    opt, sched = _build_optimizer_and_scheduler(
        model, trainable_parameters, cfg.train
    )
    if args.amp_dtype == "bf16":
        amp_dtype = torch.bfloat16
    elif args.amp_dtype == "fp16":
        amp_dtype = torch.float16
    elif device.type == "cuda" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16
    # GradScaler is only useful for fp16; bf16 shares fp32 exponent range.
    use_grad_scaler = (
        cfg.train.amp and device.type == "cuda" and amp_dtype == torch.float16
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_grad_scaler)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in trainable_parameters)
    print(f"arch={args.arch}  device={device}  params={n_params/1e6:.2f}M  "
          f"trainable={n_trainable/1e6:.3f}M  "
          f"mode={'ranker-prior' if args.ranker_only else 'joint-prior' if args.prior_only else 'joint'}  "
          f"train={len(train_ds)}  val={len(val_ds)}  t_out={t_out}  "
          f"batch={cfg.train.batch_size}x{cfg.train.grad_accum} "
          f"(effective={cfg.train.batch_size * cfg.train.grad_accum})  "
          f"amp={cfg.train.amp} dtype={str(amp_dtype).replace('torch.', '')}  "
          f"lr={cfg.train.lr:g} warmup={cfg.train.warmup_epochs} "
          f"grad_clip={cfg.train.grad_clip} best_by={cfg.train.checkpoint_metric} "
          f"patience={cfg.train.early_stopping_patience} "
          f"attention={args.attention_backend}")

    best = 1e9
    history = []
    start_epoch = 1
    stale_epochs = 0
    ckpt_file = ckpt_path(out_dir, args.arch)
    last_file = out_dir / "last.pt"
    resuming = args.resume and last_file.exists()
    if args.init_checkpoint is not None and not resuming:
        initial = torch_load(args.init_checkpoint, device)
        initial_arch = initial.get("arch", args.arch)
        if initial_arch != args.arch:
            raise ValueError(
                f"cannot initialize {args.arch!r} from {initial_arch!r} checkpoint"
            )
        model.load_state_dict(initial["model"])
        if args.reset_ranker:
            reset_ranker_modules(model, ranker_modules)
        print(f"initialized model weights from {args.init_checkpoint}")
    if resuming:
        state = torch_load(last_file, device)
        if bool(state.get("prior_only", False)) != args.prior_only:
            raise ValueError("resume must preserve the prior-only training setting")
        saved_ranker_only = bool(state.get("ranker_only", False))
        if saved_ranker_only != bool(args.ranker_only):
            raise ValueError(
                f"cannot resume {last_file}: ranker_only={saved_ranker_only} "
                f"!= requested {bool(args.ranker_only)}"
            )
        saved_ablation = state.get("ablation")
        if saved_ablation is not None and saved_ablation != args.ablation:
            raise ValueError(
                f"cannot resume {last_file}: checkpoint ablation "
                f"{saved_ablation!r} != requested {args.ablation!r}"
            )
        saved_seed = state.get("seed")
        if saved_seed is not None and int(saved_seed) != int(cfg.train.seed):
            raise ValueError(
                f"cannot resume {last_file}: seed={saved_seed} "
                f"!= requested {cfg.train.seed}"
            )
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        resumed_rates = _recompute_resumed_lambda_lr(sched, opt)
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        best = float(state.get("best", best))
        history = list(state.get("history", []))
        start_epoch = int(state["epoch"]) + 1
        stale_epochs = int(state.get("stale_epochs", 0))
        print(f"resumed {last_file} at epoch {start_epoch}")
        if resumed_rates is not None:
            print(
                "recomputed resumed lr for configured horizon: "
                + ", ".join(f"{rate:.6g}" for rate in resumed_rates),
                flush=True,
            )
    loss_kwargs = {
        "cls_w": cfg.train.loss_cls_weight,
        "endpoint_weight": cfg.train.loss_endpoint_weight,
        "regression_w": cfg.train.loss_regression_weight,
        "diversity_w": cfg.train.loss_diversity_weight,
        "lateral_diversity_w": cfg.train.loss_lateral_diversity_weight,
        "lateral_diversity_margin": cfg.train.loss_lateral_diversity_margin,
        "diversity_margin": cfg.train.loss_diversity_margin,
        "soft_cls_temp": cfg.train.loss_soft_cls_temp,
        "winner_fde_weight": cfg.train.loss_winner_fde_weight,
        "kl_free_bits": cfg.train.loss_kl_free_bits,
        "confidence_regret_weight": cfg.train.loss_confidence_regret_weight,
        "all_mode_regression_weight": cfg.train.loss_all_mode_regression_weight,
        "all_mode_temperature": cfg.train.loss_all_mode_temperature,
        "all_mode_uniform_floor": cfg.train.loss_all_mode_uniform_floor,
        "auxiliary_regression": cfg.train.loss_auxiliary_regression,
        "selected_mode_regression_weight": cfg.train.loss_selected_mode_regression_weight,
        "selected_mode_temperature": cfg.train.loss_selected_mode_temperature,
        "pairwise_ranking_weight": cfg.train.loss_pairwise_ranking_weight,
        "pairwise_ranking_temperature": cfg.train.loss_pairwise_ranking_temperature,
        "candidate_loss_topk": cfg.train.loss_candidate_topk,
        "smooth_w": cfg.train.loss_smooth_weight,
        "maneuver_weight": cfg.train.loss_maneuver_weight,
        "maneuver_threshold": cfg.train.loss_maneuver_threshold,
        "intent_weight": cfg.train.loss_intent_weight,
        "style_weight": cfg.train.loss_style_weight,
        "hypothesis_weight": cfg.train.loss_hypothesis_weight,
        "structured_diversity_weight": cfg.train.loss_structured_diversity_weight,
    }
    for epoch in range(start_epoch, cfg.train.epochs + 1):
        epoch_hook = getattr(model, "set_training_epoch", None)
        if callable(epoch_hook):
            epoch_hook(epoch)
        t0 = time.time()
        epoch_loss_kwargs = dict(loss_kwargs)
        if cfg.train.loss_auxiliary_regression == "awta":
            epoch_loss_kwargs["all_mode_temperature"] = awta_temperature(
                epoch, cfg.train.loss_awta_initial_temperature,
                cfg.train.loss_awta_decay, cfg.train.loss_awta_min_temperature,
            )
            print(f"aWTA auxiliary temperature={epoch_loss_kwargs['all_mode_temperature']:.6g}", flush=True)
        if cfg.train.loss_kl_warmup_epochs > 0:
            kl_factor = min(1.0, epoch / cfg.train.loss_kl_warmup_epochs)
        else:
            kl_factor = 1.0
        epoch_loss_kwargs["kl_weight"] = cfg.train.loss_kl_weight * kl_factor
        tr = train_one_epoch(
            model, train_loader, opt, scaler, device, cfg.train.amp,
            amp_dtype=amp_dtype,
            grad_accum=cfg.train.grad_accum, grad_clip=cfg.train.grad_clip,
            loss_kwargs=epoch_loss_kwargs,
            dt=dt,
            physics_weight=cfg.train.loss_physics_weight,
            map_weight=cfg.train.loss_map_weight,
            ranker_only=args.ranker_only,
            prior_only=args.prior_only,
        )
        va = evaluate_loader(model, val_loader, device, dt)
        if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
            sched.step(va["minADE"])
        else:
            sched.step()
        score = _checkpoint_score(va, cfg.train.checkpoint_metric)
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in tr.items()}, **va,
               "checkpoint_score": score, "sec": round(time.time() - t0, 1)}
        row["auxiliary_temperature"] = epoch_loss_kwargs["all_mode_temperature"]
        history.append(row)
        skipped = int(tr.get("skipped_steps", 0.0))
        loss_v = tr.get("loss", float("nan"))
        print(
            f"epoch {epoch:02d}  loss={loss_v:.3f}  "
            f"val minADE={va['minADE']:.3f} minFDE={va['minFDE']:.3f}  "
            f"mlADE={va['mlADE']:.3f} score={score:.3f}  "
            f"cvADE={va['cvADE']:.3f}  skip={skipped}  {row['sec']:.1f}s",
            flush=True,
        )
        if not math.isfinite(loss_v) or not math.isfinite(va["minADE"]):
            print(
                f"non-finite metrics at epoch {epoch}; "
                f"stopping early (last.pt kept for diagnosis)",
                flush=True,
            )
            break
        improved = score < best
        if improved:
            best = score
            stale_epochs = 0
            torch.save({
                "arch": args.arch,
                "ablation": args.ablation,
                "ablation_flags": ablation_dict(cfg),
                "model": model.state_dict(),
                "cfg": model_kwargs(cfg.model, t_out=t_out, dt=dt),
                "epoch": epoch,
                "checkpoint_metric": cfg.train.checkpoint_metric,
                "checkpoint_score": score,
                "seed": int(cfg.train.seed),
                "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
                "ranker_only": bool(args.ranker_only),
                "prior_only": bool(args.prior_only),
                "trainable_modules": ranker_modules,
                "val": va,
            }, ckpt_file)
        else:
            stale_epochs += 1
        torch.save({
            "arch": args.arch,
            "ablation": args.ablation,
            "ablation_flags": ablation_dict(cfg),
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict(),
            "cfg": model_kwargs(cfg.model, t_out=t_out, dt=dt),
            "epoch": epoch,
            "best": best,
            "stale_epochs": stale_epochs,
            "seed": int(cfg.train.seed),
            "history": history,
            "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
            "ranker_only": bool(args.ranker_only),
            "prior_only": bool(args.prior_only),
            "trainable_modules": ranker_modules,
        }, last_file)
        patience = max(0, int(cfg.train.early_stopping_patience))
        if patience and stale_epochs >= patience:
            print(
                f"early stopping: no {cfg.train.checkpoint_metric} improvement "
                f"for {stale_epochs} epochs",
                flush=True,
            )
            break
    hist_path = out_dir / history_filename(args.arch)
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
        f"best val {cfg.train.checkpoint_metric} score={best:.4f}  "
        f"saved {ckpt_file}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
