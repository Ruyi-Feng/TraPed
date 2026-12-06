"""Train, evaluate, and time the five-width decoder ablation on the four-site cache."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import torch

from fig.comparison.metric_charts import plot_decoder_scaling as plot_results
from trapred.ablations import apply_ablation
from trapred.eval.benchmark_inference import main as benchmark, write_csv
from trapred.config import Cfg, load_config
from trapred.data.dataset import SceneDataset
from trapred.models.factory import build_model, ckpt_path, model_kwargs, torch_load


REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "outputs/MultiSiteRenminluV4"
OUTPUT = ROOT / "decoder_scaling"
REFERENCE = "top3loss-full-cumulative6"
BASE_CONFIG = ROOT / REFERENCE / "config.yaml"
ARCH = "mat_cvae"
TIERS = ((0.25, 44, 261619), (0.50, 60, 470867), (0.80, 80, 818107),
         (1.25, 100, 1260547), (2.04, 128, 2039899))
DECODERS = {
    "no-residual": ("no_residual", None),
    "direct-residual": ("no_cumulative_residual", "k6-formal-ablation-no-cumulative-residual"),
    "cumulative-residual": ("full", REFERENCE),
}
ACCURACY = ("mlADE", "mlFDE", "minADE", "minFDE")
MAE = ("longitudinalMAE", "lateralMAE", "speedMAE")
SCENARIO_METRICS = ("minADE", "mlADE", "minFDE", "mlFDE", "lateralMAE", "longitudinalMAE")
TIMINGS = ("mean_ms_per_batch", "median_ms_per_batch", "p95_ms_per_batch",
           "amortized_ms_per_scene", "scenes_per_second", "round_mean_std_ms", "timed_batches")


@dataclass(frozen=True)
class Condition:
    target_m: float
    width: int
    parameters: int
    decoder: str

    @property
    def name(self) -> str:
        return f"d{self.width:03d}-{self.decoder}"

    @property
    def run(self) -> str:
        return f"decoder_scaling/runs/{self.name}"

    @property
    def source_run(self) -> str:
        reference = DECODERS[self.decoder][1]
        return reference if self.width == 128 and reference else self.run

    @property
    def ablation(self) -> str:
        return DECODERS[self.decoder][0]

    def config(self) -> Cfg:
        cfg = load_config(BASE_CONFIG)
        cfg.model.d_model = self.width
        apply_ablation(cfg, self.ablation)
        return cfg

    @property
    def metrics_path(self) -> Path:
        return ROOT / self.run / f"metrics_test_{ARCH}.json"

    @property
    def evaluation_stamp(self) -> Path:
        return self.metrics_path.with_suffix(".checkpoint.sha256")


CONDITIONS = [Condition(target, width, parameters, decoder)
              for target, width, parameters in TIERS for decoder in DECODERS]


def run_module(module: str, *args: str) -> None:
    print(f"\n[{module}] {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, "-u", "-m", module, *args], cwd=REPO, check=True)


def verify_checkpoint(condition: Condition) -> Path:
    run_dir = ROOT / condition.source_run
    expected = condition.config()
    if load_config(run_dir / "config.yaml") != expected:
        raise ValueError(f"Saved config differs from the approved recipe: {run_dir}")
    path = ckpt_path(run_dir, ARCH)
    saved = torch_load(path, "cpu")
    settings = model_kwargs(expected.model, t_out=60, dt=0.1)
    if (saved["arch"] != ARCH or saved["seed"] != expected.train.seed
            or any(saved["cfg"].get(key) != value for key, value in settings.items()
                   if not key.endswith("_config"))
            or sum(t.numel() for t in saved["model"].values()) != condition.parameters):
        raise ValueError(f"Checkpoint differs from the approved model: {path}")
    return path


def completed(last: Path, cfg: Cfg) -> bool:
    if not last.is_file():
        return False
    state = torch_load(last, "cpu")
    patience = cfg.train.early_stopping_patience
    return state["epoch"] >= cfg.train.epochs or (patience > 0 and state["stale_epochs"] >= patience)


def train(condition: Condition) -> None:
    if condition.source_run != condition.run:
        print(f"[reuse] {condition.name}: {condition.source_run}", flush=True)
        return

    cfg = condition.config()
    run_dir = ROOT / condition.run
    last = run_dir / "last.pt"
    best = ckpt_path(run_dir, ARCH)
    saved_config = run_dir / "config.yaml"
    if saved_config.is_file() and load_config(saved_config) != cfg:
        raise ValueError(f"Existing training config differs from the approved recipe: {run_dir}")
    if completed(last, cfg):
        verify_checkpoint(condition)
        print(f"[skip] {condition.name}: training completed", flush=True)
        return
    if best.is_file() and not last.is_file():
        raise RuntimeError(f"Found a best checkpoint without resume state: {run_dir}")

    args = ["--config", str(BASE_CONFIG), "--arch", ARCH, "--run-name", condition.run,
            "--d-model", str(condition.width), "--ablation", condition.ablation,
            "--attention-backend", "auto", "--amp-dtype", "auto"]
    if last.is_file():
        args.append("--resume")
    run_module("trapred.train", *args)
    if not completed(last, cfg):
        raise RuntimeError(f"Training stopped before the epoch or early-stopping limit: {run_dir}")
    verify_checkpoint(condition)


def read_accuracy(path: Path) -> dict[str, float]:
    values = json.loads(path.read_text(encoding="utf-8"))
    result = {key: float(values[key]) for key in ACCURACY}
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError(f"Non-finite prediction metrics: {path}")
    return result


def evaluation_is_current(condition: Condition, checkpoint_hash: str) -> bool:
    try:
        if condition.evaluation_stamp.read_text(encoding="ascii").strip() != checkpoint_hash:
            return False
        read_accuracy(condition.metrics_path)
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return False
    return True


def evaluate(condition: Condition) -> None:
    if condition.source_run == condition.run:
        if not completed(ROOT / condition.run / "last.pt", condition.config()):
            raise RuntimeError(f"Complete training first: {condition.name}")
    checkpoint = verify_checkpoint(condition)
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if evaluation_is_current(condition, checkpoint_hash):
        print(f"[skip] {condition.name}: test metrics match the checkpoint", flush=True)
        return

    for batch_size in (4, 2, 1):
        try:
            run_module("trapred.evaluate", "--config", str(BASE_CONFIG), "--arch", ARCH,
                       "--run-name", condition.run, "--ckpt", str(checkpoint),
                       "--split", "test", "--batch-size", str(batch_size),
                       "--attention-backend", "math", "--disable-mha-fastpath")
            break
        except subprocess.CalledProcessError:
            if batch_size == 1:
                raise
            print("[retry] evaluation with a smaller batch", flush=True)
    read_accuracy(condition.metrics_path)
    condition.evaluation_stamp.write_text(checkpoint_hash + "\n", encoding="ascii")


def validation_history(condition: Condition) -> list[dict]:
    path = ROOT / condition.source_run / "last.pt"
    history = torch_load(path, "cpu")["history"]
    if not history or any(
        row["epoch"] != epoch or not math.isfinite(row["checkpoint_score"])
        or not math.isfinite(row["sec"]) or row["sec"] < 0
        for epoch, row in enumerate(history, start=1)
    ):
        raise ValueError(f"Invalid validation history: {path}")
    return history


def convergence_summary(history: list[dict], threshold: float) -> dict:
    best = min(history, key=lambda row: row["checkpoint_score"])
    first = next((row["epoch"] for row in history if row["checkpoint_score"] <= threshold), None)
    return {
        "trained_epochs": len(history),
        "best_validation_epoch": best["epoch"],
        "best_validation_score": best["checkpoint_score"],
        "direct_residual_best_validation_score": threshold,
        "first_epoch_at_direct_best": first,
        "hours_to_direct_best": (
            sum(row["sec"] for row in history[:first]) / 3600 if first is not None else None
        ),
    }


def summarize(conditions: list[Condition], timings_dir: Path) -> None:
    with (timings_dir / "inference_speed.csv").open(encoding="utf-8-sig", newline="") as handle:
        timings = {row["model"]: row for row in csv.DictReader(handle)}
    metadata = json.loads((timings_dir / "metadata.json").read_text(encoding="utf-8"))
    histories = {condition.name: validation_history(condition) for condition in conditions}
    thresholds = {
        c.width: min(row["checkpoint_score"] for row in histories[c.name])
        for c in conditions if c.decoder == "direct-residual"
    }
    rows = []
    for condition in conditions:
        time = timings[condition.name]
        if int(time["parameters"]) != condition.parameters:
            raise ValueError(f"Unexpected parameter count in timing results: {condition.name}")
        recorded = metadata["models"][condition.name]
        if not evaluation_is_current(condition, recorded["checkpoint_sha256"]):
            raise ValueError(f"The benchmark and the test metrics used different checkpoints: {condition.name}")
        rows.append({
            "target_m": condition.target_m, "d_model": condition.width, "decoder": condition.decoder,
            "parameters": condition.parameters, "checkpoint_run": condition.source_run,
            "checkpoint_epoch": recorded["checkpoint_epoch"], "checkpoint_sha256": recorded["checkpoint_sha256"],
            **read_accuracy(condition.metrics_path),
            **convergence_summary(histories[condition.name], thresholds[condition.width]),
            "gpu": metadata["gpu"], "batch_size": int(time["batch_size"]),
            **{key: float(time[key]) for key in TIMINGS if key != "timed_batches"},
            "timed_batches": int(time["timed_batches"]),
        })
    write_csv(timings_dir / "decoder_scaling.csv", rows)
    plot_results(rows, timings_dir / "decoder_scaling.png")
    print(f"\nResults: {timings_dir / 'decoder_scaling.csv'}", flush=True)


def verify_accuracy(row: dict, metrics: dict) -> None:
    for key in ACCURACY:
        if not math.isclose(float(row[key]), float(metrics[key]), rel_tol=0, abs_tol=0.001):
            raise ValueError(f"{row['checkpoint_run']}: {key} differs from the original evaluation")


def extend_summary_with_mae(ds: SceneDataset, *, scenarios: bool = False) -> None:
    import numpy as np
    from torch.utils.data import Subset

    from trapred.eval.evaluate_k6_ablation_metrics import sample_metrics
    from trapred.eval.evaluate_top1_diagnostics import infer
    from trapred.models.attention import configure_attention_backend
    from trapred.models.factory import load_model_from_ckpt
    from trapred.eval.horizon_errors import digest, manifest_indices

    completed_tables = sorted((OUTPUT / "inference_benchmarks").glob("*/decoder_scaling.csv"))
    if not completed_tables:
        raise FileNotFoundError("Run the inference benchmark before the supplementary evaluation.")
    table = completed_tables[-1]
    with table.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    conditions = {(str(c.width), c.decoder): c for c in CONDITIONS}
    if len(rows) != len(conditions) or {(r["d_model"], r["decoder"]) for r in rows} != set(conditions):
        raise ValueError(f"Expected the complete decoder scaling matrix: {table}")

    cache_hash = digest(ROOT / "cache" / "meta.json")
    test_hash = hashlib.sha256(np.asarray(ds.index, dtype=np.int64).tobytes()).hexdigest()
    subsets = {"all": np.arange(len(ds))}
    manifest_hashes = {}
    if scenarios:
        subsets = {}
        for scope in ("merge", "congested"):
            manifest = ROOT / f"{scope}_only_test_formal_k6" / f"{scope}_cases.csv"
            subsets[scope] = manifest_indices(ds, manifest)
            manifest_hashes[scope] = digest(manifest)
    selected = np.unique(np.concatenate(list(subsets.values())))
    subset_positions = {scope: np.searchsorted(selected, indices) for scope, indices in subsets.items()}
    metric_keys = SCENARIO_METRICS if scenarios else MAE

    reference_dir = ROOT / "k6_formal_ablation_seven_metrics"
    references = {scope: {} for scope in ("all", *manifest_hashes)}
    if (reference_dir / "protocol.json").is_file():
        protocol = json.loads((reference_dir / "protocol.json").read_text(encoding="utf-8"))
        metric_hash = digest(REPO / "trapred/eval/evaluate_top1_diagnostics.py")
        for scope in references:
            path = reference_dir / f"ablation_seven_metrics_{scope}.csv"
            recorded_manifest = protocol.get("subset_manifests", {}).get(scope, {}).get("reference_sha256")
            if not path.is_file() or (scope != "all" and recorded_manifest != manifest_hashes[scope]):
                continue
            count = len(ds) if scope == "all" else len(subsets[scope])
            with path.open(encoding="utf-8-sig", newline="") as handle:
                for reference in csv.DictReader(handle):
                    model = protocol["models"].get(reference["variant"], {})
                    if (reference["scenario"] == scope and int(reference["n_samples"]) == count
                            and model.get("cache_metadata") == cache_hash and model.get("test_indices_sha256") == test_hash
                            and model.get("top1_metric_source_sha256") == metric_hash
                            and model.get("fp32") and model.get("attention_backend") == "math"
                            and model.get("mha_fastpath") is False):
                        references[scope][model["checkpoint_sha256"]] = reference

    progress_path = table.with_name("scenario_progress.json" if scenarios else "mae_progress.json")
    signature = {"cache_sha256": cache_hash, "test_indices_sha256": test_hash, "table_sha256": digest(table)}
    if scenarios:
        signature["scenario_manifest_sha256"] = manifest_hashes
    progress = {"signature": signature, "metrics": {}}
    if progress_path.is_file():
        saved = json.loads(progress_path.read_text(encoding="utf-8"))
        if saved["signature"] == signature:
            progress = saved

    dt = 1 / float(ds.meta["fps"])
    cache_indices = np.asarray(ds.index)[selected]
    gt, valid = ds.future[cache_indices], ds.future_valid[cache_indices]
    origin = ds.agents[cache_indices, 0, -1, :2]
    dataset = Subset(ds, selected.tolist()) if scenarios else ds
    device = torch.device("cuda:0")
    configure_attention_backend("math")
    torch.backends.mha.set_fastpath_enabled(False)
    output_rows = {scope: [] for scope in subsets}
    for row in rows:
        condition = conditions[row["d_model"], row["decoder"]]
        checkpoint = ckpt_path(ROOT / condition.source_run, ARCH)
        checkpoint_hash = digest(checkpoint)
        if row["checkpoint_run"] != condition.source_run or row["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError(f"Benchmark checkpoint differs from current checkpoint: {checkpoint}")
        full_reference = references["all"].get(checkpoint_hash)
        stored = progress["metrics"].get(condition.name)
        if stored is not None:
            values = stored if scenarios else {"all": stored}
            print(f"[skip] {condition.name}: supplementary metrics already measured", flush=True)
        elif full_reference is not None and all(checkpoint_hash in references[scope] for scope in subsets):
            verify_accuracy(row, full_reference)
            values = {scope: {key: float(references[scope][checkpoint_hash][key]) for key in metric_keys}
                      for scope in subsets}
            print(f"[reuse] {condition.name}: verified supplementary metrics", flush=True)
        else:
            print(f"[evaluate] {condition.name}: {len(dataset):,} test samples", flush=True)
            model = load_model_from_ckpt(checkpoint, device).eval()
            pred, dist, scores = infer(model, dataset, device, batch_size=4)
            del model
            torch.cuda.empty_cache()
            per_sample = sample_metrics(pred, dist, scores, gt, valid, dt, origin)
            if not scenarios:
                verify_accuracy(row, {key: float(per_sample[key].mean()) for key in ACCURACY})
            if digest(checkpoint) != checkpoint_hash:
                raise RuntimeError(f"Checkpoint changed during evaluation: {checkpoint}")
            values = {scope: {key: float(per_sample[key][positions].mean()) for key in metric_keys}
                      for scope, positions in subset_positions.items()}
        for scope, metrics in values.items():
            if not all(math.isfinite(metrics[key]) for key in metric_keys):
                raise ValueError(f"Non-finite metrics for {condition.name}/{scope}")
            if scenarios:
                identity = ("target_m", "d_model", "decoder", "parameters", "checkpoint_run", "checkpoint_epoch", "checkpoint_sha256")
                output_rows[scope].append({"scenario": scope, "n_samples": len(subsets[scope]),
                                           **{key: row[key] for key in identity}, **metrics})
            else:
                output_rows[scope].append({**row, **metrics})
        if stored is None:
            progress["metrics"][condition.name] = values if scenarios else values["all"]
            temporary = progress_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(progress, indent=2), encoding="utf-8")
            temporary.replace(progress_path)

    for scope, results in output_rows.items():
        name = f"decoder_scaling_{scope}.csv" if scenarios else "decoder_scaling_with_mae.csv"
        output = table.with_name(name)
        temporary = output.with_suffix(".tmp")
        write_csv(temporary, results)
        temporary.replace(output)
        print(f"\nResults: {output}", flush=True)


def run_stages(stage: str) -> None:
    if stage in ("all", "train"):
        for condition in CONDITIONS:
            train(condition)
    if stage in ("all", "evaluate"):
        for condition in CONDITIONS:
            evaluate(condition)
    if stage in ("all", "benchmark"):
        for condition in CONDITIONS:
            checkpoint = verify_checkpoint(condition)
            if not evaluation_is_current(condition, hashlib.sha256(checkpoint.read_bytes()).hexdigest()):
                raise RuntimeError(f"Evaluate the current checkpoint before benchmarking: {condition.name}")
        specs = [(c.name, c.source_run, ARCH) for c in CONDITIONS]
        timings_dir = benchmark([], model_specs=specs, output_root=OUTPUT / "inference_benchmarks")
        summarize(CONDITIONS, timings_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plan", "all", "train", "evaluate", "benchmark", "mae", "scenarios"), default="all")
    args = parser.parse_args(argv)

    base = load_config(BASE_CONFIG)
    if (REPO / base.out_path != ROOT or base.model.n_modes != 6 or base.model.nhead != 4
            or base.model.ffn_mult != 4 or base.model.d_model != 128
            or base.train.batch_size != 4 or base.train.grad_accum != 8
            or not base.train.amp or base.train.num_workers != 0 or base.train.checkpoint_metric != "reliable"
            or base.model.structured_intent or base.model.constrained_decoder
            or (base.model.n_temporal_layers, base.model.n_social_layers,
                base.model.n_map_layers, base.model.n_decoder_layers) != (2, 2, 1, 1)):
        raise ValueError(f"Proposed config no longer matches the approved matrix: {BASE_CONFIG}")
    for condition in CONDITIONS:
        if condition.source_run != condition.run:
            verify_checkpoint(condition)
    if args.stage == "plan":
        torch.set_num_threads(1)
        for condition in CONDITIONS:
            model = build_model(ARCH, t_out=60, dt=0.1, model=condition.config().model)
            parameters = sum(p.numel() for p in model.parameters())
            if parameters != condition.parameters:
                raise ValueError(f"Unexpected parameter count for {condition.name}: {parameters}")
            action = "train" if condition.source_run == condition.run else f"reuse {condition.source_run}"
            print(f"{condition.name:25} {parameters:>9,} ({action})")
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("Run this experiment with a CUDA-enabled PyTorch environment.")
    cache = SceneDataset(ROOT / "cache", "test")
    if (cache.meta["t_in"], cache.meta["t_out"], cache.meta["fps"], cache.site_names) != (
            80, 60, 10, ["ExpresswayA", "FreewayD", "FreewayC", "Renminlu"]):
        raise ValueError(f"Expected the four-site 8 s to 6 s cache: {ROOT / 'cache'}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".lock").open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Could not lock the decoder scaling experiment: {OUTPUT}") from error
        if args.stage in ("mae", "scenarios"):
            extend_summary_with_mae(cache, scenarios=args.stage == "scenarios")
        else:
            del cache
            run_stages(args.stage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
