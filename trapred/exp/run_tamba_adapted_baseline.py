"""Independent Tamba-Adapted baseline. Check is CPU-only; Train requires explicit launch."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from trapred.config import load_config
from trapred.exp.run_ndpnet_baseline import read_json, run_step, valid_metrics, METRICS


RUN = 'baseline-tamba-adapted-8s6s'
SCENARIOS = ('all', 'merge', 'congested')
BASELINES = {
    'Transformer': ('baseline-transformer-8s6s-v2', 'transformer'),
    'LSTM': ('baseline-lstm-8s6s-v2', 'lstm'),
    'LaneGCN': ('baseline-lanegcn-8s6s', 'lanegcn'),
    'HiVT': ('baseline-hivt-8s6s', 'hivt'),
    'CVAE': ('baseline-cvae-8s6s-v2', 'cvae'),
    'QCNet': ('baseline-qcnet-8s6s', 'qcnet'),
    'NDPNet': ('baseline-ndpnet-8s6s', 'ndpnet'),
    'EdgeVTP': ('baseline-edgevtp-8s6s', 'edgevtp'),
    'RRB_M': ('baseline-rrb-8s6s-k2', 'rrb'),
    'RRB-Adapted': ('baseline-rrb-adapted-wide-k2', 'rrb_adapted'),
}


def training_arguments(config, run_dir, args):
    arguments = ['-m', 'trapred.train', '--config', str(config), '--arch', 'tamba_adapted',
                 '--run-name', RUN, '--epochs', str(args.epochs),
                 '--early-stopping-patience', str(args.patience),
                 '--batch-size', str(args.batch_size), '--grad-accum', str(args.grad_accum),
                 '--attention-backend', 'math']
    if (run_dir / 'last.pt').is_file():
        arguments.append('--resume')
    elif (run_dir / 'best_tamba_adapted.pt').is_file():
        raise ValueError('Tamba-Adapted best checkpoint exists without last.pt; refusing overwrite')
    return arguments


def verify_cases(root, run_dir, scenario):
    """Compare complete manifests, including IDs and event selection metadata."""
    name = f'{scenario}_cases.csv'
    reference = root / f'{scenario}_only_test_formal_k6' / name
    if not reference.is_file():
        reference = root / f'{scenario}_only_test' / name
    actual = run_dir / f'{scenario}_only_test' / name
    with reference.open(encoding='utf-8-sig', newline='') as handle:
        expected = list(csv.DictReader(handle))
    with actual.open(encoding='utf-8-sig', newline='') as handle:
        observed = list(csv.DictReader(handle))
    if not expected or observed != expected:
        raise ValueError(f'{scenario}: Tamba-Adapted case manifest differs from baseline cases')
    print(f'[aligned] {scenario}: {len(observed)} identical cases', flush=True)


def evaluation_steps(config, run_dir, batch_size):
    """The same public evaluators and selection settings as existing baselines."""
    checkpoint = run_dir / 'best_tamba_adapted.pt'
    steps = []
    for split in ('val', 'test'):
        steps.append((f'20-all-{split}', run_dir / f'metrics_{split}_tamba_adapted.json', False, [
            '-m', 'trapred.evaluate', '--config', str(config), '--arch', 'tamba_adapted',
            '--run-name', RUN, '--split', split, '--batch-size', str(batch_size),
            '--attention-backend', 'math', '--disable-mha-fastpath',
        ]))
    for scenario in ('merge', 'congested'):
        output = run_dir / f'{scenario}_only_test'
        arguments = [
            '-m', f'trapred.evaluate_{scenario}_only', '--config', str(config),
            '--split', 'test', '--model', f'Tamba-Adapted={checkpoint}',
            '--batch-size', str(batch_size), '--attention-backend', 'math',
            '--output-dir', str(output),
        ]
        if scenario == 'merge':
            arguments += ['--selection-unit', 'event', '--event-gap-steps', '80']
        steps.append((f'21-{scenario}-test', output / f'metrics_{scenario}_Tamba-Adapted.json',
                      True, arguments))
    return steps


def summarize(root, run_dir):
    """Keep Tamba-Adapted's comparison artifacts inside its own run directory."""
    rows = []
    labels = {'all': 'All scenarios', 'merge': 'Merge area', 'congested': 'Congested area'}
    for scenario in SCENARIOS:
        if scenario == 'all':
            own_path = run_dir / 'metrics_test_tamba_adapted.json'
            candidates = {'Proposed': root / 'top3loss-full-cumulative6/metrics_test_mat_cvae.json',
                          **{name: root / run / f'metrics_test_{arch}.json'
                             for name, (run, arch) in BASELINES.items()},
                          'CV': root / 'metrics_test_cv.json'}
            data = {name: read_json(path) for name, path in candidates.items() if path.is_file()}
        else:
            verify_cases(root, run_dir, scenario)
            own_path = run_dir / f'{scenario}_only_test/metrics_{scenario}_Tamba-Adapted.json'
            data = {}
            report = root / f'{scenario}_only_test/{scenario}_only_report.json'
            if report.is_file():
                data.update({name: result['overall'] for name, result in read_json(report)['results'].items()
                             if name in (*BASELINES, 'CV')})
            for name, (run, _) in BASELINES.items():
                path = root / run / f'{scenario}_only_test/metrics_{scenario}_{name}.json'
                if path.is_file():
                    data[name] = read_json(path)['overall']
            proposed = root / f'{scenario}_only_test_formal_k6/metrics_{scenario}_Ours-Top3Loss-K6.json'
            if proposed.is_file():
                data['Proposed'] = read_json(proposed)['overall']
        if not valid_metrics(own_path, nested=scenario != 'all'):
            raise ValueError(f'Tamba-Adapted {scenario} metrics are missing or non-finite: {own_path}')
        own = read_json(own_path)
        data['Tamba-Adapted'] = own if scenario == 'all' else own['overall']
        for name, metrics in data.items():
            values = {key: float(metrics.get(key, metrics.get(
                {'top3ADE': 'minADE', 'top3FDE': 'minFDE'}.get(key, key)))) for key in METRICS}
            if not all(math.isfinite(v) for v in values.values()):
                raise ValueError(f'Non-finite comparison metrics: {scenario}/{name}')
            rows.append({'scenario': labels[scenario], 'model': name, **values})
    output = run_dir / 'tamba_adapted_vs_baselines_three_scenarios'
    with output.with_suffix('.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['scenario', 'model', *METRICS])
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Tamba-Adapted and baseline comparison', '',
             'Shared four-site test split, 8 s history and 6 s future at 10 Hz. Errors are in metres.',
             'Tamba-Adapted is an independent paper-inspired implementation with K=6; it is not an official reproduction.',
             'Comparison rows include available completed baseline results.', '']
    for label in labels.values():
        lines += [f'## {label}', '', '| Model | ' + ' | '.join(METRICS) + ' |',
                  '|---|' + '---:|' * len(METRICS)]
        for row in rows:
            if row['scenario'] == label:
                lines.append('| ' + row['model'] + ' | ' + ' | '.join(f'{row[k]:.3f}' for k in METRICS) + ' |')
        lines.append('')
    output.with_suffix('.md').write_text('\n'.join(lines), encoding='utf-8')
    print('comparison ->', output.with_suffix('.csv'), flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('Check', 'All', 'Train', 'Evaluate', 'Summary'), default='Train')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--grad-accum', type=int, default=8)
    parser.add_argument('--skip-tests', action='store_true')
    parser.add_argument('--reevaluate', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='Print the plan without running commands or writing experiment files')
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.grad_accum) < 1 or args.patience < 0:
        parser.error('epochs, batch size and accumulation must be positive; patience must be non-negative')
    repo = Path(__file__).resolve().parents[2]
    os.chdir(repo)
    os.environ['PYTHONUTF8'] = '1'
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, 'reconfigure', None)
        if callable(reconfigure):
            reconfigure(encoding='utf-8', errors='replace')
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('MKL_NUM_THREADS', '4')
    config = repo / 'configs/tamba_adapted_baseline.yaml'
    cfg = load_config(config)
    root = cfg.out_path
    run_dir = root / RUN
    logs = root / 'tamba_adapted_baseline_logs'
    meta_path = root / 'cache/meta.json'
    meta = read_json(meta_path)
    from trapred.data.dataset import _validate_existing_cache
    _validate_existing_cache({'meta': meta_path}, cfg)
    if (meta.get('t_in'), meta.get('t_out'), meta.get('configured_sites')) != (
        80, 60, [s.name for s in cfg.site_configs]
    ):
        raise ValueError('Tamba-Adapted requires the existing four-site 8s->6s cache')
    if args.dry_run:
        plan = {'stage': args.stage, 'run_dir': str(run_dir),
                'training': training_arguments(config, run_dir, args) if args.stage in ('Train', 'All') else None,
                'evaluation': [arguments for _, _, _, arguments in evaluation_steps(config, run_dir, args.batch_size)]
                if args.stage in ('Evaluate', 'All') else [],
                'official_reproduction': False}
        print(json.dumps(plan, indent=2), flush=True)
        return 0
    logs.mkdir(parents=True, exist_ok=True)
    if args.stage == 'Check':
        import torch
        from trapred.models.factory import build_model
        torch.set_num_threads(2)
        model = build_model('tamba_adapted', t_out=60, dt=.1, model=cfg.model)
        metadata = model.implementation_metadata()
        metadata['check_device'] = 'cpu'
        metadata['training_started'] = False
        (logs / 'model_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        print(json.dumps(metadata, indent=2), flush=True)
        del model
        if not args.skip_tests:
            run_step('01-tests', ['-m', 'pytest', 'tests/test_tamba_adapted.py', 'tests/test_tamba_adapted_workflow.py',
                     '-q', '--basetemp', str(root / 'tamba_adapted_launch_pytest_tmp'), '-p', 'no:cacheprovider'], logs)
        return 0
    sources = [repo / 'trapred/models/tamba.py']
    signature = {
        'experiment': 'tamba-independent-vehicle-map-prefix-scan-k6-v1',
        'epochs': args.epochs, 'patience': args.patience, 'seed': cfg.train.seed,
        'batch_size': args.batch_size, 'grad_accum': args.grad_accum,
        'tamba_config': asdict(cfg.model.tamba),
        'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(),
        'cache_metadata_sha256': hashlib.sha256(meta_path.read_bytes()).hexdigest(),
        'source_sha256': {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    signature_path = run_dir / '.tamba_adapted_experiment.json'
    if signature_path.is_file():
        if read_json(signature_path) != signature:
            raise ValueError('Tamba-Adapted run configuration changed; refusing incompatible resume')
    elif run_dir.exists() and any(run_dir.glob('*.pt')):
        raise ValueError('Tamba-Adapted checkpoint has no experiment signature; refusing overwrite')
    elif args.stage in ('All', 'Train'):
        run_dir.mkdir(parents=True, exist_ok=True)
        signature_path.write_text(json.dumps(signature, indent=2), encoding='utf-8')
    else:
        raise FileNotFoundError(f'Train Tamba-Adapted first: {signature_path}')
    checkpoint = run_dir / 'best_tamba_adapted.pt'
    marker = run_dir / '.train_complete'
    if args.stage in ('All', 'Train'):
        if not args.skip_tests:
            run_step('01-tests', ['-m', 'pytest', 'tests/test_tamba_adapted.py', 'tests/test_tamba_adapted_workflow.py',
                     '-q', '--basetemp', str(root / 'tamba_adapted_launch_pytest_tmp'), '-p', 'no:cacheprovider'], logs)
        if not (marker.is_file() and checkpoint.is_file()):
            arguments = training_arguments(config, run_dir, args)
            run_step('10-train-tamba_adapted', arguments, logs)
            import torch
            last = torch.load(run_dir / 'last.pt', map_location='cpu', weights_only=False)
            history = read_json(run_dir / 'history_tamba_adapted.json')
            if not checkpoint.is_file() or not history or not all(
                math.isfinite(float(history[-1][key])) for key in ('train_loss', *METRICS)
            ):
                raise RuntimeError('Tamba-Adapted training did not produce finite checkpoint/history')
            finished = last['epoch'] >= args.epochs or (
                args.patience > 0 and last.get('stale_epochs', 0) >= args.patience)
            if not finished:
                raise RuntimeError('Tamba-Adapted stopped before budget/early stopping; inspect logs')
            marker.write_text(json.dumps({'epoch': last['epoch'], **signature}, indent=2), encoding='utf-8')
        else:
            print('[skip] Tamba-Adapted training complete', flush=True)
    if args.stage in ('All', 'Evaluate'):
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        for name, path, nested, arguments in evaluation_steps(config, run_dir, args.batch_size):
            report_exists = not nested or (path.parent / f'{name.split("-")[1]}_only_report.json').is_file()
            if args.reevaluate or not valid_metrics(path, nested=nested) or not report_exists:
                run_step(name, arguments, logs)
            else:
                print(f'[skip] {name} metrics complete', flush=True)
            if nested:
                verify_cases(root, run_dir, name.split('-')[1])
    if args.stage in ('All', 'Evaluate', 'Summary'):
        summarize(root, run_dir)
        # Standard tables discover Tamba-Adapted only after its own evaluations finish.
        run_step('30-baseline-summary', ['-m', 'trapred.eval.summarize_proposed_comparison', '--root', str(root)], logs)
        run_step('31-baseline-table', ['-m', 'trapred.eval.summarize_8s6s_baselines', '--root', str(root),
                                     '--ours-run', 'top3loss-full-cumulative6'], logs)
        run_step('32-model-complexity', ['-m', 'trapred.eval.summarize_model_complexity', '--root', str(root),
                                       '--output-dir', str(root / 'model_complexity_current')], logs)
    print('Tamba-Adapted baseline stage complete.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
