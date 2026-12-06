"""No-training plans, resume protection and the shared scenario/result protocol."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from trapred.exp.run_tamba_adapted_baseline import (
    METRICS, RUN, evaluation_steps, main, summarize, training_arguments, verify_cases,
)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def cases(root, run_dir, scenario):
    for directory in (root / f'{scenario}_only_test_formal_k6', run_dir / f'{scenario}_only_test'):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f'{scenario}_cases.csv').write_text('sample_index,ego_id\n10,42\n', encoding='utf-8-sig')


def test_training_plan_keeps_architecture_paths_and_resume_state_separate(tmp_path):
    args = SimpleNamespace(epochs=50, patience=20, batch_size=4, grad_accum=8)
    run = tmp_path / RUN
    run.mkdir()
    arguments = training_arguments(Path('config.yaml'), run, args)
    assert arguments[arguments.index('--arch') + 1] == 'tamba_adapted'
    assert arguments[arguments.index('--run-name') + 1] == 'baseline-tamba-adapted-8s6s'
    assert '--resume' not in arguments
    (run / 'best_tamba_adapted.pt').touch()
    with pytest.raises(ValueError, match='refusing overwrite'):
        training_arguments(Path('config.yaml'), run, args)
    (run / 'last.pt').touch()
    assert '--resume' in training_arguments(Path('config.yaml'), run, args)


def test_evaluation_uses_existing_full_merge_congested_protocol_and_own_outputs(tmp_path):
    run = tmp_path / RUN
    steps = evaluation_steps(Path('config.yaml'), run, 4)
    assert {s[0] for s in steps} == {'20-all-val', '20-all-test', '21-merge-test', '21-congested-test'}
    for name, path, nested, arguments in steps:
        assert path.is_relative_to(run)
        if nested:
            assert f'Tamba-Adapted={run / "best_tamba_adapted.pt"}' in arguments
        if name == '21-merge-test':
            assert arguments[-4:] == ['--selection-unit', 'event', '--event-gap-steps', '80']


@pytest.mark.parametrize('scenario', ['merge', 'congested'])
def test_case_alignment_rejects_identity_changes(tmp_path, scenario):
    run = tmp_path / RUN
    cases(tmp_path, run, scenario)
    verify_cases(tmp_path, run, scenario)
    (run / f'{scenario}_only_test/{scenario}_cases.csv').write_text('sample_index,ego_id\n11,42\n', encoding='utf-8-sig')
    with pytest.raises(ValueError, match='differs'):
        verify_cases(tmp_path, run, scenario)


def test_scenario_summary_keeps_adapted_label_and_six_metrics(tmp_path):
    run = tmp_path / RUN
    metrics = {key: float(i + 1) for i, key in enumerate(METRICS)}
    write_json(run / 'metrics_test_tamba_adapted.json', metrics)
    write_json(tmp_path / 'top3loss-full-cumulative6/metrics_test_mat_cvae.json', metrics)
    for scenario in ('merge', 'congested'):
        cases(tmp_path, run, scenario)
        write_json(run / f'{scenario}_only_test/metrics_{scenario}_Tamba-Adapted.json', {'overall': metrics})
        write_json(tmp_path / f'{scenario}_only_test_formal_k6/metrics_{scenario}_Ours-Top3Loss-K6.json', {'overall': metrics})
    rows = summarize(tmp_path, run)
    assert sum(row['model'] == 'Tamba-Adapted' for row in rows) == 3
    report = (run / 'tamba_adapted_vs_baselines_three_scenarios.md').read_text(encoding='utf-8')
    assert 'not an official reproduction' in report and 'K=6' in report


@pytest.mark.parametrize('arguments', [['--epochs', '0'], ['--batch-size', '0'], ['--patience', '-1']])
def test_invalid_budgets_stop_before_execution(arguments):
    with pytest.raises(SystemExit):
        main(arguments)


def test_dry_run_never_launches_subprocess_or_creates_training_directory(monkeypatch, capsys):
    import trapred.exp.run_tamba_adapted_baseline as runner
    def forbidden(*_args, **_kwargs):
        raise AssertionError('Dry run must not launch a subprocess')
    monkeypatch.setattr(runner, 'run_step', forbidden)
    run = Path('outputs/MultiSiteRenminluV4') / RUN
    before = set(run.glob('*'))
    assert main(['--stage', 'Train', '--dry-run']) == 0
    assert set(run.glob('*')) == before
    plan = json.loads(capsys.readouterr().out)
    assert plan['official_reproduction'] is False
    assert plan['training'][1] == 'trapred.train'
    assert plan['evaluation'] == []


@pytest.mark.parametrize('table', ['proposed', 'baselines'])
def test_shared_tables_discover_completed_adapted_results(tmp_path, table):
    from trapred.eval.summarize_8s6s_baselines import main as baseline_main, MODELS
    from trapred.eval.summarize_proposed_comparison import main as proposed_main
    metrics = {key: float(i + 1) for i, key in enumerate(METRICS)}
    metrics['by_site'] = {'ExpresswayA': dict(metrics)}
    for relative, _ in MODELS.values():
        write_json(tmp_path / relative, metrics)
    write_json(tmp_path / 'top3loss-full-cumulative6/metrics_test_mat_cvae.json', metrics)
    write_json(tmp_path / RUN / 'metrics_test_tamba_adapted.json', metrics)
    if table == 'proposed':
        proposed_main(['--root', str(tmp_path)])
        path = tmp_path / 'simplified_main_vs_baselines_test_summary.csv'
    else:
        baseline_main(['--root', str(tmp_path), '--ours-run', 'top3loss-full-cumulative6'])
        path = tmp_path / 'baseline_8s6s_summary.csv'
    with path.open(encoding='utf-8-sig') as handle:
        row = next(row for row in csv.DictReader(handle) if row['architecture'] == 'tamba_adapted')
    assert row['model'] == 'Tamba-Adapted'
