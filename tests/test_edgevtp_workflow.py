"""Ensure isolated output paths and aligned evaluation in all three scenarios."""
import csv
import json
from pathlib import Path

import pytest

from trapred.exp.run_edgevtp_baseline import (
    METRICS, RUN, SCENARIOS, evaluation_steps, main, summarize, verify_cases,
)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def cases(root, run_dir, scenario):
    for directory in (root / f'{scenario}_only_test_formal_k6', run_dir / f'{scenario}_only_test'):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f'{scenario}_cases.csv').write_text('sample_index,ego_id\n10,42\n', encoding='utf-8-sig')


def test_evaluation_plan_covers_all_three_scenarios_and_isolates_outputs(tmp_path):
    run_dir = tmp_path / RUN
    steps = evaluation_steps(Path('configs/edgevtp_baseline.yaml'), run_dir, 64)
    assert len(steps) == 4
    assert {name for name, *_ in steps} == {'20-all-val', '20-all-test', '21-merge-test', '21-congested-test'}
    for name, path, nested, arguments in steps:
        assert path.is_relative_to(run_dir)
        assert arguments[arguments.index('--batch-size') + 1] == '64'
        if nested:
            assert arguments[arguments.index('--output-dir') + 1].startswith(str(run_dir))
            assert f'EdgeVTP={run_dir / "best_edgevtp.pt"}' in arguments
        if name == '21-merge-test':
            assert arguments[-4:] == ['--selection-unit', 'event', '--event-gap-steps', '80']


@pytest.mark.parametrize('scenario', ['merge', 'congested'])
def test_alignment_checks_identity_not_only_case_count(tmp_path, scenario):
    run_dir = tmp_path / RUN
    cases(tmp_path, run_dir, scenario)
    verify_cases(tmp_path, run_dir, scenario)
    actual = run_dir / f'{scenario}_only_test/{scenario}_cases.csv'
    actual.write_text('sample_index,ego_id\n11,42\n', encoding='utf-8-sig')
    with pytest.raises(ValueError, match='differs'):
        verify_cases(tmp_path, run_dir, scenario)


def test_summary_uses_six_metrics_for_three_scenarios_in_own_directory(tmp_path):
    run_dir = tmp_path / RUN
    metrics = {key: float(i+1) for i, key in enumerate(METRICS)}
    write_json(run_dir / 'metrics_test_edgevtp.json', metrics)
    for scenario in SCENARIOS[1:]:
        cases(tmp_path, run_dir, scenario)
        write_json(run_dir / f'{scenario}_only_test/metrics_{scenario}_EdgeVTP.json', {'overall': metrics})
        write_json(tmp_path / f'{scenario}_only_test_formal_k6/metrics_{scenario}_Ours-Top3Loss-K6.json', {'overall': metrics})
    write_json(tmp_path / 'top3loss-full-cumulative6/metrics_test_mat_cvae.json', metrics)
    rows = summarize(tmp_path, run_dir)
    assert sum(row['model'] == 'EdgeVTP' for row in rows) == 3
    assert sum(row['model'] == 'Proposed' for row in rows) == 3
    with (run_dir / 'edgevtp_vs_baselines_three_scenarios.csv').open(encoding='utf-8-sig') as handle:
        assert csv.DictReader(handle).fieldnames == ['scenario', 'model', *METRICS]
    assert 'K=1' in (run_dir / 'edgevtp_vs_baselines_three_scenarios.md').read_text(encoding='utf-8')
    write_json(run_dir / 'metrics_test_edgevtp.json', {**metrics, 'minADE': float('nan')})
    with pytest.raises(ValueError, match='non-finite'):
        summarize(tmp_path, run_dir)


@pytest.mark.parametrize('arguments', [['--epochs', '0'], ['--batch-size', '0'], ['--patience', '-1']])
def test_invalid_budget_rejected_before_any_run_mutation(arguments):
    with pytest.raises(SystemExit):
        main(arguments)


def test_complexity_plot_accepts_edgevtp_single_output(tmp_path):
    from trapred.eval.summarize_model_complexity import plot
    rows = [{'model': 'EdgeVTP', 'family': 'baseline', 'parameters_million': 1.46,
             'minFDE': 5.0}]
    png, pdf = tmp_path / 'complexity.png', tmp_path / 'complexity.pdf'
    plot(rows, png, pdf)
    assert png.is_file() and pdf.is_file()


@pytest.mark.parametrize('table', ['proposed', 'baselines'])
def test_standard_comparison_tables_discover_completed_edgevtp(tmp_path, table):
    from trapred.eval.summarize_8s6s_baselines import main as baseline_main, MODELS
    from trapred.eval.summarize_proposed_comparison import main as proposed_main
    metrics = {key: float(i+1) for i, key in enumerate(METRICS)}
    metrics['by_site'] = {'ExpresswayA': dict(metrics)}
    for relative, _ in MODELS.values():
        write_json(tmp_path / relative, metrics)
    write_json(tmp_path / 'top3loss-full-cumulative6/metrics_test_mat_cvae.json', metrics)
    write_json(tmp_path / RUN / 'metrics_test_edgevtp.json', metrics)
    if table == 'proposed':
        proposed_main(['--root', str(tmp_path)])
        path = tmp_path / 'simplified_main_vs_baselines_test_summary.csv'
    else:
        baseline_main(['--root', str(tmp_path), '--ours-run', 'top3loss-full-cumulative6'])
        path = tmp_path / 'baseline_8s6s_summary.csv'
    with path.open(encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    edgevtp = next(row for row in rows if row['architecture'] == 'edgevtp')
    assert edgevtp['model'].startswith('EdgeVTP')
    assert edgevtp['minADE'] == str(metrics['minADE'])
    if table == 'proposed':
        assert edgevtp['modes'] == '1'
