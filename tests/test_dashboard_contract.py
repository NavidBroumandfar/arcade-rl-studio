from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_dashboard_keeps_checkpoint_and_random_evaluations_separate() -> None:
    source = (ROOT / "src/arcade_rl/web/static/app.js").read_text(encoding="utf-8")

    assert 'String(evaluation.policy).toLowerCase() === "checkpoint"' in source
    assert "preferred ? [preferred] : []" in source
    assert "comparison (separate evaluation)" in source


def test_dashboard_reads_imported_training_step_budget() -> None:
    source = (ROOT / "src/arcade_rl/web/static/app.js").read_text(encoding="utf-8")

    assert "run.spec?.training?.total_steps" in source


def test_dashboard_exposes_registered_checkpoint_comparison_controls() -> None:
    markup = (ROOT / "src/arcade_rl/web/static/index.html").read_text(encoding="utf-8")
    source = (ROOT / "src/arcade_rl/web/static/app.js").read_text(encoding="utf-8")

    for fragment in (
        'id="comparison-panel"',
        'id="left-evaluation"',
        'id="right-evaluation"',
        'id="compare-button"',
        'id="comparison-status"',
        'id="comparison-result"',
    ):
        assert fragment in markup
    assert 'api("/api/evaluations?limit=500")' in source
    assert "/api/comparisons/checkpoints?left_evaluation_id=" in source
    assert '"completed", "imported"' in source
    assert 'evaluationPolicy(evaluation) === "checkpoint"' in source
    assert "Number(evaluationEpsilon(evaluation)) === 0" in source


def test_dashboard_can_launch_the_fixed_registered_evaluation_profile() -> None:
    markup = (ROOT / "src/arcade_rl/web/static/index.html").read_text(encoding="utf-8")
    source = (ROOT / "src/arcade_rl/web/static/app.js").read_text(encoding="utf-8")

    assert 'value="checkpoint_evaluate"' in markup
    assert 'id="checkpoint-target"' in markup
    assert 'api("/api/checkpoints?limit=500")' in source
    assert 'request.checkpoint_id = $("checkpoint-target").value' in source
    assert "checkpoint-target-field" in source
    assert "registered evaluation episodes" in source


def test_dashboard_comparison_is_fail_closed_and_keeps_seed_evidence_semantic() -> None:
    source = (ROOT / "src/arcade_rl/web/static/app.js").read_text(encoding="utf-8")
    markup = (ROOT / "src/arcade_rl/web/static/index.html").read_text(encoding="utf-8")

    assert 'setComparisonState("mismatched"' in source
    assert "comparisonDifferences" in source
    assert "per_seed" in source
    assert "Observed delta" in source
    assert "winner" not in source.lower()
    assert "Population SD is observed spread, not a confidence interval (CI)." in markup
    assert "SD=0 is uninformative." in markup


def test_dashboard_mobile_and_control_contrast_contract() -> None:
    markup = (ROOT / "src/arcade_rl/web/static/index.html").read_text(encoding="utf-8")
    styles = (ROOT / "src/arcade_rl/web/static/styles.css").read_text(encoding="utf-8")

    assert "> LOCAL</span>" in markup
    assert "--control-line: #57767d" in styles
    assert ".comparison-digest { overflow-wrap: anywhere;" in styles
    assert ".comparison-seed-row { grid-template-columns: 1fr 1fr;" in styles
    assert ".comparison-cards { grid-template-columns: 1fr; }" in styles
    assert "@media (max-width: 560px)" in styles
