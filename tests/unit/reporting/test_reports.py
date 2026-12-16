from pathlib import Path

import pytest

from adapter.ledger import PublicationLedger
from adapter.publisher import Mode, OutboxFile, Publisher
from artifact.bundle import LoadedBundle, load_bundle
from core.runtime import describe_runtime
from dataset.audit import build_data_audit
from dataset.cleaning import clean_historical
from dataset.loader import load_historical
from dataset.preparation import PreparationRecord
from dataset.synthetic import SyntheticConfig, write_synthetic_csv
from inference.runner import run_inference
from labels.definition import summarize_labels
from labels.generator import LabelConfig, generate_labels
from labels.sensitivity import label_sensitivity
from reporting.data_audit import render_data_audit
from reporting.evaluation import render_evaluation
from reporting.model_card import render_model_card
from reporting.online import render_online_inference
from training.models import Algorithm
from training.pipeline import Predictor, TrainingResult

PROJECT_ROOT = Path(__file__).parents[3]


@pytest.fixture(scope="module")
def bundle(trained_bundle_dir: Path) -> LoadedBundle:
    return load_bundle(trained_bundle_dir)


def test_data_audit_covers_the_sow_checklist(tmp_path: Path) -> None:
    source = tmp_path / "history.csv"
    write_synthetic_csv(SyntheticConfig(n_symbols=1, bars_per_symbol=500), source)
    raw = load_historical(source)
    clean = clean_historical(raw.frame)
    labels = generate_labels(clean, LabelConfig())
    text = render_data_audit(
        build_data_audit(raw, clean, describe_runtime(PROJECT_ROOT)),
        summarize_labels(labels),
        LabelConfig(),
        label_sensitivity(clean, LabelConfig(), {"threshold_coefficient": (0.5, 0.65)}),
    )
    for heading in ("signal_barrier", "Чистка", "Периодичность", "Разметка", "Чувствительность"):
        assert f"## {heading}" in text
    assert raw.source.sha256 in text
    assert "`signal_barrier` не читается в память" in text
    assert "**Обнаружено в источнике и исключено при загрузке.**" in text


def test_data_audit_shows_exclusion_made_at_preparation(tmp_path: Path) -> None:
    source = tmp_path / "history.csv"
    write_synthetic_csv(SyntheticConfig(n_symbols=1, bars_per_symbol=200), source)
    prepared = tmp_path / "prepared.csv"
    prepared.write_text(
        "\n".join(",".join(line.split(",")[:8]) for line in source.read_text().splitlines()),
        encoding="utf-8",
    )
    raw = load_historical(prepared)
    clean = clean_historical(raw.frame)
    runtime = describe_runtime(PROJECT_ROOT)
    labels = summarize_labels(generate_labels(clean, LabelConfig()))
    record = PreparationRecord(
        manifest_file="prepared.manifest.json", source_files=5, excluded_columns=("signal_barrier",)
    )

    def render(preparation: PreparationRecord | None) -> str:
        audit = build_data_audit(raw, clean, runtime, preparation=preparation)
        return render_data_audit(audit, labels, LabelConfig(), ())

    text = render(record)
    assert "**Обнаружено в исходных CSV и исключено при подготовке.**" in text
    assert "обработано файлов: 5" in text
    assert "`prepared.manifest.json`" in text
    assert "**В источнике не обнаружено.**" in render(None)


def test_evaluation_compares_model_baselines_and_lags(trained_result: TrainingResult) -> None:
    metrics = trained_result.report.test_event[Predictor.MODEL]
    by_lag = {
        0: (Algorithm.HIST_GRADIENT_BOOSTING, metrics),
        3: (Algorithm.LOGISTIC_REGRESSION, metrics),
    }
    text = render_evaluation("tm-x", trained_result.report, trained_result.split, by_lag)
    for row in ("majority (no-skill)", "rule: rd_value extremum", "| модель |"):
        assert row in text
    assert "## Confusion matrix" in text
    assert "## Момент сигнала" in text
    assert "| 0 | HistGradientBoosting |" in text
    assert "| 3 | LogisticRegression |" in text
    assert "## Выбор алгоритма" in text
    assert "Причина эксперимента:" in text
    for name in ("| LogisticRegression |", "| HistGradientBoosting |"):
        assert name in text


def test_evaluation_lists_only_the_configured_algorithm(trained_result: TrainingResult) -> None:
    report = trained_result.report
    algorithm = Algorithm.HIST_GRADIENT_BOOSTING
    single = report.model_copy(
        update={
            "selected_algorithm": algorithm,
            "validation_by_algorithm": {algorithm: report.validation_by_algorithm[algorithm]},
            "test_by_algorithm": {algorithm: report.test_by_algorithm[algorithm]},
        }
    )
    text = render_evaluation("tm-x", single, trained_result.split, {})
    assert "единственный настроенный алгоритм: **HistGradientBoosting**" in text
    assert "LogisticRegression" not in text


def test_model_card_states_signal_semantics(bundle: LoadedBundle) -> None:
    text = render_model_card(bundle.manifest, Algorithm.HIST_GRADIENT_BOOSTING)
    assert "HistGradientBoostingClassifier" in text
    assert bundle.manifest.model_version in text
    assert "windowEndTimestamp − 3 мин" in text
    assert "не торговая система" in text


def test_online_report_lists_every_window(bundle: LoadedBundle, tmp_path: Path) -> None:
    payload = (PROJECT_ROOT / "fixtures" / "online-invalid.json").read_bytes()
    publisher = Publisher(Mode.DRY_RUN, PublicationLedger(), OutboxFile(tmp_path / "out.jsonl"))
    decisions = publisher.publish(run_inference(payload, bundle))
    text = render_online_inference({"online-invalid.json": decisions}, "tm-x")
    for symbol in (f"BAD00{n}" for n in range(1, 8)):
        assert symbol in text
    assert "invalid_input → not_publishable | 7" in text
