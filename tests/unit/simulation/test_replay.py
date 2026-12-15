from pathlib import Path

import pytest
from sklearn.metrics import f1_score

from artifact.bundle import load_bundle
from contracts.market import BAR_INTERVAL_MS, WINDOW_LENGTH, Column
from core.errors import ArtifactError
from dataset.cleaning import CleanDataset
from simulation.replay import Replay, ReplayColumn, Strategy, replay_test_period
from simulation.trading import Outcome
from training.pipeline import Predictor, TrainingResult
from training.split import Part


@pytest.fixture(scope="module")
def replay(trained_clean: CleanDataset, trained_bundle_dir: Path) -> Replay:
    bundle = load_bundle(trained_bundle_dir)
    return replay_test_period(
        trained_clean, bundle.manifest.dataset_sha256, bundle, trained_bundle_dir
    )


def test_every_window_lies_inside_the_test_period(
    replay: Replay, trained_result: TrainingResult
) -> None:
    test = next(p for p in trained_result.split.periods if p.part is Part.TEST)
    history_ms = (WINDOW_LENGTH - 1) * BAR_INTERVAL_MS
    assert replay.bars[Column.TIMESTAMP].min() >= test.start_ms + history_ms
    assert replay.bars[Column.TIMESTAMP].max() < test.end_ms


def test_model_signals_on_labelled_bars_reproduce_the_evaluation(
    replay: Replay, trained_result: TrainingResult
) -> None:
    labelled = replay.bars.dropna(subset=[ReplayColumn.TRUTH])
    expected = trained_result.report.test_event[Predictor.MODEL]
    assert len(labelled) == expected.samples
    truth = labelled[ReplayColumn.TRUTH].astype("int64")
    assert f1_score(truth, labelled[Strategy.MODEL], average="macro") == pytest.approx(
        expected.macro_f1
    )


def test_outcomes_account_for_every_model_trade(replay: Replay) -> None:
    long, short = replay.report.outcomes
    assert (long.direction, short.direction) == (1, -1)
    opened = sum(
        side.outcomes[outcome].trades
        for side in (long, short)
        for outcome in (Outcome.FOUND, Outcome.FALSE, Outcome.UNLABELLED)
    )
    assert opened == len(replay.trades[Strategy.MODEL])
    assert long.outcomes[Outcome.FOUND].trades > 0
    assert short.outcomes[Outcome.FOUND].trades > 0


def test_another_dataset_is_rejected(trained_clean: CleanDataset, trained_bundle_dir: Path) -> None:
    bundle = load_bundle(trained_bundle_dir)
    with pytest.raises(ArtifactError, match="another dataset"):
        replay_test_period(trained_clean, "0" * 64, bundle, trained_bundle_dir)
