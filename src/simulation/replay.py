import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum, auto
from pathlib import Path

import pandas as pd

from artifact.bundle import LoadedBundle
from contracts.market import Column
from core.errors import ArtifactError
from core.frozen import FrozenModel
from dataset.cleaning import CleanDataset
from features.builder import FEATURE_NAMES, build_offline_features
from labels.generator import LabelColumn, LabelConfig, generate_labels
from simulation.trading import (
    DirectionOutcomes,
    classify_outcomes,
    simulate_trades,
)
from training.export import SPLIT_MANIFEST_FILE, TRAINING_CONFIG_FILE
from training.pipeline import TrainingConfig
from training.split import Part, Period, SplitManifest


class Strategy(StrEnum):
    MODEL = auto()
    TRUE_LABELS = auto()  # hindsight: values the turns the model missed


class ReplayColumn(StrEnum):
    TRUTH = auto()  # label of the bar this signal is about; missing when that bar is unlabelled


class SimulationReport(FrozenModel):
    model_version: str
    prediction_lag_bars: int
    start_ms: int
    end_ms: int
    assets: int
    outcomes: tuple[DirectionOutcomes, ...]  # the model's long, then short trades


@dataclass(frozen=True, slots=True)
class Replay:
    bars: pd.DataFrame
    trades: Mapping[Strategy, pd.DataFrame]
    report: SimulationReport


def replay_test_period(
    clean: CleanDataset, dataset_sha256: str, bundle: LoadedBundle, directory: Path
) -> Replay:
    """Trade the bundle's own test period, with every window lying entirely inside it."""
    if dataset_sha256 != bundle.manifest.dataset_sha256:
        raise ArtifactError(
            "the bundle was trained on another dataset, so its test period does not apply here"
        )
    split = SplitManifest.model_validate_json((directory / SPLIT_MANIFEST_FILE).read_bytes())
    config = _training_config(directory)
    periods = {period.part: period for period in split.periods}
    lag = bundle.manifest.prediction_lag_bars

    bars = _signals(_within(clean, periods[Part.TEST]), config.labels, lag, bundle)
    trades = {strategy: simulate_trades(bars, strategy) for strategy in Strategy}
    n_assets = int(bars[Column.SYMBOL].nunique())
    report = SimulationReport(
        model_version=bundle.manifest.model_version,
        prediction_lag_bars=lag,
        start_ms=int(bars[Column.TIMESTAMP].min()),
        end_ms=int(bars[Column.TIMESTAMP].max()),
        assets=n_assets,
        outcomes=classify_outcomes(
            bars,
            trades[Strategy.MODEL],
            trades[Strategy.TRUE_LABELS],
            model=Strategy.MODEL,
            truth=ReplayColumn.TRUTH,
            n_assets=n_assets,
        ),
    )
    return Replay(bars=bars, trades=trades, report=report)


def _training_config(directory: Path) -> TrainingConfig:
    document = json.loads((directory / TRAINING_CONFIG_FILE).read_text(encoding="utf-8"))
    document.pop("selected_algorithm", None)
    return TrainingConfig.model_validate_json(json.dumps(document))


def _within(clean: CleanDataset, period: Period) -> CleanDataset:
    timestamps = clean.frame[Column.TIMESTAMP]
    inside = (timestamps >= period.start_ms) & (timestamps < period.end_ms)
    return replace(clean, frame=clean.frame.loc[inside].reset_index(drop=True))


def _signals(
    test: CleanDataset,
    config: LabelConfig,
    lag: int,
    bundle: LoadedBundle,
) -> pd.DataFrame:
    key = [Column.SYMBOL, Column.TIMESTAMP]
    features = build_offline_features(test)
    matrix = features[list(FEATURE_NAMES)]

    labels = generate_labels(test, config).frame
    events = labels.groupby(Column.SYMBOL, sort=False)[LabelColumn.TURN_EVENT]
    truth = labels[key].assign(**{ReplayColumn.TRUTH: events.shift(lag)})

    prices = test.frame[[*key, Column.OPEN, Column.CLOSE]]
    bars = (
        features[key]
        .merge(prices, on=key, how="left", validate="one_to_one")
        .merge(truth, on=key, how="left", validate="one_to_one")
    )
    bars[Strategy.MODEL] = bundle.event_classifier.predict(matrix)
    bars[Strategy.TRUE_LABELS] = bars[ReplayColumn.TRUTH].fillna(0).astype("int64")
    return bars
