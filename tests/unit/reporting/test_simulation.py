import re
from collections.abc import Mapping
from xml.etree import ElementTree as ET

import pandas as pd
import pytest

from contracts.market import BAR_INTERVAL_MS, Column
from core.errors import ConfigError
from reporting.signal_chart import render_signal_chart
from reporting.simulation import render_simulation
from simulation.replay import Replay, ReplayColumn, SimulationReport, Strategy
from simulation.trading import classify_outcomes, simulate_trades

_START = 1_704_067_200_000


def _replay(codes: Mapping[int, int], truth: Mapping[int, int | None], n: int = 30) -> Replay:
    minutes = [index if index < 20 else index + 5 for index in range(n)]  # one gap
    closes = [100 + (index % 7) for index in range(n)]
    bars = pd.DataFrame(
        {
            Column.SYMBOL: "A<1>",
            Column.TIMESTAMP: [_START + minute * BAR_INTERVAL_MS for minute in minutes],
            Column.OPEN: closes,
            Column.CLOSE: closes,
            ReplayColumn.TRUTH: pd.array([truth.get(i, 0) for i in range(n)], dtype="Int8"),
            Strategy.MODEL: [codes.get(i, 0) for i in range(n)],
        }
    ).astype({Column.OPEN: float, Column.CLOSE: float})
    bars[Strategy.TRUE_LABELS] = bars[ReplayColumn.TRUTH].fillna(0).astype("int64")
    trades = simulate_trades(bars, Strategy.MODEL)
    outcomes = classify_outcomes(
        bars,
        trades,
        simulate_trades(bars, Strategy.TRUE_LABELS),
        model=Strategy.MODEL,
        truth=ReplayColumn.TRUTH,
        n_assets=1,
    )
    report = SimulationReport(
        model_version="tm-test",
        prediction_lag_bars=3,
        start_ms=_START,
        end_ms=int(bars[Column.TIMESTAMP].max()),
        assets=1,
        outcomes=outcomes,
    )
    return Replay(bars=bars, trades={Strategy.MODEL: trades}, report=report)


@pytest.fixture
def replay() -> Replay:
    return _replay({5: 1, 10: -1, 15: 1}, {5: 1, 10: 0, 15: None, 22: -1})


def test_chart_marks_signals_turns_and_zones(replay: Replay) -> None:
    chart = render_signal_chart(replay)
    ET.fromstring(chart.svg)  # noqa: S314
    drawn = [re.findall(rf'class="signal {style}".*<title>', chart.svg) for style in _STYLES]
    assert [len(found) for found in drawn] == [1, 1, 1]
    assert len(re.findall(r'class="turn".*<title>', chart.svg)) == 2
    assert chart.svg.count('class="zone"') == 3
    assert chart.svg.count('class="price"') == 2  # the line breaks at the gap
    assert "Сигналов модели: 3; верных 1, ложных 1, на барах без разметки 1" in chart.caption


_STYLES = ("correct", "false", "unknown")


def test_each_zone_starts_at_its_signal_and_shares_its_color(replay: Replay) -> None:
    svg = render_signal_chart(replay).svg
    zones = re.findall(r'class="zone" x="([\d.]+)".*?fill="(#\w+)"', svg)
    signals = re.findall(r'class="signal \w+" d="M([\d.]+),.*?stroke="(#\w+)".*?<title>', svg)
    assert zones == signals


def test_chart_never_shows_raw_prices(replay: Replay) -> None:
    labels = re.findall(r">([^<]*)</text>", render_signal_chart(replay).svg)
    assert any(label.endswith("%") for label in labels)
    assert not any(re.fullmatch(r"10\d(\.\d+)?", label) for label in labels)


def test_chart_of_a_flat_price_is_valid() -> None:
    replay = _replay({}, {})
    replay.bars[Column.CLOSE] = 100.0
    ET.fromstring(render_signal_chart(replay).svg)  # noqa: S314


@pytest.mark.parametrize(
    ("options", "message"),
    [({"symbol": "absent"}, "no bars"), ({"offset": 25}, "at least"), ({"offset": -1}, "at least")],
)
def test_chart_rejects_an_empty_selection(
    replay: Replay, options: dict[str, object], message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        render_signal_chart(replay, **options)  # type: ignore[arg-type]


def test_report_states_results_costs_and_limits(replay: Replay) -> None:
    text = render_simulation(replay.report, "signals.svg", "подпись")
    assert "![Сигналы модели](signals.svg)" in text
    assert "не полный backtest" in text
    assert "через 3 бара" in text
    assert "| Позиции в лонг | Сделок | Средняя сделка | На актив |" in text
    assert "| Позиции в шорт | Сделок | Средняя сделка | На актив |" in text
    assert "Упущенная выгода: развороты, пропущенные моделью" in text
    assert "**Итог: заработано − потери**" in text
    assert "Справочно" not in text
    assert "символ" not in text.lower()
