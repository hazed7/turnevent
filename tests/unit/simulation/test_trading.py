import pandas as pd
import pytest

from contracts.market import Column
from simulation.trading import (
    Outcome,
    TradeColumn,
    classify_outcomes,
    simulate_trades,
)


def _bars(opens: list[float], codes: list[int], symbol: str = "A") -> pd.DataFrame:
    return pd.DataFrame(
        {
            Column.SYMBOL: symbol,
            Column.TIMESTAMP: range(len(opens)),
            Column.OPEN: opens,
            Column.CLOSE: [price + 1 for price in opens],
            "code": codes,
        }
    )


def test_signal_fills_at_the_next_open_and_reverses_on_the_opposite_signal() -> None:
    bars = _bars([100, 100, 110, 110, 99], [0, 1, 0, -1, 0])
    trades = simulate_trades(bars, "code")
    assert trades[TradeColumn.DIRECTION].tolist() == [1, -1]
    assert trades[TradeColumn.ENTRY_MS].tolist() == [2, 4]
    assert trades[TradeColumn.EXIT_MS].tolist() == [4, 4]
    # long 110 -> 99 (next open after the opposite signal); short 99 -> final close 100
    assert trades[TradeColumn.GROSS_RETURN].tolist() == pytest.approx([99 / 110 - 1, 1 - 100 / 99])


def test_repeated_signals_keep_the_position() -> None:
    trades = simulate_trades(_bars([100] * 6, [1, 1, 0, 1, -1, -1]), "code")
    assert trades[TradeColumn.ENTRY_MS].tolist() == [1, 5]


def test_signal_on_the_last_bar_cannot_be_filled() -> None:
    assert simulate_trades(_bars([100, 101, 102], [0, 0, 1]), "code").empty


def test_symbols_are_traded_independently() -> None:
    bars = pd.concat([_bars([100, 100, 100], [1, 0, 0]), _bars([50, 50, 50], [0, 0, 0], "B")])
    trades = simulate_trades(bars, "code")
    assert trades[Column.SYMBOL].tolist() == ["A"]


def test_trades_are_split_into_found_false_unlabelled_and_missed_turns() -> None:
    bars = _bars([100, 100, 100, 110, 121, 121, 100, 100, 90, 90], [0, 1, 0, -1, 0, 1, 0, 0, 0, 0])
    truth = [0, 1, 0, 0, 0, None, 0, -1, 0, 0]
    bars["truth"] = pd.array(truth, dtype="Int8")
    bars["ideal"] = bars["truth"].fillna(0).astype("int64")

    long, short = classify_outcomes(
        bars,
        simulate_trades(bars, "code"),
        simulate_trades(bars, "ideal"),
        model="code",
        truth="truth",
        n_assets=2,
    )

    assert simulate_trades(bars, "code")[TradeColumn.SIGNAL_MS].tolist() == [1, 3, 5]
    counts = {
        side.direction: {outcome: side.outcomes[outcome].trades for outcome in Outcome}
        for side in (long, short)
    }
    assert counts == {
        1: {Outcome.FOUND: 1, Outcome.FALSE: 0, Outcome.UNLABELLED: 1, Outcome.MISSED: 0},
        -1: {Outcome.FOUND: 0, Outcome.FALSE: 1, Outcome.UNLABELLED: 0, Outcome.MISSED: 1},
    }
    assert long.outcomes[Outcome.FOUND].return_per_asset == pytest.approx(0.21 / 2)
    assert long.outcomes[Outcome.UNLABELLED].return_per_asset == pytest.approx(-0.09 / 2)
    assert long.outcomes[Outcome.FALSE].mean_return is None
    assert long.result == pytest.approx(0.21 / 2)
    assert short.result == pytest.approx((1 - 100 / 121) / 2)
    assert short.outcomes[Outcome.MISSED].return_per_asset == pytest.approx((1 - 91 / 90) / 2)
