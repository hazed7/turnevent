from collections.abc import Mapping
from enum import StrEnum, auto

import numpy as np
import pandas as pd

from contracts.market import Column
from core.frozen import FrozenModel


class TradeColumn(StrEnum):
    DIRECTION = auto()
    SIGNAL_MS = auto()  # the bar whose close produced the signal
    ENTRY_MS = auto()
    EXIT_MS = auto()
    GROSS_RETURN = auto()


class Outcome(StrEnum):
    FOUND = auto()  # a model trade opened on a true turn in its direction
    FALSE = auto()  # a model trade opened on a labelled bar that is not such a turn
    UNLABELLED = auto()  # a model trade opened on a bar the labels leave out
    MISSED = auto()  # an ideal trade opened on a true turn the model did not signal


class OutcomeSummary(FrozenModel):
    trades: int
    mean_return: float | None
    return_per_asset: float


class DirectionOutcomes(FrozenModel):
    direction: int
    outcomes: Mapping[Outcome, OutcomeSummary]

    @property
    def result(self) -> float:
        """Earned on found turns minus lost on false ones."""
        return (
            self.outcomes[Outcome.FOUND].return_per_asset
            + self.outcomes[Outcome.FALSE].return_per_asset
        )


def simulate_trades(bars: pd.DataFrame, signal: str) -> pd.DataFrame:
    """Always-in-the-market reversal trades, one position per symbol.

    ``bars`` is sorted by time within each symbol and ``signal`` names a column of -1/0/1 codes.
    A signal is known once its bar closes, so it is filled at the next bar's open. A repeated
    signal in the same direction changes nothing; the last position closes at the final close.
    """
    trades = [_symbol_trades(rows, signal) for _, rows in bars.groupby(Column.SYMBOL, sort=False)]
    return pd.concat(trades, ignore_index=True)


def classify_outcomes(  # noqa: PLR0913
    bars: pd.DataFrame,
    model_trades: pd.DataFrame,
    ideal_trades: pd.DataFrame,
    *,
    model: str,
    truth: str,
    n_assets: int,
) -> tuple[DirectionOutcomes, ...]:
    """Split long and short trades, before costs, by whether the model's turn was real.

    A model trade counts by the label of the bar that opened it. A missed turn is valued as the
    ideal trade the labels open there, when the model gave no signal in that direction.
    """
    lookup = bars[[Column.SYMBOL, Column.TIMESTAMP, model, truth]].rename(
        columns={Column.TIMESTAMP: TradeColumn.SIGNAL_MS}
    )
    key = [Column.SYMBOL, TradeColumn.SIGNAL_MS]
    made = model_trades.merge(lookup, on=key, how="left", validate="one_to_one")
    ideal = ideal_trades.merge(lookup, on=key, how="left", validate="one_to_one")

    def summary(trades: pd.DataFrame) -> OutcomeSummary:
        returns = trades[TradeColumn.GROSS_RETURN]
        return OutcomeSummary(
            trades=len(returns),
            mean_return=float(returns.mean()) if len(returns) else None,
            return_per_asset=float(returns.sum()) / n_assets,
        )

    def split(direction: int) -> DirectionOutcomes:
        opened = made[made[TradeColumn.DIRECTION] == direction]
        found = opened[truth] == direction
        unlabelled = opened[truth].isna()
        turns = ideal[ideal[TradeColumn.DIRECTION] == direction]
        return DirectionOutcomes(
            direction=direction,
            outcomes={
                Outcome.FOUND: summary(opened[found]),
                Outcome.FALSE: summary(opened[~found & ~unlabelled]),
                Outcome.UNLABELLED: summary(opened[unlabelled]),
                Outcome.MISSED: summary(turns[turns[model] != direction]),
            },
        )

    return split(1), split(-1)


def _symbol_trades(rows: pd.DataFrame, signal: str) -> pd.DataFrame:
    codes = rows[signal].to_numpy(dtype=np.int64)
    timestamps = rows[Column.TIMESTAMP].to_numpy()
    opens = rows[Column.OPEN].to_numpy()

    signalled = np.flatnonzero(codes[:-1])  # the last bar has no next open to fill at
    directions = codes[signalled]
    flips = np.diff(directions, prepend=0) != 0
    entries, directions = signalled[flips] + 1, directions[flips]

    entry_prices = opens[entries]
    last = len(rows) - 1
    exit_prices = np.append(opens[entries[1:]], rows[Column.CLOSE].iloc[last])[: len(entries)]
    exits = np.append(entries[1:], last)[: len(entries)]
    return pd.DataFrame(
        {
            Column.SYMBOL: rows[Column.SYMBOL].iloc[0],
            TradeColumn.DIRECTION: directions,
            TradeColumn.SIGNAL_MS: timestamps[entries - 1],
            TradeColumn.ENTRY_MS: timestamps[entries],
            TradeColumn.EXIT_MS: timestamps[exits],
            TradeColumn.GROSS_RETURN: directions * (exit_prices / entry_prices - 1),
        }
    )
