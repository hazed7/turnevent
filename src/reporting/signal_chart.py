import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

from contracts.market import BAR_INTERVAL_MS, Column
from contracts.targets import TurnEvent
from core.errors import ConfigError
from reporting.markdown import moment
from simulation.replay import Replay, ReplayColumn, Strategy
from simulation.trading import TradeColumn

DEFAULT_BARS: Final = 120
_MIN_BARS: Final = 10
_WIDTH, _HEIGHT = 1200, 640
_LEFT, _RIGHT, _TOP, _BOTTOM = 72, 24, 124, 48
_COLORS: Final = {TurnEvent.TURN_UP: "#2a78d6", TurnEvent.TURN_DOWN: "#eb6834"}
_INK, _MUTED, _GRID, _SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
_OPEN_TAG: Final = (
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_WIDTH} {_HEIGHT}" '
    f'width="{_WIDTH}" height="{_HEIGHT}" '
    'font-family="Arial, Helvetica, sans-serif" font-size="13">'
)
_MARKER_OFFSET: Final = 16.0
_TIME_STEPS_MIN: Final = (1, 2, 5, 10, 15, 30, 60, 120, 240, 480, 1440)
_MAX_TIME_TICKS: Final = 10
_PRICE_TICKS: Final = 6


@dataclass(frozen=True, slots=True)
class SignalChart:
    svg: str
    caption: str


@dataclass(frozen=True, slots=True)
class _Scale:
    start_ms: int
    end_ms: int
    low: float
    high: float

    def x(self, timestamp_ms: float) -> float:
        share = (timestamp_ms - self.start_ms) / (self.end_ms - self.start_ms)
        return _LEFT + share * (_WIDTH - _LEFT - _RIGHT)

    def y(self, value: float) -> float:
        share = (value - self.low) / (self.high - self.low)
        return _HEIGHT - _BOTTOM - share * (_HEIGHT - _TOP - _BOTTOM)


def render_signal_chart(
    replay: Replay, *, symbol: str | None = None, offset: int = 0, bars: int = DEFAULT_BARS
) -> SignalChart:
    """One symbol's price with model signals, true turns and position zones.

    Prices are drawn as a change from the first bar shown, never as raw quotes.
    """
    rows = _select(replay, symbol, offset, bars)
    name = str(rows[Column.SYMBOL].iloc[0])
    change = rows[Column.CLOSE].to_numpy() / rows[Column.CLOSE].iloc[0] - 1
    timestamps = rows[Column.TIMESTAMP].to_numpy()
    padding = max(float(np.ptp(change)) * 0.12, 1e-6)
    scale = _Scale(
        int(timestamps[0]),
        int(timestamps[-1]),
        float(change.min()) - padding,
        float(change.max()) + padding,
    )
    markers, counts = _signals(rows, change, scale)
    lag = replay.report.prediction_lag_bars
    svg = "\n".join(
        [
            _OPEN_TAG,
            f'<rect width="{_WIDTH}" height="{_HEIGHT}" fill="{_SURFACE}"/>',
            _text(_LEFT, 30, f"Сигналы модели: {name}", size=20, weight="bold"),
            _text(
                _LEFT,
                52,
                f"{moment(scale.start_ms)} — {moment(scale.end_ms)}. Сигнал приходит через "
                f"{lag} бара после разворота",
                fill=_MUTED,
            ),
            *_legend(),
            *_zones(replay, name, scale),
            *_axes(scale),
            *_price_line(timestamps, change, scale),
            *_turns(rows, change, scale),
            *markers,
            "</svg>",
        ]
    )
    caption = (
        f"Актив {name}, {len(rows)} баров подряд с позиции {offset} в test-периоде. Сигналов "
        f"модели: {sum(counts)}; верных {counts[0]}, ложных {counts[1]}, на барах без разметки "
        f"{counts[2]}. Зоны — открытая позиция: синяя — покупка, оранжевая — продажа. Участок "
        "не отбирался по качеству и не заменяет метрики на всём test."
    )
    return SignalChart(svg + "\n", caption)


def _select(replay: Replay, symbol: str | None, offset: int, bars: int) -> pd.DataFrame:
    frame = replay.bars
    name = symbol if symbol is not None else frame[Column.SYMBOL].iloc[0]
    rows = frame.loc[frame[Column.SYMBOL] == name]
    if rows.empty:
        raise ConfigError(f"symbol {name!r} has no bars in the test period")
    lag = replay.report.prediction_lag_bars
    rows = rows.assign(own_turn=rows[ReplayColumn.TRUTH].shift(-lag).fillna(0))
    rows = rows.iloc[offset : offset + bars] if offset >= 0 else rows.iloc[:0]
    if len(rows) < _MIN_BARS:
        raise ConfigError(f"the chart needs at least {_MIN_BARS} bars; change the offset or length")
    return rows.reset_index(drop=True)


def _zones(replay: Replay, symbol: str, scale: _Scale) -> list[str]:
    """Position zones, each starting at the signal that opened it.

    The line shows closes, and a fill at the next open happens right at the signal bar's close,
    so on this chart the fill belongs to the signal bar and not to the bar after it.
    """
    trades = replay.trades[Strategy.MODEL]
    trades = trades.loc[trades[Column.SYMBOL] == symbol]
    bars = replay.bars
    timestamps = bars.loc[bars[Column.SYMBOL] == symbol, Column.TIMESTAMP].to_numpy()
    starts = timestamps[np.searchsorted(timestamps, trades[TradeColumn.ENTRY_MS].to_numpy()) - 1]
    ends = np.append(starts[1:], timestamps[-1])[: len(starts)]
    zones = []
    for direction, start, end, gross in zip(
        trades[TradeColumn.DIRECTION], starts, ends, trades[TradeColumn.GROSS_RETURN], strict=True
    ):
        left, right = scale.x(max(start, scale.start_ms)), scale.x(min(end, scale.end_ms))
        if right <= left:
            continue
        side = "Покупка" if direction > 0 else "Продажа"
        zones.append(
            f'<rect class="zone" x="{left:.1f}" y="{_TOP}" width="{right - left:.1f}" '
            f'height="{_HEIGHT - _TOP - _BOTTOM}" fill="{_COLORS[TurnEvent(direction)]}" '
            f'fill-opacity="0.12"><title>{side}: {gross:+.3%} до комиссии</title></rect>'
        )
    return zones


def _axes(scale: _Scale) -> list[str]:
    parts = []
    step = _nice_step((scale.high - scale.low) / _PRICE_TICKS)
    digits = max(0, -math.floor(math.log10(step * 100) + 1e-9))
    for index in range(math.ceil(scale.low / step), math.floor(scale.high / step) + 1):
        y = scale.y(index * step)
        parts.append(_line(_LEFT, y, _WIDTH - _RIGHT, y))
        label = f"{index * step * 100:+.{digits}f}%" if index else "0%"
        parts.append(_text(_LEFT - 8, y + 4, label, fill=_MUTED, anchor="end"))

    span_min = (scale.end_ms - scale.start_ms) / BAR_INTERVAL_MS
    minutes = next(
        (s for s in _TIME_STEPS_MIN if span_min / s <= _MAX_TIME_TICKS), _TIME_STEPS_MIN[-1]
    )
    every = minutes * BAR_INTERVAL_MS
    first = math.ceil(scale.start_ms / every) * every
    for tick in range(first, scale.end_ms + 1, every):
        label = datetime.fromtimestamp(tick / 1000, tz=UTC).strftime("%H:%M")
        parts.append(
            _text(scale.x(tick), _HEIGHT - _BOTTOM + 20, label, fill=_MUTED, anchor="middle")
        )
    parts.append(_text(_LEFT, _HEIGHT - 8, "Время UTC; цена — изменение от начала", fill=_MUTED))
    return parts


def _price_line(timestamps: np.ndarray, change: np.ndarray, scale: _Scale) -> list[str]:
    breaks = np.flatnonzero(np.diff(timestamps) != BAR_INTERVAL_MS) + 1
    lines = []
    for times, values in zip(np.split(timestamps, breaks), np.split(change, breaks), strict=True):
        points = " ".join(
            f"{scale.x(t):.1f},{scale.y(v):.1f}" for t, v in zip(times, values, strict=True)
        )
        lines.append(
            f'<polyline class="price" points="{points}" fill="none" stroke="{_INK}" '
            'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        )
    return lines


def _turns(rows: pd.DataFrame, change: np.ndarray, scale: _Scale) -> list[str]:
    return [
        _ring(scale.x(timestamp), scale.y(value), f"Разворот {TurnEvent(int(turn)).name}")
        for timestamp, value, turn in zip(
            rows[Column.TIMESTAMP], change, rows["own_turn"], strict=True
        )
        if turn
    ]


def _signals(
    rows: pd.DataFrame, change: np.ndarray, scale: _Scale
) -> tuple[list[str], tuple[int, int, int]]:
    markers = []
    correct = false = unknown = 0
    for timestamp, value, code, truth in zip(
        rows[Column.TIMESTAMP],
        change,
        rows[Strategy.MODEL],
        rows[ReplayColumn.TRUTH],
        strict=True,
    ):
        if not code:
            continue
        if pd.isna(truth):
            unknown += 1
            verdict, style = "бар без разметки", "unknown"
        elif truth == code:
            correct += 1
            verdict, style = "верный", "correct"
        else:
            false += 1
            verdict, style = "ложный", "false"
        event = TurnEvent(int(code))
        y = scale.y(value) + _MARKER_OFFSET * code
        markers.append(
            _triangle(scale.x(timestamp), y, event, style, f"{event.name}, {verdict} сигнал")
        )
    return markers, (correct, false, unknown)


def _legend() -> list[str]:
    up, down = TurnEvent.TURN_UP, TurnEvent.TURN_DOWN
    y = 84
    entries = [
        (_LEFT + 8, _triangle(_LEFT + 8, y, up, "correct", ""), "TURN_UP"),
        (_LEFT + 108, _triangle(_LEFT + 108, y, down, "correct", ""), "TURN_DOWN"),
        (_LEFT + 232, _triangle(_LEFT + 232, y, up, "false", ""), "ложный сигнал"),
        (_LEFT + 372, _triangle(_LEFT + 372, y, up, "unknown", ""), "сигнал на баре без разметки"),
        (_LEFT + 600, _ring(_LEFT + 600, y, ""), "настоящий разворот"),
        (_LEFT + 770, _swatch(_LEFT + 763, y, up), "покупка"),
        (_LEFT + 860, _swatch(_LEFT + 853, y, down), "продажа"),
    ]
    return [
        part
        for x, mark, label in entries
        for part in (mark, _text(x + 14, y + 4, label, fill=_INK))
    ]


def _triangle(x: float, y: float, event: TurnEvent, style: str, title: str) -> str:
    tip = -7 * event
    color = _COLORS[event]
    fill = {"correct": color, "false": _SURFACE, "unknown": color}[style]
    opacity = ' fill-opacity="0.35"' if style == "unknown" else ""
    return (
        f'<path class="signal {style}" d="M{x:.1f},{y + tip:.1f} L{x + 7:.1f},{y - tip:.1f} '
        f'L{x - 7:.1f},{y - tip:.1f} Z" fill="{fill}"{opacity} stroke="{color}" '
        f'stroke-width="2" stroke-linejoin="round">{_title(title)}</path>'
    )


def _ring(x: float, y: float, title: str) -> str:
    return (
        f'<circle class="turn" cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{_SURFACE}" '
        f'stroke="{_INK}" stroke-width="2">{_title(title)}</circle>'
    )


def _swatch(x: float, y: float, event: TurnEvent) -> str:
    return (
        f'<rect x="{x}" y="{y - 7}" width="14" height="14" rx="3" fill="{_COLORS[event]}" '
        'fill-opacity="0.25"/>'
    )


def _title(text: str) -> str:
    return f"<title>{escape(text)}</title>" if text else ""


def _line(x1: float, y1: float, x2: float, y2: float) -> str:
    return f'<line x1="{x1}" y1="{y1:.1f}" x2="{x2}" y2="{y2:.1f}" stroke="{_GRID}"/>'


def _text(  # noqa: PLR0913
    x: float,
    y: float,
    text: str,
    *,
    fill: str = _INK,
    size: int = 13,
    anchor: str = "start",
    weight: str = "normal",
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{escape(text)}</text>'
    )


def _nice_step(raw: float) -> float:
    magnitude = 10.0 ** math.floor(math.log10(raw))
    return next((m * magnitude for m in (1, 2, 5) if m * magnitude >= raw), 10 * magnitude)
