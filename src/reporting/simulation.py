from reporting.markdown import document, moment, percent, section, table
from simulation.replay import SimulationReport
from simulation.trading import DirectionOutcomes, Outcome


def render_simulation(report: SimulationReport, chart_file: str, chart_caption: str) -> str:
    return document(
        "Симуляция торгов",
        f"Модель `{report.model_version}`, test-период {moment(report.start_ms)} — "
        f"{moment(report.end_ms)}, активов: {report.assets}. Это упрощённая offline-оценка "
        "для иллюстрации: не полный backtest, не прогноз прибыли и не инвестиционная "
        "рекомендация.",
        section(
            "Лонг и шорт",
            "Без комиссии. Каждая сделка модели отнесена к развороту, на котором она открыта: "
            "верный — по разметке на этом баре разворот в ту же сторону, ложный — на этом баре "
            "разметка говорит другое. Упущенная выгода — сделки по разметке, открытые на "
            "разворотах, где модель не дала сигнала в эту сторону. Потери — убыток ложных сделок "
            "со знаком плюс; отрицательные потери значат, что ложные сделки в сумме оказались в "
            "плюсе.",
            "«Средняя сделка» — доходность одной сделки в среднем. «На актив» — сумма "
            "доходностей всех сделок строки за весь период, делённая на число активов: столько "
            "в среднем набежало бы на одном активе при одинаковой сумме в каждой сделке и без "
            "реинвестирования.",
            *(_outcomes_table(outcomes) for outcomes in report.outcomes),
        ),
        section("Сигналы на графике", f"![Сигналы модели]({chart_file})", chart_caption),
        section(
            "Допущения",
            "- TURN_UP открывает покупку, TURN_DOWN — продажу; позиция держится до "
            "противоположного сигнала. Повторный сигнал в ту же сторону новой сделки не даёт.\n"
            f"- Сигнал приходит через {report.prediction_lag_bars} бара после разворота, сделка "
            "исполняется по open следующей свечи.\n"
            "- Последняя позиция закрывается по последнему close периода.\n"
            "- Сделки, открытые сигналами на барах без разметки, в таблицы не входят: для них "
            "нельзя сказать, верен сигнал или нет.\n"
            "- Не учтены комиссия, спред, проскальзывание, ликвидность и ограничения на продажу "
            "без покрытия; реальный результат, скорее всего, хуже.",
        ),
    )


def _outcomes_table(outcomes: DirectionOutcomes) -> str:
    side = "лонг" if outcomes.direction > 0 else "шорт"
    found, false, missed = (
        outcomes.outcomes[outcome] for outcome in (Outcome.FOUND, Outcome.FALSE, Outcome.MISSED)
    )
    return table(
        [f"Позиции в {side}", "Сделок", "Средняя сделка", "На актив"],
        [
            [
                "Заработано: верные развороты, найденные моделью",
                found.trades,
                _fine(found.mean_return),
                percent(found.return_per_asset),
            ],
            [
                "Потери: ложные развороты, принятые за верные",
                false.trades,
                _fine(None if false.mean_return is None else -false.mean_return),
                percent(-false.return_per_asset),
            ],
            ["**Итог: заработано − потери**", None, None, f"**{percent(outcomes.result)}**"],
            [
                "Упущенная выгода: развороты, пропущенные моделью",
                missed.trades,
                _fine(missed.mean_return),
                percent(missed.return_per_asset),
            ],
        ],
    )


def _fine(value: float | None) -> str | None:
    return None if value is None else f"{value:.3%}"
