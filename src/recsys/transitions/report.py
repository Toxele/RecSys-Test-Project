from __future__ import annotations

import json
from pathlib import Path

import nbformat
import polars as pl
from nbclient import NotebookClient

from recsys.baseline import paired_interval
from recsys.expanded.config import write_json


def run(cfg: dict) -> None:
    root = Path(cfg["output_dir"])
    retrieval = pl.concat(
        [
            pl.read_parquet(root / str(day) / "retrieval_metrics.parquet")
            for day in cfg["validation_days"]
        ]
    )
    interval = paired_interval(
        retrieval.select("request_id", "user_id", pl.col("baseline").alias("ndcg_10")),
        retrieval.select("request_id", "user_id", pl.col("updated").alias("ndcg_10")),
        cfg["seed"],
    )
    summary = {
        "baseline_recall_300": retrieval["baseline"].mean(),
        "directed_source_recall_100": retrieval["directed"].mean(),
        "updated_recall_300": retrieval["updated"].mean(),
        "unbudgeted_union_recall": retrieval["unbudgeted_union"].mean(),
        "added_targets": retrieval["added"].sum(),
        "lost_targets": retrieval["lost"].sum(),
        "recall_delta": interval["delta_ndcg_10"],
        "recall_ci_low": interval["ci_low"],
        "recall_ci_high": interval["ci_high"],
    }
    write_json(root / "retrieval_summary.json", summary)
    results = json.loads((root / "ranking_results.json").read_text())
    new = results[1]
    gain = new["delta_ndcg_10"]
    conclusion = (
        f"При добавлении источника Recall@300 изменился с "
        f"{summary['baseline_recall_300']:.5f} до {summary['updated_recall_300']:.5f}. "
        f"В пределах того же бюджета появилось {summary['added_targets']} целевых пар, "
        f"исчезло {summary['lost_targets']}. "
        f"Объединение без ограничения бюджета даёт Recall {summary['unbudgeted_union_recall']:.5f}."
        "\n\n"
        f"На неизменном Top-300 добавление четырёх признаков переходов изменило "
        f"NDCG@10 на {gain:+.6f}. Интервал разницы по пользователям: "
        f"[{new['ci_low']:+.6f}, {new['ci_high']:+.6f}]. "
    )
    conclusion += (
        "Прирост признаков стоит проверить на более раннем временном периоде."
        if new["ci_low"] > 0
        else "Убедительного преимущества признаков в этом запуске не получено."
    )
    conclusion += (
        "\n\nФинальный quality и answer.csv не изменялись. Обучение использует все "
        "прежние даты и те же строки, категории и параметры LightGBM. "
        "Базовая модель воспроизводит NDCG каждого запроса сохранённой модели. "
        "Дни −2 и −1 в этом исследовании не открывались."
    )
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    notebook = nbformat.v4.new_notebook(
        cells=[
            md(
                "# Направленные переходы между объявлениями\n\n"
                "**Вопрос.** Помогает ли порядок просмотров дополнить совместную встречаемость? "
                "У объявления A могут быть частые продолжения B, тогда как после B покупатели "
                "смотрят другие объявления. "
                "Проверяем источник кандидатов и признаки ранкера отдельно."
            ),
            md(
                "## Как определяется переход\n\n"
                "Берутся два соседних просмотра одного покупателя в общем порядке событий. "
                "Между ними должно пройти не более 30 минут. Одинаковые объявления исключаются. "
                "Если время совпадает у разных объявлений, пары с такими концами исключаются. "
                "Другие рынки не удаляются перед построением порядка.\n\n"
                "Для каждого исторического среза используются предыдущие семь суток. "
                "Один покупатель даёт направленной паре один голос. Вес голоса уменьшается "
                "вдвое за три дня. Для поиска нужны минимум два покупателя. "
                "Это последовательность просмотров в логе, "
                "прямые клики между страницами неизвестны."
            ),
            code(
                "from pathlib import Path\nimport json\nimport polars as pl\n"
                "import matplotlib.pyplot as plt\n\n"
                "project = next(p for p in [Path.cwd(), *Path.cwd().parents] "
                "if (p / 'pyproject.toml').exists())\n"
                "root = project / 'artifacts/directed-transitions-v1'\n"
                "retrieval = json.loads((root / 'retrieval_summary.json').read_text())\n"
                "models = pl.DataFrame(json.loads((root / 'ranking_results.json').read_text()))\n"
                "display(pl.DataFrame([retrieval]))\n"
                "display(models.select('name', 'ndcg_10_positive', 'delta_ndcg_10', "
                "'ci_low', 'ci_high', 'train_rows', 'fit_seconds'))"
            ),
            md(
                "## Что получает ранкер\n\n"
                "На прежнем Top-300 добавляются четыре признака: логарифм числа покупателей "
                "с переходом anchor → кандидат, такой же счётчик обратного направления, "
                "доля веса прямого перехода среди всех продолжений anchor со сглаживанием "
                "и время с последнего прямого перехода в часах. При отсутствии связи "
                "счётчики и доля равны нулю, время равно 10 000 часов.\n\n"
                "Обе модели обучаются заново на одинаковых строках. Новые кандидаты в это "
                "сравнение ранкеров не добавляются. Поэтому изменение NDCG относится к признакам."
            ),
            code(
                "fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))\n\n"
                "axes[0].bar(['Текущий Top-300', 'С переходами'], "
                "[retrieval['baseline_recall_300'], retrieval['updated_recall_300']])\n"
                "axes[0].set_ylabel('Recall@300')\n"
                "axes[0].set_title('Покрытие целей при одном бюджете')\n\n"
                "axes[1].bar(['37 признаков', 'С переходами'], "
                "models['ndcg_10_positive'].to_list())\n"
                "axes[1].set_ylabel('NDCG@10')\n"
                "axes[1].set_title('Ранжирование прежнего Top-300')\n"
                "plt.tight_layout()\nplt.show()"
            ),
            md("## Выводы\n\n" + conclusion),
            md(
                "## Воспроизведение\n\n"
                "Из корня проекта: `uv run --no-sync python -m recsys.transitions.run`. "
                "Нужны исходные данные и кэши full-ALS эксперимента. Готовые переходы, "
                "признаки и модели используются повторно. "
                "Параметры находятся в `configs/experiments/transitions.toml`."
            ),
        ],
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
    )
    NotebookClient(
        notebook,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(Path.cwd())}},
    ).execute()
    path = Path("notebooks/retrieval/02_directed_transitions.ipynb")
    path.parent.mkdir(exist_ok=True, parents=True)
    nbformat.write(notebook, path)
    print(conclusion, flush=True)
