from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from textwrap import dedent

import nbformat as nbf
import polars as pl
from nbclient import NotebookClient
from nbconvert import HTMLExporter

from recsys.baseline import paired_interval
from recsys.benchmarks.data import ResearchConfig
from recsys.expanded.config import ExpandedConfig, freeze, write_json


def markdown(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(dedent(text).strip())


def run(config: ExpandedConfig) -> None:
    freeze(config, "report", ["report"])
    root = Path(config.output_dir)
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    family = plan["selected_family"]
    parts = []
    for split in ["validation", "test"]:
        frames = {}
        for kind in ["matched_500", "cascade_100"]:
            name = f"{family}_{kind}"
            frames[kind] = pl.concat(
                [
                    pl.scan_parquet(path).filter(pl.col("relevant_items") > 0).collect()
                    for path in sorted((root / "models" / name).glob(f"{split}_*_metrics.parquet"))
                ]
            )
        parts.append(
            {"split": split, **paired_interval(frames["matched_500"], frames["cascade_100"], 42)}
        )
    pl.DataFrame(parts).write_csv(root / "paired_cascade.csv")
    setup = code(
        """
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import Markdown, display

ROOT = next(
    p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src/recsys").exists()
)
OUT = ROOT / "__EXPANDED_OUTPUT__"
FAMILY = "__CHOSEN_FAMILY__"
plt.rcParams.update(
    {"figure.figsize": (11, 4), "axes.grid": True, "grid.alpha": 0.2}
)
pl.Config.set_tbl_rows(30)
pl.Config.set_tbl_cols(12)
names = {
    "baseline_direct_100": "Прежняя сотня, LightGBM",
    "light_direct_100": "Без ALS, 100",
    "light_direct_300": "Без ALS, до 300",
    "light_direct_500": "Без ALS, весь пул",
    "als_direct_100": "С ALS, 100",
    "als_direct_300": "С ALS, до 300",
    "als_direct_500": "С ALS, весь пул",
    FAMILY + "_matched_500": "Прямое ранжирование, 12 дней",
    FAMILY + "_cascade_100": "Каскад, 12 дней",
    "frozen_catboost": "Прежний CatBoost",
}


def note(text):
    display(Markdown(text))
""".replace('"__EXPANDED_OUTPUT__"', repr(config.output_dir)).replace(
            '"__CHOSEN_FAMILY__"', repr(family)
        )
    )
    retrieval = [
        markdown("""
# Сколько кандидатов нужно и что добавляет ALS

**Вопрос.** Как меняются покрытие целей и размер списка при лимитах 100, 200, 300 и 500?

Используется прежний временной протокол. Для каждой отсечки источники видят только \
доступную к ней историю. Запрос, допустимые объявления и будущие первые контакты \
определяются так же, как в предыдущем сравнении.

Текущая серия изменяет объединение и ограничение кандидатов. В неё не включены новые \
географические признаки или модели представлений.
"""),
        setup,
        markdown("""
## 1. Как построено объединение

Каждый исходный источник возвращает до 100 объявлений. В варианте без ALS используются \
исходный отбор, популярность, связи anchor и профиль пользователя. В варианте с ALS \
добавляется его сотня.

Повторяющиеся объявления объединяются. Балл равен сумме 1 / (60 + место в источнике). \
Популярные дополнения в списках co-visitation, профиля и ALS не получают повторный вклад \
от этих источников.

Лимит 500 означает верхнюю границу. Реальное число уникальных кандидатов определяется \
пересечением источников. В этом эксперименте глубина каждого источника остаётся прежней.

Размеры списков ниже измерены на всех запросах с целями и фиксированной фоновой выборке. \
Метрики покрытия учитывают все запросы с целями, включая запросы с ненайденными ответами.
"""),
        code("""
daily = pl.read_csv(OUT / "retrieval_validation_daily.csv")
display(
    daily.filter(pl.col("limit") == 500).select(
        "day",
        "family",
        "scored_queries",
        "candidate_rows",
        "pool_size_p50",
        "pool_size_p90",
        "pool_size_max",
    )
)
"""),
        markdown("""
## 2. Покрытие при одинаковом лимите

Recall@K сначала вычисляется внутри запроса как доля его целей в кандидатах. Затем берётся\
 среднее по запросам с целями.

Oracle NDCG@10 соответствует идеальной сортировке найденных объявлений. Знаменатель \
учитывает все допустимые цели запроса. Поэтому ненайденные цели продолжают снижать верхнюю\
 границу.
"""),
        code("""
quality = pl.read_csv(OUT / "retrieval_validation.csv")
display(
    quality.select(
        "family",
        "limit",
        "candidate_recall",
        "oracle_ndcg_10",
        "positive_groups_found",
    )
)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for family, label in [("light", "Без ALS"), ("als", "С ALS")]:
    part = quality.filter(pl.col("family") == family).sort("limit")
    axes[0].plot(
        part["limit"], part["candidate_recall"], marker="o", label=label
    )
    axes[1].plot(part["limit"], part["oracle_ndcg_10"], marker="o", label=label)
for ax, title in zip(axes, ["Recall по кандидатам", "Oracle NDCG@10"]):
    ax.set(xlabel="Лимит кандидатов", ylabel=title)
    ax.legend()
plt.tight_layout()
plt.show()
for family, label in [("light", "Без ALS"), ("als", "С ALS")]:
    values = {
        r["limit"]: r["candidate_recall"]
        for r in quality.filter(pl.col("family") == family).to_dicts()
    }
    note(
        f"{label}: увеличение лимита с 300 до 500 добавляет {values[500] - \
values[300]:.4f} Recall."
    )
"""),
        markdown("""
## 3. Дополнительные цели ALS

Сравнение проводится при одном K. Таблица отдельно показывает найденные ALS целевые пары и\
 пары, потерянные при изменении порядка усечения.

Интервал разницы получен парной повторной выборкой пользователей с сохранением всех их \
запросов. Выполнена 1 000 повторов.

Правило включения ALS задано до обучения новых ранжировщиков: прибавка Recall при лимите \
500 не менее 0,02 и положительная нижняя граница интервала на валидации.
"""),
        code("""
display(pl.read_csv(OUT / "als_incremental_validation.csv"))
decision = json.loads((OUT / "selected_family.json").read_text())
note(
    f"Для каскадного сравнения выбрано семейство **{decision['family']}**. Выбор сделан по\
 валидационному покрытию."
)
"""),
        markdown("""
## 4. Стоимость подготовки

Новые исторические срезы ALS нужны для корректного обучения на прошлых датах. Каждый срез \
использует свой префикс событий. Результаты генерации кандидатов сохраняются отдельно по \
датам.

Время в таблице включает подготовку входов, обучение ALS и отбор кандидатов для указанной \
исторической выборки. Память измерена как максимальный наблюдаемый RSS процесса с опросом \
раз в 50 мс.
"""),
        code("""
resources = pl.read_ndjson(OUT / "resources.jsonl", infer_schema_length=None)
als = resources.filter(
    (pl.col("stage") == "fit_als_and_retrieve")
    & (pl.col("status") == "completed")
)
display(
    als.select(
        "day",
        "seconds",
        (pl.col("peak_process_rss_bytes") / 2**30).alias("peak_rss_gib"),
    ).sort("day")
)
note(
    f"Подготовлено {als.height} новых исторических срезов. Суммарное измеренное время этих\
 операций: {als['seconds'].sum() / 60:.1f} мин."
)
"""),
        markdown("""
## 5. Проверка на контрольных датах

Эти результаты открыты после фиксации конфигураций и выбора моделей по валидации. Они \
используются для итогового сравнения зафиксированных вариантов.
"""),
        code("""
display(
    pl.read_csv(OUT / "retrieval_test.csv").select(
        "family",
        "limit",
        "candidate_recall",
        "oracle_ndcg_10",
        "positive_groups_found",
    )
)
"""),
    ]
    ranking = [
        markdown("""
# Прямое ранжирование расширенного пула и каскад

**Вопрос.** Даёт ли расширенный пул прирост конечного NDCG и нужен ли отдельный отборщик \
перед основным ранжировщиком?

Сравниваются LightGBM на лимитах 100, 300 и 500, прежняя сотня как контроль и каскад 500 →\
 100 → 10. Каждый ранжировщик переобучен на своём распределении кандидатов. Прежний \
CatBoost с признаками источников сохранён как внешний контроль.
"""),
        setup,
        markdown("""
## 1. Что одинаково между вариантами

Запросы, цели и временные части совпадают с предыдущим протоколом. Обучение использует \
отсечки -21…-5, валидация -4/-3, контроль -2/-1.

При обучении ранжировщика используются группы с положительными и отрицательными \
кандидатами. Все положительные в таких группах сохраняются, отрицательных выбирается до 20\
 по стабильному хешу. На оценке используются полные списки своего лимита.

Основная метрика здесь: NDCG@10 по запросам с целями. Каждый запрос имеет одинаковый вес. \
Все его цели остаются в знаменателе, включая цели вне кандидатов. Также сохраняется \
среднее по всем запросам с нулём для пустой цели.

Число деревьев основного LightGBM равно 150. Параметры фиксированы заранее, поиск \
гиперпараметров не проводился.
"""),
        markdown("""
## 2. Какие признаки доступны модели

| Группа | Смысл |
|---|---|
| Активность объявления | Просмотры, избранное и контакты за неделю, просмотры и контакты \
за сутки, краткий тренд просмотров |
| Активность пользователя | Число событий и разных объявлений, активных дней, давность \
последнего события |
| Пара пользователь–кандидат | Число просмотров и добавлений в избранное, давность \
последнего просмотра |
| Контекст | Популярность anchor, совпадение локации, микрокатегория и регион |
| Исходный отбор | Места в популярности и недавних просмотрах |
| Новые источники | Общий RRF-балл, места в исходном отборе, профиле, co-visitation и ALS,\
 флаги собственного сигнала профиля, co-visitation и ALS |

Давности измеряются в часах. Отсутствие просмотра кодируется значением 10 000. Отсутствие \
кандидата в сотне источника кодируется местом 101, в списке недавних просмотров местом 51.\
 Флаг собственного сигнала равен 0, если источник дополнил список популярностью или не \
вернул кандидата.

В семействе без ALS его место всегда равно 101, флаг равен 0. Все агрегаты заканчиваются \
на своей отсечке.
"""),
        code("""
val = pl.read_csv(OUT / "ranking_validation.csv")
test = pl.read_csv(OUT / "ranking_test.csv")
comparison = (
    val.select(
        "name",
        "ndcg_10_positive",
        "candidate_recall",
        "train_groups",
        "train_rows",
        "fit_seconds",
    )
    .rename({"ndcg_10_positive": "validation_ndcg"})
    .join(
        test.select("name", pl.col("ndcg_10_positive").alias("control_ndcg")),
        on="name",
    )
)
display(
    comparison.with_columns(
        pl.col("name")
        .replace_strict(names, default=pl.col("name"))
        .alias("variant")
    ).select(
        "variant",
        "validation_ndcg",
        "control_ndcg",
        "candidate_recall",
        "train_groups",
        "train_rows",
        "fit_seconds",
    )
)
"""),
        markdown("""
## 3. Эффект размера пула

Здесь сравниваются модели, обученные на всех 17 датах. Меняется лимит кандидатов. \
Признаки, число деревьев и выбор отрицательных остаются одинаковыми.
"""),
        code("""
fig, ax = plt.subplots()
for family, label in [("light", "Без ALS"), ("als", "С ALS")]:
    part = val.filter(pl.col("name").str.starts_with(family + "_direct_")).sort(
        "limit"
    )
    if part.height:
        ax.plot(
            part["limit"], part["ndcg_10_positive"], marker="o", label=label
        )
ax.set(
    xlabel="Лимит кандидатов",
    ylabel="Валидационный NDCG@10 по запросам с целями",
)
ax.legend()
plt.show()
best = val.row(0, named=True)
note(
    f"Лучший новый вариант на валидации: **{names.get(best['name'], best['name'])}**, NDCG\
 {best['ndcg_10_positive']:.4f}."
)
"""),
        markdown("""
## 4. Как обучен каскад

Отборщик использует только RRF-балл, места и флаги источников. Он обучается с Logloss, \
содержит 80 деревьев и не более 15 листьев. Затем для выбранных ста объявлений строятся \
полные признаки и применяется основной LightGBM.

Обучающие сотни получены временными out-of-fold предсказаниями. Первые пять дат служат \
начальным обучением отборщика. Следующие даты разбиты на три блока по четыре дня. Для \
каждого блока отборщик обучен только на более ранних метках, уже доступных к началу блока.

Основной ранжировщик каскада обучается на 12 датах с такими предсказаниями. Прямой вариант\
 с пометкой «12 дней» обучен на этих же датах и служит контролем влияния самой \
архитектуры.

Для валидации и контроля используется отборщик, обученный на всех 17 обучающих датах. \
Метки валидации и контроля при этом не используются.
"""),
        code("""
folds = json.loads((OUT / "oof_folds.json").read_text())
display(
    pl.DataFrame(
        [
            {
                "train_from": min(f["train_days"]),
                "last_train_cutoff": max(f["train_days"]),
                "labels_available_by": max(f["train_days"]) + 1,
                "predict_from": min(f["predict_days"]),
                "predict_to": max(f["predict_days"]),
            }
            for f in folds
        ]
    )
)
selected = (
    pl.read_csv(OUT / "selector_coverage.csv")
    .filter(pl.col("prediction_day").is_in([-4, -3, -2, -1]))
    .sort("prediction_day")
)
display(
    selected.select(
        "prediction_day",
        "recall_before",
        "recall_after",
        "rows_before",
        "rows_after",
    )
)
display(pl.read_csv(OUT / "paired_cascade.csv"))
note(
    "Интервал показывает разницу NDCG каскада и прямого варианта на одинаковых 12 \
обучающих датах. Пользователи пересэмплируются вместе со всеми своими запросами."
)
"""),
        markdown("""
## 5. Какие цели выигрывают

Три группы целей определяются по истории до отсечки. Личная история включает просмотры и \
избранное пользователя. История других означает отсутствие собственных прошлых событий. \
Отсутствие событий до отсечки означает отсутствие объявления в доступном префиксе лога, \
его дата публикации неизвестна.

На графике измерена доля целевых пар запрос–объявление, попавших в top-10. Каждая пара \
имеет одинаковый вес. Это отдельный показатель от среднего NDCG по запросам.
"""),
        code("""
slices = pl.read_csv(OUT / "target_slices.csv").filter(
    (pl.col("split") == "test") & (pl.col("slice_type") == "target_history")
)
models = [
    "baseline_direct_100",
    FAMILY + "_matched_500",
    FAMILY + "_cascade_100",
]
grouped = (
    slices.filter(pl.col("name").is_in(models))
    .group_by("name", "slice")
    .agg(pl.col("target_pairs", "top10_hits").sum())
    .with_columns(
        (pl.col("top10_hits") / pl.col("target_pairs")).alias("hit_rate")
    )
)
labels = {
    "personal_history": "Личная история",
    "other_history": "История других",
    "no_prior_events": "Нет событий до отсечки",
}
fig, ax = plt.subplots(figsize=(12, 4))
x = np.arange(len(labels))
for i, name in enumerate(models):
    values = {
        r["slice"]: r["hit_rate"]
        for r in grouped.filter(pl.col("name") == name).to_dicts()
    }
    ax.bar(
        x + (i - 1) * 0.23,
        [values.get(k, 0) for k in labels],
        width=0.23,
        label=names[name],
    )
ax.set(
    xticks=x,
    xticklabels=list(labels.values()),
    ylabel="Доля целевых пар в top-10",
)
ax.legend()
plt.tight_layout()
plt.show()
"""),
        markdown("""
## 6. Стоимость применения к реальным запросам

Используются 5 000 запросов requests_extra по стабильному хешу и их исходные anchor. \
Статистики и история до нулевой отсечки берутся из сохранённых артефактов. Генерация \
источников измеряется отдельно.

После подготовки источников каждый вариант выполняется дважды. Во втором повторении \
порядок новых вариантов обратный. Общие статистики и история уже загружены. Для каскада \
полные признаки строятся только после отбора сотни.

Таблица описывает пакетный расчёт. Задержка одиночного онлайн-запроса и p95/p99 здесь не \
измерялись.
"""),
        code("""
probe = pl.read_csv(OUT / "probe_timings.csv")
cost = (
    probe.group_by("name")
    .agg(
        pl.col("after_retrieval_seconds").median(),
        pl.col(
            "selector_seconds",
            "feature_seconds",
            "score_seconds",
            "post_seconds",
        ).median(),
        pl.col("peak_process_rss_bytes").max(),
        pl.col("candidate_rows").first(),
    )
    .with_columns(
        (pl.col("peak_process_rss_bytes") / 2**30).alias("peak_rss_gib")
    )
)
display(
    cost.with_columns(
        pl.col("name")
        .replace_strict(names, default=pl.col("name"))
        .alias("variant")
    ).select(
        "variant",
        "candidate_rows",
        "selector_seconds",
        "feature_seconds",
        "score_seconds",
        "post_seconds",
        "after_retrieval_seconds",
        "peak_rss_gib",
    )
)
shared = json.loads((OUT / "probe/complete.json").read_text())
display(
    pl.DataFrame(
        [
            {
                "stage": r["stage"],
                "seconds": r["seconds"],
                "cache_hit": r.get("cache_hit", False),
            }
            for r in shared["source_costs"]
        ]
    )
)
note(
    "Стоимость генерации источников общая для вариантов одного семейства. Её нужно \
учитывать вместе с последующими этапами. Для прежнего CatBoost подготовка признаков, \
оценка и сортировка измерены одной операцией."
)
"""),
        markdown("""
## 7. Зафиксированное решение и контроль

Модель выбрана по валидации до открытия контрольных результатов. Если новые варианты не \
превышают прежний CatBoost, он остаётся действующим выбором.
"""),
        code("""
decision = json.loads((OUT / "selection.json").read_text())
note(
    f"Выбран по валидации: **{names.get(decision['chosen'], decision['chosen'])}**. \
Источник результата: {decision['origin']}."
)
display(
    pl.read_csv(OUT / "paired_vs_baseline.csv").filter(
        pl.col("split") == "test"
    )
)
note(
    "Парные интервалы рассчитаны относительно прежнего CatBoost с признаками источников. \
Они служат итоговым сравнением заранее зафиксированных вариантов."
)
"""),
    ]
    os.environ.setdefault("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    if os.name == "nt":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    reports = root / "report"
    reports.mkdir(parents=True, exist_ok=True)
    command = "`uv run --locked --group training --group eda python -X utf8 -m recsys.expanded.run`"
    for cells in [retrieval, ranking]:
        cells[0].source += (
            "\n\nПовторный запуск из корня проекта: "
            + command
            + ". Нужны исходные данные и завершённая предыдущая серия бейзлайнов."
        )
    for relative, cells in [
        ("baselines/04_candidate_pool.ipynb", retrieval),
        ("experiments/03_expanded_ranking.ipynb", ranking),
    ]:
        notebook = nbf.v4.new_notebook(
            cells=cells,
            metadata={
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
            },
        )
        NotebookClient(
            notebook,
            timeout=180,
            kernel_name="python3",
            resources={"metadata": {"path": str(Path.cwd())}},
        ).execute()
        nbf.validate(notebook)
        path = Path("notebooks") / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        nbf.write(notebook, path)
        nbf.write(notebook, reports / Path(relative).name)
        exporter = HTMLExporter()
        exporter.exclude_input = True
        html, _ = exporter.from_notebook_node(notebook)
        (reports / Path(relative).with_suffix(".html").name).write_text(html, encoding="utf-8")
    map_path = Path("notebooks/00_research_map.ipynb")
    if map_path.exists():
        book = nbf.read(map_path, as_version=4)
        title = "## Расширенный пул и каскад"
        text = (
            title + "\n\n[Размер пула и ALS](baselines/04_candidate_pool.ipynb)"
            "\n\n[Прямое ранжирование и каскад](experiments/03_expanded_ranking.ipynb)"
        )
        owned = next(
            (
                cell
                for cell in book.cells
                if cell.cell_type == "markdown" and cell.source.startswith(title)
            ),
            None,
        )
        if owned is None:
            book.cells.insert(1, markdown(text))
        else:
            owned.source = text
        nbf.write(book, map_path)
    baseline = ResearchConfig.load(Path(config.baseline_config))
    write_json(
        reports / "reference.json",
        {
            "baseline_output": baseline.output_dir,
            "new_output": config.output_dir,
            "notebooks_executed": True,
            "selection_file": "selection.json",
        },
    )
