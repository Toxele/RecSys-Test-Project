"""Preserve the historical notebook cells while updating corrected inputs and interpretation."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import nbformat
import polars as pl
from nbclient import NotebookClient

from recsys.baseline_data import BaselineConfig
from recsys.metrics import query_metrics, summarize_metrics
from recsys.replay.data import prepare

DIRECTORY = Path("notebooks/baselines")
OUT = Path("artifacts/reranking-corrected-replay-v1")


def load(name: str, *, trained: bool = True) -> nbformat.NotebookNode:
    template = Path("artifacts/baseline-replay-v1/templates") / f"{name}.ipynb"
    nb = nbformat.read(template if template.exists() else DIRECTORY / f"{name}.ipynb", as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    nb.cells[0].source = (
        "**Исправленная версия первого сравнения.** Сохранены исходные разделы, модели, "
        "даты и выборка пользователей. На каждом срезе оставлен последний просмотр "
        "пользователя в каждом рынке. Основной NDCG считается по запросам с целями. "
        "Все модели обучены заново. Контрольные даты уже рассматривались раньше, "
        "здесь они служат для воспроизведения исторического сравнения."
    )
    if not trained:
        nb.cells[0].source = (
            "**Полное повторное обучение запущено.** Разделы и состав моделей восстановлены "
            "по исходному ноутбуку. Результаты всех ячеек будут записаны после завершения "
            "обучения на исправленных запросах."
        )
    return nb


def markdown_findings(nb: nbformat.NotebookNode) -> None:
    """Store computed prose in the next existing Markdown cell, preserving the section layout."""
    for position, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        findings = [output.get("data", {}).get("text/markdown") for output in cell.outputs]
        findings = [text for text in findings if text]
        if not findings:
            continue
        remove = set()
        for statement in ast.parse(cell.source).body:
            if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
                continue
            call = statement.value
            if (
                isinstance(call.func, ast.Name)
                and call.func.id == "display"
                and len(call.args) == 1
                and isinstance(call.args[0], ast.Call)
                and isinstance(call.args[0].func, ast.Name)
                and call.args[0].func.id == "Markdown"
            ):
                remove.update(range(statement.lineno - 1, statement.end_lineno))
        cell.source = "\n".join(
            line for n, line in enumerate(cell.source.splitlines()) if n not in remove
        )
        cell.outputs = [
            output for output in cell.outputs if not output.get("data", {}).get("text/markdown")
        ]
        target = next(c for c in nb.cells[position + 1 :] if c.cell_type == "markdown")
        heading, separator, body = target.source.partition("\n\n")
        target.source = heading + "\n\n" + "\n\n".join(findings) + separator + body


def save(nb: nbformat.NotebookNode, name: str, *, execute: bool) -> None:
    path = DIRECTORY / f"{name}_draft.ipynb"
    if execute:
        NotebookClient(nb, timeout=300, resources={"metadata": {"path": str(Path.cwd())}}).execute()
        markdown_findings(nb)
    nbformat.write(nb, path)
    print(f"{'Executed' if execute else 'Prepared'} faithful {path}", flush=True)


def classic(*, execute: bool) -> None:
    nb = load("01_classic_comparison", trained=execute)
    nb.cells[1].source = nb.cells[1].source.replace("classic.toml", "classic_replay.toml")
    nb.cells[1].source = nb.cells[1].source.replace("recsys-classic", "python -m recsys.replay.run")
    nb.cells[1].source = (
        nb.cells[1]
        .source.replace(
            "uv sync --locked --group training --group tracking --group eda",
            "uv sync --locked --group training --group tracking --group eda --group neural",
        )
        .replace(
            "uv run --locked --group training --group tracking python",
            "uv run --locked --group training --group tracking --group eda --group neural python",
        )
    )
    nb.cells[1].source = nb.cells[1].source.replace(
        "Для отдельного направления доступен параметр `--methods`, "
        "например `--methods implicit_als`.",
        "Команда повторяет подготовку данных и полное сравнение моделей.",
    )
    nb.cells[2].source = nb.cells[2].source.replace("classic.toml", "classic_replay.toml")
    nb.cells[3].source = nb.cells[3].source.replace(
        "Для оценки сохранены прежние запросы пользовательской выборки, до 3000 запросов на дату.",
        "Сохранены исходная выборка 1% пользователей и лимит 3000 запросов на дату. "
        "Для пользователя оставлен один последний просмотр в каждом рынке за 6 часов до T.",
    )
    nb.cells[9].source = (
        "## 7. Итоговое качество\n\nNDCG@10 оценивает порядок первых десяти объявлений. "
        "Основная оценка усредняется по запросам с целями. Отдельно приведён NDCG "
        "по всем запросам с нулём для запросов без целей. В знаменателе остаются все "
        "допустимые цели запроса, включая отсутствующие в кандидатах. "
        "Recall@100 показывает долю найденных целей и усредняется по запросам с целями."
    )
    text = nb.cells[10].source
    old = '((pl.col("ndcg_10") * pl.col("queries")).sum() / pl.col("queries").sum()).alias("ndcg"),'
    new = (
        old.replace('alias("ndcg")', 'alias("ndcg_all")')
        + "\n"
        + (
            '((pl.col("ndcg_10_positive") * pl.col("queries_with_targets")).sum() '
            '/ pl.col("queries_with_targets").sum()).alias("ndcg"),'
        )
    )
    if old not in text:
        raise ValueError("Original classic aggregation changed")
    nb.cells[10].source = text.replace(old, new).replace(
        'pl.col("ndcg_positive").round(4)', 'pl.col("ndcg_all").round(5)'
    )
    nb.cells[11].source = (
        nb.cells[11]
        .source.replace(
            "artifacts/baseline-v1/classifier_no_week/test_queries.parquet",
            "artifacts/reranking-corrected-replay-v1/catboost_classifier/test_queries.parquet",
        )
        .replace(
            "previous_score = previous[",
            'previous = previous.filter(pl.col("relevant_items") > 0)\nprevious_score = previous[',
        )
    )
    nb.cells[11].source = nb.cells[11].source.replace("по всем запросам", "по запросам с целями")
    nb.cells[11].source = nb.cells[11].source.replace(
        "Предыдущий CatBoost baseline", "CatBoost на исходной сотне"
    )
    nb.cells[15].source = (
        nb.cells[15]
        .source.replace(
            "from recsys.baseline_data import BaselineConfig, prepare_all",
            "from recsys.baseline_data import BaselineConfig\n"
            "from recsys.replay.data import prepare as prepare_all",
        )
        .replace('["ndcg_10"]', '["ndcg_10_positive"]')
    )
    nb.cells[17].source = nb.cells[17].source.replace(
        'metrics = pl.read_parquet(OUTPUT / "-1" / f"{method}_metrics.parquet")',
        'metrics = pl.read_parquet(OUTPUT / "-1" / f"{method}_metrics.parquet")'
        '.filter(pl.col("relevant_items") > 0)',
    )
    nb.cells[
        18
    ].source = (
        "## 10. Выводы\n\nМетод выбирается по валидации −3 и −2, контроль −1 показан отдельно."
    )
    nb.cells[19].source = nb.cells[19].source.replace(
        "Предыдущий выбранный CatBoost baseline", "CatBoost на исходной сотне"
    )
    nb.cells[
        20
    ].source = """Персонализированный граф использует ту же структуру совместных взаимодействий,
что граф опорного объявления. Их сравнение показывает результат добавления недавних интересов
пользователя на одинаковых запросах и целях.

Разрыв между фактическим и идеальным порядком показывает резерв ранжирования найденных объявлений.
Следующий ноутбук сравнивает модели, которые обучаются упорядочивать фиксированную сотню кандидатов.
Дополнительное покрытие разных источников далее рассматривается отдельно от этого эффекта.

Для продолжения используются исправленные оценки выше.
Код направлений находится в `src/recsys/baselines`, результаты и предсказания
в `artifacts/classic-corrected-replay-v1`."""
    if execute:
        table = pl.read_csv("artifacts/classic-corrected-replay-v1/comparison.csv")
        val = (
            table.filter(pl.col("split") == "validation")
            .group_by("method")
            .agg(
                (
                    (pl.col("ndcg_10_positive") * pl.col("queries_with_targets")).sum()
                    / pl.col("queries_with_targets").sum()
                ).alias("ndcg")
            )
            .sort("ndcg", descending=True)
        )
        winner = val.row(0, named=True)
        nb.cells[20].source = (
            f"На исправленной валидации лучший NDCG@10 получил `{winner['method']}`: "
            f"{winner['ndcg']:.4f}. Результаты всех методов и разница по датам показаны выше.\n\n"
            + nb.cells[20].source
        )
    save(nb, "01_classic_comparison", execute=execute)


def reranking(*, execute: bool) -> None:
    nb = load("02_reranking_comparison", trained=execute)
    for cell in nb.cells:
        cell.source = cell.source.replace("artifacts/reranking-v2", str(OUT).replace("\\", "/"))
        cell.source = cell.source.replace(
            "configs/experiments/reranking.toml", "configs/experiments/reranking_replay.toml"
        )
    nb.cells[7].source = nb.cells[7].source.replace(
        "Существующие CatBoost переиспользуются при совпадении протокола и подготовленных данных.",
        "Все шесть моделей обучаются заново на исправленных запросах.",
    )
    nb.cells[9].source = nb.cells[9].source.replace(
        "Общая оценка усредняется по всем запросам. Запросы без целей получают ноль.\n"
        "Дополнительно показан NDCG по запросам с целями.",
        "Основная оценка усредняется по запросам с целями. Дополнительно показан NDCG "
        "по всем запросам, с нулём для запросов без целей.",
    )
    nb.cells[10].source = (
        nb.cells[10]
        .source.replace(
            'pl.col("ndcg_10").alias("val_ndcg")', 'pl.col("ndcg_10_positive").alias("val_ndcg")'
        )
        .replace('pl.col("ndcg_10_positive").round(4)', 'pl.col("ndcg_10").round(5)')
    )
    nb.cells[10].source = (
        nb.cells[10]
        .source.replace('pl.col("ndcg_10").round(5),', 'pl.col("ndcg_10_positive").round(4),', 1)
        .replace('quality["ndcg_10"]', 'quality["ndcg_10_positive"]')
    )
    nb.cells[10].source = nb.cells[10].source.replace("по всем запросам", "по запросам с целями")
    nb.cells[14].source = nb.cells[14].source.replace("['ndcg_10']", "['ndcg_10_positive']")
    nb.cells[15].source = """## 9. Выводы

Все шесть моделей оценены на одних исправленных запросах и готовых сотнях кандидатов.
Классификатор и ранжировщики используют один набор числовых признаков.
MLP и трансформеры дополнительно получают одинаковую историю пользователя.

Разница между MLP и трансформером показывает результат обработки этой истории attention
в данной конфигурации. Вариант Tversky сравнивается с тем же трансформером и отдельной
функцией потерь. Выбор лучшей эпохи использует только валидацию.

Следующий эксперимент должен отдельно проверить расширение обучения и изменение кандидатов.
Результаты этого сравнения относятся к исходной выборке 1% пользователей.
Код находится в `src/recsys/reranking`, конфигурация в `configs/experiments/reranking_replay.toml`.
Модели, предсказания и кривые обучения сохранены
в `artifacts/reranking-corrected-replay-v1` и MLflow."""
    if execute:
        results = pl.read_csv(OUT / "comparison.csv")
        chosen = json.loads((OUT / "selected.json").read_text())["method"]
        values = results.filter((pl.col("method") == chosen) & (pl.col("split") == "test")).row(
            0, named=True
        )
        nb.cells[15].source += (
            f"\n\nПо валидации выбран `{chosen}`. Его контрольный NDCG@10 по запросам с целями "
            f"равен {values['ndcg_10_positive']:.4f}. "
            "Сравнение Tversky и доверительные интервалы приведены выше."
        )
    save(nb, "02_reranking_comparison", execute=execute)


def render() -> None:
    protocol = BaselineConfig.load(Path("configs/experiments/baseline_replay.toml"))
    parts = [path for _, role, path in prepare(protocol) if role == "test"]
    q = pl.concat([pl.read_parquet(path / "queries.parquet") for path in parts])
    t = pl.concat([pl.read_parquet(path / "targets.parquet") for path in parts])
    rows = []
    for method in pl.read_csv(OUT / "comparison.csv")["method"].unique():
        predictions = pl.read_parquet(OUT / method / "test_predictions.parquet")
        metric = summarize_metrics(query_metrics(q, t, predictions.filter(pl.col("rank") <= 10)))
        rows.append(
            {"method": method, "split": "test", "recall_10_positive": metric["recall_100_positive"]}
        )
    pl.DataFrame(rows).write_csv(OUT / "shortlist_metrics.csv")
    classic(execute=True)
    reranking(execute=True)


if __name__ == "__main__":
    render()
