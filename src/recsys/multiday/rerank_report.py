from __future__ import annotations

import json
from pathlib import Path

import nbformat
import polars as pl
from nbclient import NotebookClient
from nbconvert import HTMLExporter

from recsys.baseline import paired_interval
from recsys.expanded.config import write_json
from recsys.multiday.rerank_data import config
from recsys.multiday.rerank_train import CASES
from recsys.representations.reports import code, md, setup


def run() -> None:
    cfg = config()
    root = Path(cfg["output_dir"])
    results = [
        json.loads((root / "models" / name / "result.json").read_text(encoding="utf-8"))
        for name in CASES
    ]
    reference = json.loads((Path(cfg["reference_dir"]) / "result.json").read_text(encoding="utf-8"))
    results.append(
        {
            "name": "validation_frozen",
            "split": "validation",
            **reference,
            "delta_ndcg_10": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
        }
    )
    # Keep the displayed reference name independent of the original model's name.
    results[-1]["name"] = "validation_frozen"
    table = pl.DataFrame(results, strict=False)
    table.write_csv(root / "model_comparison.csv")
    comparisons = []
    for split in ["rolling", "validation"]:
        a = pl.read_parquet(root / "models" / f"{split}_control" / "validation_metrics.parquet")
        b = pl.read_parquet(root / "models" / f"{split}_updated" / "validation_metrics.parquet")
        comparisons.append(
            {
                "split": split,
                **paired_interval(
                    a.filter(pl.col("relevant_items") > 0),
                    b.filter(pl.col("relevant_items") > 0),
                    cfg["seed"],
                ),
            }
        )
    pl.DataFrame(comparisons).write_csv(root / "candidate_effect.csv")
    frozen = pl.read_parquet(Path(cfg["reference_dir"]) / "validation_metrics.parquet")
    refreshed = pl.read_parquet(root / "models/validation_baseline/validation_metrics.parquet")
    drift = paired_interval(
        frozen.filter(pl.col("relevant_items") > 0),
        refreshed.filter(pl.col("relevant_items") > 0),
        cfg["seed"],
    )
    write_json(root / "baseline_drift.json", drift)
    coverage = []
    for day in cfg["train_days"] + cfg["validation_days"]:
        metadata = json.loads(
            (root / "factors" / str(day) / "features.complete.json").read_text(encoding="utf-8")
        )
        coverage.append(
            {"day": day, **{k: metadata[k] for k in ["rows", "dot_coverage", "cosine_coverage"]}}
        )
    pl.DataFrame(coverage).write_csv(root / "factor_coverage.csv")
    initial = setup()
    initial.source = initial.source.replace("artifacts/representation-eda-v1", cfg["output_dir"])
    cells = [
        md("""
    # Междневной retrieval и итоговый Top-10

    **Вопрос.** Улучшит ли выбранный источник на 7 дней NDCG@10 после ограничения
    Top-300 и переобучения ранкера с полными ALS-сходствами?
    """),
        md("""
    ### Данные и сравнения

    Основное обучение: дни −21…−5, валидация −4 и −3.
    Ранняя проверка: обучение −21…−9, оценка −8 и −7.
    На ранних срезах ранкер не получает более поздних обучающих меток.
    Окно retrieval выбрано по ранним срезам, поэтому они также являются
    исследовательской валидацией. Финальный контроль −2 и −1 остаётся закрытым.

    Отчёт использует `model_comparison.csv`, `candidate_effect.csv` и
    `factor_coverage.csv` в `artifacts/multiday-rerank-v1`.
    Полная подготовка и обучение:
    `uv run --locked --group training --group eda python -m recsys.multiday.rerank`.
    Нужны данные, сохранённый протокол, исходные источники, старые признаки,
    графовые матрицы и выбранный источник `artifacts/multiday-v1`.
    """),
        initial,
        md("""
    ### Как отделяются эффекты

    Baseline использует прежний пул и признаки на общем восстановленном снимке ALS.
    Frozen является сохранённым результатом предыдущего эксперимента.
    Control сохраняет прежних
    кандидатов, добавляет признаки междневного источника и обновлённый RRF-score.
    Updated использует новый Top-300 с теми же признаками, что Control.

    У всех моделей одинаковые параметры LightGBM. В основном Control сохраняются
    также точные обучающие пары и метки прежней ALS-модели. В Updated пары
    меняются вместе с составом кандидатов. Все попавшие в пул положительные примеры сохраняются,
    на запрос выбираются до 20 отрицательных примеров по прежнему hash-правилу.
    """),
        code("""
    table = pl.read_csv(ART/'model_comparison.csv')
    display(table.select('name','split','ndcg_10_positive','delta_ndcg_10','ci_low','ci_high')
            .sort('split','name'))
    fig, axes = plt.subplots(1,2,figsize=(12,4))
    for ax, split in zip(axes,['rolling','validation']):
        part = table.filter(pl.col('split') == split).sort('name')
        ax.bar([n.split('_',1)[1] for n in part['name']],part['ndcg_10_positive'])
        ax.set_title('Ранняя проверка' if split == 'rolling' else 'Основная валидация')
        ax.set_ylabel('NDCG@10')
    plt.tight_layout()
    fig.savefig(ART/'multiday_ndcg.png',dpi=140,bbox_inches='tight')
    plt.show()
    """),
        md("""
    ### Новые кандидаты и дополнительные признаки

    Разница Updated минус Control оценивает изменение состава кандидатов при
    одинаковом наборе признаков и параметрах обучения. Разница с Baseline
    показывает результат всего обновления.

    NDCG усредняется по запросам с целями. IDCG использует все допустимые цели,
    включая отсутствующие в кандидатах. Интервалы разницы получены повторной
    выборкой целых пользователей с сохранением их запросов.
    """),
        code("""
    effects = pl.read_csv(ART/'candidate_effect.csv')
    display(effects)
    for row in effects.iter_rows(named=True):
        display(Markdown(f"**{row['split']}:** эффект кандидатов "
            f"{row['delta_ndcg_10']:+.6f}, интервал "
            f"[{row['ci_low']:+.6f}, {row['ci_high']:+.6f}]."))
    """),
        md("""
    ### Покрытие ALS-признаков

    Для каждого дня восстановлены прежние ALS-модели на данных до отсечки.
    Сохранены векторы объединения старого и нового Top-300. Флаги отсутствия
    отражают отсутствие в самой модели, а не случайное отсутствие вектора в кэше.
    Для исходных кандидатов проверены scores, наличие факторов и устойчивые cosine.
    Изменения cosine у почти нулевых векторов записаны отдельно.
    Все три варианта используют одни восстановленные признаки. Дополнительно
    измеряется разница повторно обученного Baseline с предыдущим Frozen.
    """),
        code("""
    coverage = pl.read_csv(ART/'factor_coverage.csv')
    display(coverage)
    display(json.loads((ART/'baseline_drift.json').read_text(encoding='utf-8')))
    updated = table.filter(pl.col('name') == 'validation_updated').row(0,named=True)
    if updated['ci_low'] > 0:
        conclusion = 'Основная валидация подтверждает прирост всего обновления.'
    elif updated['ci_high'] < 0:
        conclusion = 'Обновление снижает качество на основной валидации.'
    else:
        conclusion = 'Интервал разницы с прежним ранкером включает ноль.'
    display(Markdown(f"NDCG@10 обновлённой системы: **{updated['ndcg_10_positive']:.6f}**. "
                     f'{conclusion} Рабочие профили остаются зафиксированными.'))
    """),
        md("""
    ### Следующий выбор

    Решение о более сложных представлениях опирается на два результата:
    дополнительное покрытие источника и использование этого покрытия ранкером.
    Если источник находит новые цели, а NDCG растёт слабо, следующий вопрос
    относится к признакам и ранжированию найденных объявлений.
    """),
    ]
    path = Path("notebooks/experiments/08_multiday_ranking.ipynb")
    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
    )
    nbformat.write(notebook, path)
    NotebookClient(
        notebook, timeout=300, resources={"metadata": {"path": str(Path.cwd())}}
    ).execute()
    nbformat.write(notebook, path)
    html, _ = HTMLExporter().from_notebook_node(notebook)
    (root / "08_multiday_ranking.html").write_text(html, encoding="utf-8")
    write_json(
        root / "report.complete.json", {"cells": len(cells), "models": 6, "control_read": False}
    )
    print(table, flush=True)


if __name__ == "__main__":
    run()
