from __future__ import annotations

import json
import textwrap
from pathlib import Path

import nbformat
import polars as pl
from nbclient import NotebookClient
from nbconvert import HTMLExporter

from recsys.als_features.factors import FEATURES, config


def prerequisite_text() -> str:
    return """### Входные данные и воспроизведение

Все входы этого отчёта находятся в `artifacts/error-analysis-v1`.
Список файлов проверяется командой из корня проекта:

```text
uv run --locked python -m recsys.review_bundle check
```

Для просмотра на другой машине нужен архив `review-inputs.zip`, подготовленный
рядом с результатами. После клонирования проекта и переноса архива:

```text
uv sync --locked --group eda
uv run --locked python -m recsys.review_bundle unpack --file artifacts/review-inputs.zip
```

После этого ячейки отчёта можно выполнить заново. Архив содержит ноутбуки
и таблицы исследования. Он воспроизводит расчёты и графики по готовым результатам.
Для повторного обучения отдельно нужны исходный датасет, временные срезы,
кандидаты и конфигурации экспериментов.
"""


def update_existing() -> None:
    for folder, name in [
        ("validation", "03_cold_target_audit"),
        ("experiments", "06_ranking_errors_and_features"),
    ]:
        path = Path("notebooks") / folder / f"{name}.ipynb"
        notebook = nbformat.read(path, as_version=4)
        notebook.cells = [
            c
            for c in notebook.cells
            if not (
                c.cell_type == "markdown"
                and c.source.startswith("### Входные данные и воспроизведение")
            )
        ]
        notebook.cells.insert(1, nbformat.v4.new_markdown_cell(prerequisite_text()))
        nbformat.write(notebook, path)
        html, _ = HTMLExporter().from_notebook_node(notebook)
        (Path("artifacts/error-analysis-v1") / f"{name}.html").write_text(html, encoding="utf-8")


def coverage_table() -> None:
    cfg = config()
    root = Path(cfg["output_dir"])
    rows = []
    for day in cfg["train_days"] + cfg["validation_days"]:
        features = pl.read_parquet(root / str(day) / "features.parquet")
        pool = pl.read_parquet(
            Path(cfg["integration_dir"]) / str(day) / "pool_als_1.parquet"
        ).filter(pl.col("rank") <= 300)
        features = features.join(
            pool.select("request_id", "item_id", "source_implicit_als_native"),
            on=["request_id", "item_id"],
        )
        marker = json.loads((root / str(day) / "factors.complete.json").read_text(encoding="utf-8"))
        for native in [0, 1]:
            part = features.filter(pl.col("source_implicit_als_native") == native)
            rows.append(
                {
                    "day": day,
                    "validation": day in cfg["validation_days"],
                    "native_als": native,
                    "rows": part.height,
                    "dot_known": int(part[FEATURES[2]].sum()),
                    "cosine_known": int(part[FEATURES[3]].sum()),
                    "factor_seconds": marker["cost"]["seconds"],
                    "verified_native_pairs": marker["native_score_pairs_verified"],
                    "max_native_error": marker["max_native_score_error"],
                }
            )
    pl.DataFrame(rows).write_csv(root / "factor_coverage.csv")


def build(execute: bool = True) -> None:
    cfg = config()
    root = Path(cfg["output_dir"])
    cells = []

    def md(text: str) -> None:
        cells.append(nbformat.v4.new_markdown_cell(textwrap.dedent(text).strip()))

    def code(text: str) -> None:
        cells.append(nbformat.v4.new_code_cell(textwrap.dedent(text).strip()))

    md("""
    # ALS-сходства для найденных кандидатов

    **Вопрос.** Помогут ли полные ALS-представления поднять релевантные объявления,
    которые уже найдены, но стоят далеко от начала списка?

    Сначала сравниваются цели из истории других пользователей и объявления
    без личной истории в близких retrieval-позициях. Затем проверяется один
    блок признаков на неизменном пуле Top-300.
    """)
    md("""
    ### Данные и порядок расчётов

    Обучение использует дни −21…−5. Валидация использует дни −4 и −3.
    Для каждого дня ALS обучается на предшествующих 14 днях, включая события
    до отсечки. Факторы будущих дней в расчёт признаков не попадают.

    Полный запуск из корня:
    `uv run --locked --group training --group eda python -m recsys.als_features.run`.
    Нужны исходные данные из `configs/experiments/baseline.toml`, датированные
    матрицы `artifacts/classic-cache`, запросы и цели `artifacts/research-v1`,
    протокол `artifacts/temporal-full-v2`, кандидаты и baseline `artifacts/integration-v1`,
    результаты предыдущей диагностики `artifacts/error-analysis-v1`.
    Эти входы созданы предыдущими исследовательскими итерациями. При их отсутствии
    запуск останавливается и сообщает недостающий путь.

    Для повторного выполнения только отчёта достаточно архива с таблицами:
    `uv run --locked python -m recsys.review_bundle unpack --file artifacts/review-inputs.zip`.
    Точный список входов отчёта проверяется командой
    `uv run --locked python -m recsys.review_bundle check --include-als`.
    """)
    code("""
    import json
    from pathlib import Path
    import numpy as np
    import polars as pl
    import matplotlib.pyplot as plt
    from IPython.display import display, Markdown
    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'pyproject.toml').exists())
    ART = ROOT / 'artifacts/full-als-v1'
    plt.rcParams.update({'figure.figsize': (11, 4), 'axes.grid': True, 'grid.alpha': .2})
    counts = pl.read_csv(ART / 'rank_conditioned_counts.csv')
    comparison = pl.read_csv(ART / 'rank_conditioned_comparison.csv')
    bins = pl.Enum(['01-20', '21-50', '51-100', '101-300'])
    counts = counts.with_columns(pl.col('rank_bin').cast(bins))
    comparison = comparison.with_columns(pl.col('rank_bin').cast(bins))
    result = json.loads((ART / 'model/result.json').read_text(encoding='utf-8'))
    """)
    md("""
    ### Сопоставимые стартовые позиции

    Retrieval rank обозначает позицию после объединения источников, до ранкера.
    Retrieval score является суммой голосов источников с поправкой на их ранги.
    Для каждой найденной цели из чужой истории выбирается объявление того же запроса
    без целевого контакта в следующие сутки и без личной истории до отсечки.
    Выбор ограничен тем же диапазоном рангов и расстоянием не больше 10 позиций.
    Из доступных объявлений берётся ближайшее по retrieval score.

    Одно сравниваемое объявление может быть выбрано для нескольких целей.
    Средние сначала считаются внутри запроса, затем по запросам.
    Нулевая метка означает отсутствие целевого контакта в окне наблюдения.
    """)
    code("""
    totals = counts.group_by('rank_bin').agg(
        pl.col('retrieved_other_targets', 'matched_pairs',
               'matched_queries', 'distinct_negative_pairs').sum()
    ).sort('rank_bin').with_columns(
        (pl.col('matched_pairs') / pl.col('retrieved_other_targets')).alias('matched_share'))
    display(totals)
    matched = int(counts['matched_pairs'].sum())
    found = int(counts['retrieved_other_targets'].sum())
    display(Markdown(f'Подобрано **{matched:,} пар из {found:,} найденных целей**. '
                     'Столбец matched_share показывает покрытие сравнения в каждом диапазоне.'))
    """)
    md("""
    ### Признаки при близких рангах

    ALS rank является позицией в собственном списке ALS. Значение 101 означает
    отсутствие в его Top-100. Views за 7 дней считает просмотры объявления всеми
    пользователями за неделю до отсечки. Same location равен единице при совпадении
    локации объявления и опорного объявления.

    На графиках каждый день имеет одинаковый вес. Средние retrieval-ранги нужны,
    чтобы видеть оставшуюся разницу стартовых позиций после подбора пар.
    """)
    code("""
    labels = {'positive': 'Цели из чужой истории', 'negative': 'Без целевого контакта'}
    features = [('retrieval_rank', 'Позиция до ранкера'),
                ('source_implicit_als_rank', 'Позиция ALS'),
                ('views_7d', 'Просмотры за неделю')]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (feature, title) in zip(axes, features):
        for group, label in labels.items():
            part = comparison.filter((pl.col('feature') == feature) & (pl.col('group') == group))
            part = part.group_by('rank_bin').agg(pl.col('mean_equal_query').mean()).sort('rank_bin')
            ax.plot(part['rank_bin'], part['mean_equal_query'], marker='o', label=label)
        ax.set_title(title)
        ax.set_xlabel('Диапазон retrieval-рангов')
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.show()
    """)
    md("""
    ### Полные ALS-представления

    После подбора пар средние retrieval-позиции отличаются примерно на одну
    позицию. Во всех четырёх диапазонах цели имеют более высокий ранг в ALS.
    За пределами первых 20 позиций у целей также меньше среднее число просмотров.
    Значит, стоит проверить признаки соответствия конкретному пользователю
    и опорному объявлению для всего пула кандидатов.

    User–candidate dot product является скалярным произведением векторов пользователя
    и объявления. Чем выше значение, тем выше ALS оценивает их соответствие.
    Anchor–candidate cosine измеряет близость двух объявлений по их аудитории.
    Значение около единицы соответствует близким направлениям векторов.

    Оба значения рассчитываются для всех кандидатов с известными векторами,
    включая объявления вне собственного Top-100 ALS. При отсутствии вектора
    записывается ноль и отдельный флаг отсутствия. В таблице показано покрытие,
    а на графиках сходства усредняются по парам сравнения, где векторы
    доступны для обоих объявлений.
    """)
    code("""
    coverage = pl.read_csv(ART / 'factor_coverage.csv').filter(pl.col('validation'))
    display(coverage.group_by('native_als').agg(pl.col('rows', 'dot_known', 'cosine_known').sum())
            .with_columns((pl.col('dot_known')/pl.col('rows')).alias('dot_share'),
                          (pl.col('cosine_known')/pl.col('rows')).alias('cosine_share')))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, feature, title in zip(axes, ['dot_when_known', 'cosine_when_known'],
                                  ['Пользователь и кандидат', 'Опорное объявление и кандидат']):
        for group, label in labels.items():
            part = comparison.filter((pl.col('feature') == feature) & (pl.col('group') == group))
            part = part.group_by('rank_bin').agg(pl.col('mean_equal_query').mean()).sort('rank_bin')
            ax.plot(part['rank_bin'], part['mean_equal_query'], marker='o', label=label)
        ax.set_title(title)
        ax.set_xlabel('Диапазон retrieval-рангов')
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.show()
    """)
    md("""
    ### Как часто сходство выделяет цель

    В каждой подобранной паре проверяется, у какого объявления сходство выше.
    Совпадение значений даёт половину балла. Результаты сначала усредняются
    внутри запроса, затем по запросам. Интервалы получены повторной выборкой
    пользователей с сохранением всех их запросов.

    Отдельный разрез содержит пары, где оба объявления отсутствуют в Top-100 ALS.
    Для них прежние ALS-ранги равны 101. Полные сходства добавляют численное
    различие между такими кандидатами. Проверка ранкером покажет вклад этого
    различия в NDCG@10.
    """)
    code("""
    separation = pl.read_csv(ART / 'paired_factor_separation.csv')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for ax, segment, title in zip(axes, ['all', 'both_outside'],
                                 ['Все подобранные пары', 'Оба объявления вне Top-100 ALS']):
        part = separation.filter((pl.col('rank_bin') == 'all') &
                                 (pl.col('native_segment') == segment)).sort('feature')
        point = part['query_mean'].to_numpy() * 100
        error = np.vstack([point - part['ci_low'].to_numpy() * 100,
                           part['ci_high'].to_numpy() * 100 - point])
        ax.errorbar(point, [0, 1], xerr=error, fmt='o', capsize=5)
        ax.set_yticks([0, 1], ['Опорное объявление', 'Пользователь'])
        ax.set_xlim(40, 80)
        ax.set_ylim(-.5, 1.5)
        ax.axvline(50, linestyle=':', color='gray')
        ax.set_xlabel('Доля сравнений с большим сходством цели, %')
        ax.set_title(title)
        for i, value in enumerate(point):
            ax.annotate(f'{value:.1f}%', (value, i), xytext=(0, 12),
                        textcoords='offset points', ha='center')
    plt.tight_layout()
    fig.savefig(ART / 'paired_factor_winrate.png', dpi=140, bbox_inches='tight')
    plt.show()
    display(separation.filter((pl.col('rank_bin') == 'all') &
                              pl.col('native_segment').is_in(['all', 'both_outside']))
            .select('native_segment', 'feature', 'pairs', 'queries',
                    'query_mean', 'ci_low', 'ci_high'))
    """)
    md("""
    ### Проверка ранкером

    LightGBM получает прежние 33 признака и четыре новых поля: два сходства и
    два флага наличия векторов. Совпадают запросы, кандидаты, положительные пары,
    выбранные отрицательные пары и параметры обучения.

    NDCG@10 усредняется по запросам с целями. Знаменатель учитывает все цели,
    включая отсутствующие в Top-300. Интервал разницы получается повторной
    выборкой пользователей с сохранением всех их запросов.
    """)
    code("""
    delta = result['delta_ndcg_10']
    baseline = result['ndcg_10_positive'] - delta
    display(pl.DataFrame({'model': ['Quality baseline', '+ Полные ALS-сходства'],
                          'NDCG@10': [baseline, result['ndcg_10_positive']]}))
    ablation_path = ART / 'feature_ablation.csv'
    if ablation_path.exists():
        display(pl.read_csv(ablation_path).select(
            'name','ndcg_10_positive','delta_ndcg_10','ci_low','ci_high'))
    slices = pl.read_csv(ART / 'target_slices.csv').group_by('dimension', 'slice').agg(
        pl.col('targets', 'baseline_top10', 'new_top10').sum()
    ).with_columns((pl.col('new_top10') - pl.col('baseline_top10')).alias('top10_difference'))
    display(slices.sort('dimension', 'slice'))
    daily = pl.read_csv(ART / 'model/daily.csv')
    display(daily.select('day', 'ndcg_10_positive'))
    low, high = result['ci_low'], result['ci_high']
    if low > 0:
        conclusion = 'На этой валидации новый блок дал устойчивый положительный прирост.'
    elif high < 0:
        conclusion = 'На этой валидации новый блок устойчиво снижает качество.'
    else:
        conclusion = 'Интервал включает ноль. Подтверждённого прироста пока нет.'
    display(Markdown(f'Изменение NDCG@10: **{delta:+.6f}**. '
                     f'95% интервал: [{low:+.6f}, {high:+.6f}]. {conclusion} '
                     'Рабочий профиль остаётся зафиксированным. '
                     'Разрезы показывают, на каких целях изменяется выдача.'))
    """)
    path = Path("notebooks/experiments/07_full_als_and_matched_ranks.ipynb")
    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
    )
    nbformat.write(notebook, path)
    if not execute:
        return
    NotebookClient(
        notebook, timeout=300, resources={"metadata": {"path": str(Path.cwd())}}
    ).execute()
    nbformat.write(notebook, path)
    html, _ = HTMLExporter().from_notebook_node(notebook)
    (root / "07_full_als_and_matched_ranks.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    coverage_table()
    update_existing()
    build()
