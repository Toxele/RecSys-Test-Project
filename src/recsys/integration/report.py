from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

import nbformat
import polars as pl
from nbclient import NotebookClient
from nbconvert import HTMLExporter

from recsys.integration.data import KEYS
from recsys.integration.models import compare


def diagnostics(root: Path) -> None:
    plans = json.loads((root / "all_models.json").read_text(encoding="utf-8"))
    reference = Path("artifacts/eda-checkpoint/history-v1")
    context = pl.read_parquet(reference / "target_metrics.parquet").filter(
        pl.col("variant") == "baseline"
    )
    query_context = (
        pl.read_parquet(reference / "query_metrics.parquet")
        .filter(pl.col("variant") == "baseline")
        .select("request_id", "cohort")
    )
    target_rows, cohort_rows = [], []
    for spec in plans:
        directory = root / "models" / spec["name"]
        metrics = pl.read_parquet(directory / "validation_metrics.parquet")
        grouped = metrics.filter(pl.col("relevant_items") > 0).join(query_context, on="request_id")
        cohort_rows.append(
            grouped.group_by("cohort")
            .agg(pl.len().alias("queries"), pl.col("ndcg_10", "recall_100").mean())
            .with_columns(pl.lit(spec["name"]).alias("name"))
        )
        for day in [-4, -3]:
            target = context.filter(pl.col("day") == day).drop("hit", "base_hit")
            base = pl.read_parquet(root / str(day) / "pool_light_0.parquet").filter(
                pl.col("rank") <= 100
            )
            if spec.get("cascade"):
                path = root / str(day) / f"selected_{spec['family']}_{int(spec['memory'])}.parquet"
                pool = pl.read_parquet(path)
            else:
                path = root / str(day) / f"pool_{spec['family']}_{int(spec['memory'])}.parquet"
                pool = pl.read_parquet(path).filter(pl.col("rank") <= spec["limit"])
            top = pl.read_parquet(directory / f"{day}_ranked.parquet").filter(pl.col("rank") <= 10)
            matched = (
                target.join(
                    base.select(KEYS).with_columns(pl.lit(1).alias("base")), on=KEYS, how="left"
                )
                .join(
                    pool.select(KEYS).with_columns(pl.lit(1).alias("candidate")),
                    on=KEYS,
                    how="left",
                )
                .join(top.select(KEYS).with_columns(pl.lit(1).alias("top10")), on=KEYS, how="left")
                .with_columns(pl.col("base", "candidate", "top10").fill_null(0))
            )
            target_rows.append(
                matched.group_by("target_type", "cohort")
                .agg(
                    pl.len().alias("pairs"),
                    pl.col("candidate", "top10").sum(),
                    ((pl.col("candidate") > 0) & (pl.col("base") == 0)).sum().alias("added"),
                    ((pl.col("candidate") == 0) & (pl.col("base") > 0)).sum().alias("lost"),
                )
                .with_columns(pl.lit(spec["name"]).alias("name"))
            )
    pl.concat(target_rows).group_by("name", "target_type", "cohort").agg(
        pl.col("pairs", "candidate", "top10", "added", "lost").sum()
    ).write_csv(root / "target_slices.csv")
    pl.concat(cohort_rows).write_csv(root / "user_slices.csv")
    winner = json.loads((root / "selection.json").read_text(encoding="utf-8"))["name"]
    pairs = [compare(root, "A_light100", winner, 42), compare(root, "C_light300", winner, 42)]
    if (root / "cascade_models.json").exists():
        pair = json.loads((root / "cascade_models.json").read_text(encoding="utf-8"))
        pairs.append(compare(root, pair[0]["name"], pair[1]["name"], 42))
    pl.DataFrame(pairs).write_csv(root / "paired_final.csv")


def run(cfg: dict) -> None:
    root = Path(cfg["output_dir"])
    diagnostics(root)
    cells = [
        nbformat.v4.new_markdown_cell(
            dedent("""
        # Широкий поиск, ALS и личная память

        **Вопрос.** Складываются ли эффекты расширения кандидатов, ALS и памяти
        в конечном NDCG и сколько стоит улучшение?

        Все конфигурации обучены по единому протоколу. Обучение: дни −21…−5.
        Валидация: −4 и −3. Контрольные дни не открываются для этого выбора.
        Некоторые прежние результаты контроля уже просматривались.

        На 300 кандидатах сравниваются четыре комбинации наличия ALS и памяти.
        Версии на 100 используют тот же базовый поиск. Это новая единая серия,
        справочные результаты прежних серий не участвуют в расчёте её приростов.
        """).strip()
        ),
        nbformat.v4.new_code_cell(
            dedent(f"""
        import json
        from pathlib import Path
        import numpy as np
        import polars as pl
        import matplotlib.pyplot as plt
        from IPython.display import display, Markdown
        ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
                    if (p / 'pyproject.toml').exists())
        ART = ROOT / {str(root).replace(chr(92), "/")!r}
        results = pl.read_csv(ART / 'comparison.csv')
        pairs = pl.read_csv(ART / 'paired_ablations.csv')
        winner = json.loads((ART / 'selection.json').read_text(encoding='utf-8'))['name']
        plt.rcParams.update({{'figure.figsize': (11, 4), 'axes.grid': True, 'grid.alpha': .2}})
        """).strip()
        ),
        nbformat.v4.new_markdown_cell(
            dedent("""
        ## 1. Итоговое качество и доступные цели

        NDCG@10 усредняется по запросам с хотя бы одной целью. Recall кандидатов
        сохраняет все цели в знаменателе, включая отсутствующие в пуле.
        Oracle — идеальный порядок доступных целей при том же знаменателе.
        Лимиты 300 и 500 означают верхнюю границу, заполнение до лимита не выполняется.

        Отбор отрицательных примеров одинаков: все найденные цели и до 20
        отрицательных на запрос по фиксированному хешу. Запросы без найденных
        целей сохраняются. Положительные группы — запросы, где цель доступна
        в соответствующем пуле. Их число показывает объём полезного сигнала.

        LightGBM LambdaRank: 150 деревьев, 31 лист, learning rate 0,08, seed 42.
        Признаки поведения и источников одинаково определены во всех версиях.
        Отсутствие кандидата в источнике обозначается отдельным флагом и рангом
        за пределами списка. Флаг memory и её вес относятся к включённому источнику.
        """).strip()
        ),
        nbformat.v4.new_code_cell(
            dedent("""
        display(results.select('name', 'limit', 'ndcg_10_positive', 'candidate_recall',
                               'oracle', 'train_positive_groups', 'fit_seconds').rename({
            'name': 'Конфигурация', 'limit': 'Лимит', 'ndcg_10_positive': 'NDCG@10',
            'candidate_recall': 'Recall кандидатов', 'oracle': 'Oracle NDCG@10',
            'train_positive_groups': 'Положительных групп', 'fit_seconds': 'Обучение, с'}))
        fig, ax = plt.subplots()
        x = np.arange(results.height)
        ax.bar(x, results['ndcg_10_positive'])
        ax.set(xticks=x, xticklabels=results['name'].to_list(), ylabel='NDCG@10')
        ax.tick_params(axis='x', labelrotation=30)
        plt.tight_layout()
        fig.savefig(ART / 'report/quality.png', dpi=140)
        plt.show()
        display(pairs.rename({'reference': 'Сравнение', 'name': 'Вариант',
            'delta_ndcg_10': 'Разница NDCG', 'ci_low': 'Нижняя 95%', 'ci_high': 'Верхняя 95%'}))
        """).strip()
        ),
        nbformat.v4.new_markdown_cell(
            dedent("""
        ## 2. Где получен прирост

        История пользователя считается до отсечки. Группы определены по числу
        уникальных объявлений со всеми видами событий. Тип целевого объявления:
        есть личная история, есть только чужая история либо нет событий до отсечки.
        Дата публикации неизвестна.

        В таблице типов целей считаются пары «запрос — объявление».
        Найденные и вытесненные пары сравниваются с A при лимите 100.
        Эти доли отличаются от среднего NDCG по запросам.
        """).strip()
        ),
        nbformat.v4.new_code_cell(
            dedent("""
        users = pl.read_csv(ART / 'user_slices.csv')
        targets = pl.read_csv(ART / 'target_slices.csv')
        names = ['A_light100', 'C_light300', winner]
        display(users.filter(pl.col('name').is_in(names)).sort('cohort', 'name'))
        grouped = targets.group_by('name', 'target_type').agg(
            pl.col('pairs', 'candidate', 'top10', 'added', 'lost').sum()).with_columns(
            (pl.col('candidate')/pl.col('pairs')).alias('candidate_rate'),
            (pl.col('top10')/pl.col('pairs')).alias('top10_rate'))
        display(grouped.filter(pl.col('name').is_in(names))
            .select('name', 'target_type', 'pairs', 'candidate_rate', 'top10_rate', 'added', 'lost')
            .sort('target_type', 'name'))
        source_paths = (ART / 'models').glob('*/source_contribution.csv')
        sources = pl.concat([pl.read_csv(p) for p in source_paths])
        source_summary = sources.group_by('name', 'source').agg(
            pl.col('native_hits', 'exclusive_native_hits').sum())
        display(source_summary.filter(pl.col('name') == winner)
            .sort('native_hits', descending=True))
        """).strip()
        ),
        nbformat.v4.new_markdown_cell(
            dedent("""
        ## 3. Цена улучшения

        Замер выполняется на 5000 настоящих requests_extra с исходными опорными
        объявлениями. Генераторы списков запускаются заново. Глобальная матрица,
        история и агрегаты доступны в сохранённых кэшах. Два повтора этапов
        после retrieval выполняются в прямом и обратном порядке конфигураций.

        Суммарное время batch составлено из отдельно измеренных этапов:
        загрузка общего контекста, генерация источников, память, объединение,
        признаки, модель и топ-10. Генерация каждого источника замеряется один
        раз и используется в суммах маршрутов, которые его требуют.
        В текущем генераторе этот этап включает построение соседей и обучение
        ALS на готовой матрице. Поэтому стоимость подготовки моделей источников
        входит в batch, а не представляет чистое применение готовых ALS-факторов.
        Это стоимость batch с подготовленными глобальными данными. Online p95
        и полный пересчёт глобальных матриц здесь не измеряются.

        Память процесса семплируется каждые 50 мс. Это наблюдаемый пик RSS,
        он включает общий контекст. NDCG / секунды приведён только как
        вспомогательное сравнение качества с затратами этого конкретного batch.
        """).strip()
        ),
        nbformat.v4.new_code_cell(
            dedent("""
        routes = pl.read_csv(ART / 'probe/routes.csv')
        cost_columns = ['source_seconds', 'memory_seconds', 'merge_seconds',
                        'selector_seconds', 'feature_seconds', 'rank_seconds',
                        'after_source_lists_seconds', 'batch_total_seconds']
        costs = routes.group_by('name').agg(pl.col(cost_columns).mean(),
            pl.col('peak_process_rss_bytes').max(), pl.col('candidate_rows').mean())
        costs = costs.join(results.select('name', 'ndcg_10_positive'), on='name').with_columns(
            (pl.col('ndcg_10_positive')/pl.col('batch_total_seconds')).alias('ndcg_per_batch_second'),
            (pl.col('peak_process_rss_bytes')/2**30).alias('peak_gib'))
        costs.write_csv(ART / 'report/cost_summary.csv')
        display(costs.sort('ndcg_10_positive', descending=True)
            .select('name', *cost_columns, 'peak_gib', 'ndcg_per_batch_second'))
        fig, ax = plt.subplots()
        for row in costs.iter_rows(named=True):
            ax.scatter(row['batch_total_seconds'], row['ndcg_10_positive'])
            point = (row['batch_total_seconds'], row['ndcg_10_positive'])
            ax.annotate(row['name'], point, fontsize=8)
        ax.set(xlabel='Секунд на batch 5000 запросов', ylabel='NDCG@10 валидации',
               title='Качество и стоимость')
        plt.tight_layout()
        fig.savefig(ART / 'report/cost_quality.png', dpi=140)
        plt.show()
        """).strip()
        ),
        nbformat.v4.new_markdown_cell(
            dedent("""
        ## 4. Следующий уровень ранжирования и решение

        Oracle после топ-30/50 первого ранкера показывает потолок NDCG@10
        для следующего этапа, которому доступна только эта часть списка.
        Расширение до 500 и каскад включаются по заранее записанным условиям.
        Для каскада оценивается оптимистичная доля batch, которую можно
        сэкономить сокращением признаков до 100. Эта оценка служит основанием
        попробовать каскад, фактическое ускорение затем измеряется отдельно.

        Если каскад запущен, selector использует только признаки источников.
        Для обучения основного ранкера используются временные OOF-результаты.
        Прямой контроль обучается на тех же 12 днях, что и каскадный ранкер.
        """).strip()
        ),
        nbformat.v4.new_code_cell(
            dedent("""
        display(results.select('name', 'ndcg_10_positive', 'oracle_after_30', 'oracle_after_50'))
        final_pairs = pl.read_csv(ART / 'paired_final.csv')
        display(final_pairs)
        cascade = json.loads((ART / 'cascade_decision.json').read_text(encoding='utf-8'))
        display(Markdown(f"Лучшая конфигурация по валидации: **{winner}**. "
            f"Каскад проверялся: **{cascade['try_cascade']}**. "
            f"Оценка возможной экономии полного batch перед проверкой каскада: "
            f"**{cascade['optimistic_full_batch_fraction_saved']:.1%}**."))
        best = results.filter(pl.col('name') == winner).row(0, named=True)
        reference = results.filter(pl.col('name') == 'C_light300').row(0, named=True)
        delta = best['ndcg_10_positive']-reference['ndcg_10_positive']
        display(Markdown(f"NDCG лучшей версии **{best['ndcg_10_positive']:.4f}**, "
            f"разница с широким baseline **{delta:+.4f}**. "
            'Состав оставшихся потерь приведён в срезах целей выше. '
            'Выбор сделан по валидации. Пользовательский bootstrap оценивает '
            'разброс на этих запросах. Архитектура выбрана среди нескольких вариантов.'))
        """).strip()
        ),
        nbformat.v4.new_markdown_cell(
            dedent("""
        ## Воспроизведение

        Конфигурация: `configs/experiments/integration.toml`.
        Запуск: `uv run --locked --group training python -m recsys.integration.run`.
        Отчёт отдельно: тот же запуск с `--action report` в окружении с группой `eda`.
        Кэши, модели, подписи исходников, сравнения и профили сохранены в
        `artifacts/integration-v1`, модели зарегистрированы в локальном MLflow.
        В этом ноутбуке выполняется только чтение результатов и построение графиков.
        """).strip()
        ),
    ]
    report = root / "report"
    report.mkdir(exist_ok=True)
    path = Path("notebooks/experiments/05_integrated_retrieval.ipynb")
    nb = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}
        },
    )
    nbformat.write(nb, path)
    NotebookClient(nb, timeout=300, resources={"metadata": {"path": str(Path.cwd())}}).execute()
    nbformat.write(nb, path)
    html, _ = HTMLExporter().from_notebook_node(nb)
    (report / "integrated_retrieval.html").write_text(html, encoding="utf-8")
    shutil_path = report / path.name
    nbformat.write(nb, shutil_path)
    map_path = Path("notebooks/00_research_map.ipynb")
    research_map = nbformat.read(map_path, as_version=4)
    link = "experiments/05_integrated_retrieval.ipynb"
    if not any(link in cell.source for cell in research_map.cells):
        research_map.cells.append(
            nbformat.v4.new_markdown_cell(
                "### Совместная абляция retrieval\n\n"
                f"[Широкий поиск, ALS и личная память]({link}): "
                "единый протокол, NDCG, источники целей, стоимость batch и решение по каскаду."
            )
        )
        nbformat.write(research_map, map_path)
