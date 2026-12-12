"""Independent eligibility audit and a short artifact-only GPU pilot notebook."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import numpy as np
import polars as pl
from nbclient import NotebookClient

from recsys.baseline_data import DAY_US
from recsys.expanded.config import write_json

ROOT = Path("artifacts/gpu-complementary-v1")
KEYS = ["request_id", "item_id"]


def audit() -> None:
    contract = json.loads((ROOT / "contract.json").read_text())
    cfg, market = contract["config"], contract["market"]
    vocab = np.load(ROOT / "training_arrays.npz")
    items, users = vocab["item_ids"], vocab["user_ids"]
    catalog = (
        pl.scan_parquet("dataset/public_dataset/catalog.parquet")
        .filter(
            (pl.col("microcat_id") == market["microcat_id"])
            & (pl.col("region_id") == market["region_id"])
        )
        .select("item_id", "microcat_id", "region_id")
        .collect()
    )
    checks = []
    all_targets = 0
    offset = 0
    for day in cfg["train_days"] + cfg["validation_days"]:
        q = pl.read_parquet(f"artifacts/research-v1/{day}/scored_queries.parquet").filter(
            (pl.col("microcat_id") == market["microcat_id"])
            & (pl.col("region_id") == market["region_id"])
        )
        t = pl.read_parquet(f"artifacts/research-v1/{day}/targets.parquet").join(
            q.select("request_id"), on="request_id", how="semi"
        )
        contacts = (
            pl.scan_parquet("artifacts/temporal-full-v2/first_contacts.parquet")
            .filter(pl.col("first_contact_us") <= day * DAY_US)
            .select("user_id", "item_id")
            .collect()
        )
        if day in cfg["train_days"]:
            count = t.height
            x = vocab["x"][offset : offset + count]
            if (x[:, 0] == 0).any():
                raise ValueError("Training-user identity cannot be independently recovered")
            pairs = pl.DataFrame(
                {
                    "row": np.arange(count),
                    "user_id": users[x[:, 0] - 1],
                    "anchor_item_id": np.where(x[:, 1] > 0, items[np.maximum(x[:, 1] - 1, 0)], 0),
                    "positive": items[vocab["positive"][offset : offset + count] - 1],
                }
            ).join(
                q.select("request_id", "user_id", "anchor_item_id"),
                on=["user_id", "anchor_item_id"],
                validate="m:1",
            )
            if pairs.height != count:
                raise ValueError("Training sample lost query identities")
            n = vocab["negatives"][offset : offset + count]
            negatives = pl.DataFrame(
                {"row": np.repeat(np.arange(count), n.shape[1]), "item_id": items[n.flatten() - 1]}
            ).join(pairs.select("row", "user_id", "anchor_item_id", "request_id"), on="row")
            assert not negatives.filter(pl.col("item_id") == pl.col("anchor_item_id")).height
            assert not negatives.join(contacts, on=["user_id", "item_id"], how="semi").height
            assert not negatives.join(t, on=KEYS, how="semi").height
            assert pairs.join(t, left_on=["request_id", "positive"], right_on=KEYS).height == count
            offset += count
            continue
        all_targets += t.height
        for variant in ["initial", "ordinary_bpr", "weighted_bpr"]:
            p = pl.read_parquet(ROOT / f"{variant}_{day}_top100.parquet")
            assert not p.select(KEYS).is_duplicated().any()
            assert p.group_by("request_id").len()["len"].max() <= 100
            joined = p.join(catalog, on="item_id", how="left", validate="m:1")
            assert joined["microcat_id"].null_count() == 0
            assert (
                joined.filter(
                    (pl.col("microcat_id") != market["microcat_id"])
                    | (pl.col("region_id") != market["region_id"])
                ).height
                == 0
            )
            joined = p.join(q.select("request_id", "user_id", "anchor_item_id"), on="request_id")
            assert not joined.filter(pl.col("item_id") == pl.col("anchor_item_id")).height
            assert not joined.join(contacts, on=["user_id", "item_id"], how="semi").height
            hits = t.join(p.select(KEYS), on=KEYS, how="semi").group_by("request_id").len()
            denominator = t.group_by("request_id").len(name="goals")
            recalculated = (
                denominator.join(hits, on="request_id", how="left")
                .with_columns((pl.col("len").fill_null(0) / pl.col("goals")).alias("recall"))[
                    "recall"
                ]
                .mean()
            )
            saved = pl.read_parquet(ROOT / "query_metrics.parquet").filter(
                (pl.col("day") == day) & (pl.col("variant") == variant)
            )
            assert np.isclose(recalculated, saved["source_recall100"].mean())
            checks.append(
                {
                    "day": day,
                    "variant": variant,
                    "predictions": p.height,
                    "targets": t.height,
                    "source_recall_recomputed": recalculated,
                }
            )
    write_json(
        ROOT / "audit.json",
        {
            "passed": True,
            "checks": checks,
            "training_pairs_checked": offset,
            "validation_targets": all_targets,
            "eligibility": ["active catalog", "same market", "no anchor", "no prior contacts"],
            "training_negatives": "no anchor, prior contacts or sibling target",
            "controls_read": False,
        },
    )


def notebook() -> None:
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [
        md("""# Может ли небольшой нейронный retriever дополнить ALS?

ALS пропускает часть объявлений, по которым пользователь позднее пишет продавцу.
Проверяем, помогает ли повысить вес таких примеров при обучении эмбеддингов.

Рынок выбран по числу целевых пар в обучении среди рынков с 1–100 тысячами объявлений.
Обучение использует срезы −16…−9, проверка использует −8 и −7. Цель каждого запроса
содержит первые сообщения за следующие 24 часа. Контрольные дни −2 и −1 закрыты."""),
        code("""from pathlib import Path
import json
import polars as pl
import matplotlib.pyplot as plt
from IPython.display import display

repo = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'pyproject.toml').exists())
root = repo / 'artifacts/gpu-complementary-v1'
comparison = pl.read_csv(root / 'comparison.csv')
curves = pl.read_csv(root / 'training_curve.csv')
coverage = pl.DataFrame(json.loads((root / 'validation_coverage.json').read_text()))
display(coverage)
display(json.loads((root / 'training.json').read_text()))"""),
        md("""## Как устроено сравнение

Эмбеддинг объявления задаёт его положение в пространстве из 32 координат.
Представление запроса объединяет эмбеддинг пользователя, опорного объявления и последние
20 объявлений из его истории в этом рынке за 7 дней. Более свежие взаимодействия имеют больший вес.
Из агрегированной истории используются просмотры, избранное и сообщения.

Начальные векторы получены CPU ALS на данных до среза −9. Это обучение представлений на
обучающем периоде. История каждого запроса ограничена его собственным моментом отсечения.
Во время проверки ALS заново не обучается. Пользователи, отсутствующие в начальной матрице,
получают нулевой пользовательский вектор. Объявления без начального вектора начинают с нуля.
Цели без вектора остаются в знаменателе метрики.

BPR учит ставить целевое объявление выше случайного отрицательного примера из того же рынка.
Для каждой цели зафиксированы 16 отрицательных примеров. Исключены опорное объявление,
предыдущие контакты и все цели этого запроса. В обоих запусках совпадают начальные веса,
выборка, порядок батчей и 20 эпох обучения.

`ordinary_bpr` присваивает целям одинаковый вес. `weighted_bpr` утраивает вес целей,
которые отсутствуют в исходном ALS Top100 на соответствующем обучающем срезе.
Средний вес нормирован к единице. `initial` использует начальную смесь векторов без BPR."""),
        code("""fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for name in ['ordinary_bpr', 'weighted_bpr']:
    part = curves.filter(pl.col('variant') == name)
    axes[0].plot(part['epoch'], part['loss'], label=name)
axes[0].set(yscale='log', xlabel='Эпоха', ylabel='Средняя BPR loss')
axes[0].legend()
axes[1].bar(comparison['variant'].to_list(), comparison['source_recall100'].to_list())
axes[1].set(ylabel='Recall@100 источника', ylim=(0, 0.22))
axes[1].tick_params(axis='x', rotation=15)
plt.tight_layout()
plt.show()"""),
        md("""## Что измеряем

Recall@100 источника показывает долю целевых объявлений, найденных нейронной моделью.
Recall@300 системы показывает ту же долю после объединения источников и ограничения выдачи
до 300 кандидатов. Исходная система уже включает семидневную co-visitation.
Нейронный Top100 добавляется с тем же RRF-весом, что остальные источники.

Сначала считаем долю найденных целей каждого запроса, затем среднее по 243 запросам с целями.
Всего в проверке 540 целевых пар. `added` и `lost` показывают число целей, которые появились
или пропали из Top300 после добавления источника.
Запросы с разным числом целей имеют одинаковый вес.
95% интервалы разницы получены бутстрэпом по пользователям."""),
        code("""display(comparison.select(
                          'variant', 'source_recall100', 'base_recall300', 'recall300',
                          'query_mean', 'ci_low', 'ci_high', 'added', 'lost'))
display(json.loads((root / 'weighted_vs_ordinary.json').read_text()))
display(json.loads((root / 'complete.json').read_text()))
display(curves.select(pl.col('rss_bytes').max().alias('process_rss_bytes'),
                      pl.col('free_ram_bytes').min().alias('minimum_observed_free_ram_bytes')))
display(json.loads((root / 'audit.json').read_text()))"""),
        md("""## Результат и следующий вопрос

Исходный Recall@300 равен 0,4614. Обычный BPR даёт 0,4602, взвешенный BPR даёт 0,4637.
Разница взвешенного варианта с обычным составляет +0,00345, её 95% интервал от −0,00254 до +0,01446.
На этой выборке прирост не подтверждён.

Recall@100 обоих обученных источников ниже начального представления. При этом обучающая loss
за несколько эпох становится почти нулевой. Модель быстро решает задачу отделения известных
целей от случайных объявлений. Для следующей проверки нужны более трудные отрицательные
примеры из существующего retrieval и больше обучающих взаимодействий.

Первый технический вопрос закрыт: этот пилот помещается примерно в 210 МБ зарезервированной
PyTorch видеопамяти. Во время обучения процесс занимал около 1,4 ГБ оперативной памяти,
минимум свободной оперативной памяти в замерах составил 6,7 ГиБ.
Полное время подготовки, обучения и оценки составило 63 секунды.
Основной CPU-процесс продолжал работать.
Точного замедления основного расчёта этот пилот не измеряет.

Прежде чем расширять эксперимент, стоит проверить трудные отрицательные примеры на этом же
временном разбиении, затем повторить сравнение на нескольких рынках, выбранных по обучению.
Общий NDCG ранкера в этом эксперименте не измеряется."""),
    ]
    nb = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}
        },
    )
    path = Path("notebooks/representations/04_gpu_complementary_pilot.ipynb")
    NotebookClient(nb, timeout=120, resources={"metadata": {"path": str(Path.cwd())}}).execute()
    nbformat.write(nb, path)
    print(f"Audited and executed {path}", flush=True)


def hard_notebook(include_frozen: bool = False) -> None:
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [
        md("""# Помогают ли отрицательные примеры из текущего retrieval?

В первом GPU-пилоте модель быстро отделяла цели от случайных объявлений.
Проверяем, улучшится ли поиск целей, если добавить более похожие на них отрицательные примеры.

Используется тот же рынок, 1 842 обучающие пары и 243 проверочных запроса с 540 целями.
Период обучения −16…−9, проверка −8 и −7. Это исследовательская выборка, её результаты
уже рассматривались в предыдущем пилоте. Контрольные дни −2 и −1 остаются закрыты."""),
        code("""from pathlib import Path
import json
import polars as pl
import matplotlib.pyplot as plt
from IPython.display import display

repo = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'pyproject.toml').exists())
root = repo / 'artifacts/gpu-hard-negatives-v1'
comparison = pl.read_csv(root / 'comparison.csv')
curves = pl.read_csv(root / 'training_curve.csv')
display(pl.DataFrame(json.loads((root / 'sampling.json').read_text())))"""),
        md("""## Устройство сравнения

В варианте `random` для каждой цели используются прежние 16 случайных объявлений из рынка.
В `mixed` сохраняются первые 8 случайных объявлений, ещё 8 выбираются из исходного Top300
текущей системы на соответствующий обучающий день. Эти объявления уже прошли отбор
retrieval, поэтому могут оказаться более трудными примерами для модели.

Из отрицательных примеров исключены опорное объявление, предыдущие контакты и все цели
данного запроса за следующие 24 часа. Отрицательная метка означает отсутствие среди этих целей.
`median_eligible_hard` показывает, из скольких допустимых кандидатов обычно выбирались примеры.

Каждый способ выбора примеров проверен с двумя вариантами весов.
`ordinary` даёт целям одинаковый вес. `weighted` утраивает вес целей, пропущенных ALS Top100.
Архитектура, начальные веса, положительные примеры, порядок батчей
и параметры оптимизации совпадают.
Основное сравнение заранее зафиксировано на 20 эпохах.
Срез на 5 эпохах нужен для диагностики обучения.
Начальные ALS-векторы взяты из прошлого пилота, повторный ALS не обучался."""),
        code("""fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
for name in curves['variant'].unique().sort():
    part = curves.filter(pl.col('variant') == name)
    axes[0].plot(part['epoch'], part['loss'], label=name)
axes[0].set(yscale='log', xlabel='Эпоха', ylabel='Средняя BPR loss')
axes[0].legend(fontsize=8)
for weight in ['ordinary', 'weighted']:
    for sampling in ['random', 'mixed']:
        part = comparison.filter(pl.col('variant').str.starts_with(f'{sampling}_{weight}_'))
        axes[1].plot(part['epoch'], part['source_recall100'], marker='o',
                     label=f'{sampling}_{weight}')
axes[1].set(xlabel='Эпоха', ylabel='Recall@100 источника', xticks=[5, 20])
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()"""),
        md("""## Результаты

Recall@100 измеряет долю целей, найденных нейронным источником.
Recall@300 измеряет долю целей после добавления его Top100 в текущую систему через RRF
и ограничения объединения до 300 кандидатов. Исходная система включает семидневную co-visitation.
В обоих случаях сначала считается доля целей каждого запроса, затем среднее по запросам с целями.

Парные интервалы показывают разницу `mixed − random` при одинаковых весах целей.
Бутстрэп группирует запросы одного пользователя. Отдельно измерены интервалы для источника
и для объединённой системы."""),
        code("""display(comparison.filter(pl.col('epoch') == 20).select(
    'variant', 'source_recall100', 'base_recall300', 'recall300', 'added', 'lost'))
display([r for r in json.loads((root / 'paired_sampling.json').read_text())
         if r['epoch'] == 20])
display(json.loads((root / 'complete.json').read_text()))
display(json.loads((root / 'audit.json').read_text()))"""),
        md("""## Интерпретация

При обычных весах трудные примеры снижают Recall@100 с 0,1725 до 0,1022.
При повышенном весе пропусков ALS он снижается с 0,1684 до 0,1071.
Оба 95% интервала парной разницы для источника находятся ниже нуля.
Обучение до 20 эпох ухудшает его качество относительно диагностического среза на 5 эпохах.

Recall@300 объединённой системы меняется слабее: до 0,4570 в обоих смешанных вариантах
при исходных 0,4614. Интервалы разницы с соответствующими случайными вариантами включают ноль.
На этом рынке текущая схема дообучения с трудными примерами не дала улучшения.

Для следующего опыта стоит заморозить таблицы эмбеддингов и обучать только преобразование,
которое объединяет пользователя, опорное объявление и историю. Сейчас обновляются обе таблицы
и преобразование запроса. Сравнение поможет выяснить, связано ли падение качества с изменением
самих начальных векторов. Если это даст устойчивый результат, проверку следует расширить
на несколько рынков, выбранных по обучающей части.

Случайные варианты точно воспроизвели рекомендации прошлого пилота.
Вся серия заняла 42 секунды. Основной CPU-прогон продолжал работать."""),
    ]
    if include_frozen:
        cells.extend(
            [
                md("""## Следующая гипотеза: сохранить начальные эмбеддинги

Проверяем, поможет ли оставить векторы пользователей и объявлений неизменными.
Обучается только линейное преобразование запроса, которое объединяет три представления.
В нём 3 072 параметра. Все четыре варианта используют прежние положительные
и отрицательные примеры, начальные веса, порядок батчей и параметры оптимизации.

На каждом контрольном срезе обучения проверено точное совпадение обеих таблиц
с начальными векторами. Они также исключены из оптимизатора.
Разница в таблице ниже означает `замороженные − обучаемые` при одинаковых условиях.
Основное сравнение остаётся на 20 эпохах."""),
                code("""frozen_root = repo / 'artifacts/gpu-frozen-query-v1'
frozen = pl.read_csv(frozen_root / 'comparison.csv')
joined = comparison.filter(pl.col('epoch') == 20).select(
    'variant', pl.col('source_recall100').alias('source_trainable'),
    pl.col('recall300').alias('system_trainable')
).join(frozen.filter(pl.col('epoch') == 20).select(
    'variant', pl.col('source_recall100').alias('source_frozen'),
    pl.col('recall300').alias('system_frozen')
), on='variant', validate='1:1')
display(joined)
display([r for r in json.loads((frozen_root / 'paired_freezing.json').read_text())
         if r['variant'].endswith('_e20')])
fig, ax = plt.subplots(figsize=(8, 3.5))
for frame, label, style in [(comparison, 'Обучаемые векторы', '--'),
                             (frozen, 'Замороженные векторы', '-')]:
    for arm in ['random_ordinary', 'mixed_ordinary']:
        part = frame.filter(pl.col('variant').str.starts_with(arm + '_'))
        ax.plot(part['epoch'], part['source_recall100'], marker='o', linestyle=style,
                label=f'{label}, {arm}')
ax.set(xlabel='Эпоха', ylabel='Recall@100 источника', xticks=[5, 20])
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
display(json.loads((frozen_root / 'complete.json').read_text()))
display(json.loads((frozen_root / 'audit.json').read_text()))"""),
                md("""## Что дала заморозка

На 20 эпохах Recall@100 со случайными примерами и обычными весами вырос с 0,1725 до 0,1829.
Со смешанными примерами и обычными весами он вырос с 0,1022 до 0,1371.
Точечные оценки Recall@300 объединённой системы выросли во всех четырёх вариантах.
При этом все интервалы эффекта заморозки на основном срезе 20 эпох включают ноль.
Это полезное направление для следующей проверки на более широкой выборке.

Заморозка смягчила падение качества при обучении с трудными примерами.
Они всё ещё уступают случайным. Изменение начальных таблиц объясняет лишь часть
наблюдаемой картины. Диагностический срез на 5 эпохах снова лучше 20 эпох.
Для продолжения стоит проверить короткое обучение преобразования запроса на нескольких
рынках, выбранных по обучению, с заранее зафиксированным числом эпох.

При замороженных таблицах объявления без начального вектора сохраняют нулевое
представление. Их цели остаются в знаменателе метрики. Работа с такими объявлениями
потребует отдельного способа построения представлений.

Серия заняла 33 секунды и зарезервировала 148 МиБ видеопамяти для PyTorch.
Обучение GPU завершено. Основной CPU-прогон продолжает работу."""),
            ]
        )
    nb = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}
        },
    )
    path = Path("notebooks/representations/05_retrieval_negatives.ipynb")
    NotebookClient(nb, timeout=120, resources={"metadata": {"path": str(Path.cwd())}}).execute()
    nbformat.write(nb, path)
    print(f"Executed {path}", flush=True)


if __name__ == "__main__":
    audit()
    notebook()
