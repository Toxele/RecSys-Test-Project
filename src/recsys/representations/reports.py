from __future__ import annotations

import textwrap
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path("artifacts/representation-eda-v1")


def md(text: str) -> nbformat.NotebookNode:
    return nbformat.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text: str) -> nbformat.NotebookNode:
    return nbformat.v4.new_code_cell(textwrap.dedent(text).strip())


def setup() -> nbformat.NotebookNode:
    return code("""
    import json
    from pathlib import Path
    import numpy as np
    import polars as pl
    import matplotlib.pyplot as plt
    from IPython.display import display, Markdown
    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'pyproject.toml').exists())
    ART = ROOT / 'artifacts/representation-eda-v1'
    plt.rcParams.update({'figure.figsize': (11,4), 'axes.grid': True, 'grid.alpha': .2})
    """)


def inputs(files: str) -> nbformat.NotebookNode:
    return md(f"""
    ### Данные и воспроизведение

    Используются дни −4 и −3. Контрольные дни −2 и −1 остаются закрытыми.
    Входы этого отчёта в `artifacts/representation-eda-v1`: {files}.

    Подготовка таблиц из корня проекта:
    `uv run --locked --group training python -m recsys.representations.run`.
    Нужны сохранённые пары и факторы `artifacts/full-als-v1`, история и источники
    `artifacts/research-v1`, завершённые источники `artifacts/expanded-v1`,
    Top-300 `artifacts/integration-v1`, цели `artifacts/error-analysis-v1`,
    датированные матрицы `artifacts/classic-cache` и исходный каталог.

    Выполнение обоих отчётов:
    `uv run --locked --group training --group eda python -m recsys.representations.reports`.
    Для повторного просмотра по готовым таблицам нужны только перечисленные входы
    и окружение `uv sync --locked --group eda`.
    Переносимый архив с ноутбуками и таблицами:
    `artifacts/representation-eda-v1/review-inputs.zip`.
    Восстановление после переноса архива в корень проекта:
    `uv run --locked python -m recsys.review_bundle unpack --file review-inputs.zip`.
    """)


def user_anchor() -> list[nbformat.NotebookNode]:
    return [
        md("""
    # Общий интерес пользователя и опорное объявление

    **Вопрос.** В каких запросах пользовательский ALS-вектор лучше выделяет цель,
    а в каких полезнее сходство с опорным объявлением?

    Пользовательское сходство является скалярным произведением user- и item-векторов.
    Сходство с опорным объявлением является косинусом двух item-векторов.
    Сравниваем их на одних и тех же парах объявлений.
    """),
        inputs("`user_anchor_comparison.csv`, `user_anchor_agreement.csv`"),
        setup(),
        md("""
    ### Какие пары сравниваются

    Цель является объявлением, по которому пользователь впервые написал в следующие
    сутки. У сравниваемого объявления такого контакта нет и отсутствует личная история.
    Пары принадлежат одному запросу, одному диапазону retrieval-рангов и отличаются
    не больше чем на 10 позиций. В обоих объявлениях доступны оба ALS-сигнала.

    Подмножество с сопоставимой популярностью оставляет пары одной группы просмотров
    за неделю: 0, 1–9, 10–99, 100–999 или 1000+. Дополнительно отношение
    `(просмотры + 1)` не превышает двух. Покрытие этого отбора показано в таблице.

    Сначала усредняем сравнения внутри запроса, затем по запросам.
    Равные сходства дают половину балла. Для интервалов повторно выбираются
    пользователи с сохранением всех их запросов, 1000 повторений.
    """),
        code("""
    comparison = pl.read_csv(ART / 'user_anchor_comparison.csv')
    agreement = pl.read_csv(ART / 'user_anchor_agreement.csv')
    summary = comparison.filter(pl.col('dimension') == 'all')
    display(summary.select('scope','feature','pairs','queries','query_mean','ci_low','ci_high'))
    labels = {'all':'Все пары', 'popularity_controlled':'Близкая популярность',
              'both_outside':'Оба вне Top-100 ALS'}
    categories = [('both','Оба сигнала'), ('user_only','Только пользователь'),
                  ('anchor_only','Только опорное'), ('neither','Ни один'),
                  ('ties','Равные значения')]
    table = agreement.filter(pl.col('dimension') == 'all').sort('scope')
    fig, ax = plt.subplots(figsize=(11,4))
    left = np.zeros(table.height)
    for column, label in categories:
        value = table[column].to_numpy() * 100
        ax.barh([labels[v] for v in table['scope']],value,left=left,label=label)
        left += value
    ax.set_xlabel('Доля пар после усреднения по запросам, %')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncol=3,fontsize=9)
    plt.tight_layout()
    fig.savefig(ART/'user_anchor_agreement.png',dpi=140,bbox_inches='tight')
    plt.show()
    """),
        md("""
    ### Что в запросе связано с различием сигналов

    Давность измеряет часы от последнего просмотра в микрокатегории и регионе
    запроса до отсечки. Концентрация является долей просмотров этого рынка
    среди всех просмотров пользователя за последние сутки. Глубина истории
    считает уникальные объявления рынка, просмотренные за предшествующие 14 дней.
    Принадлежность исторических событий рынку берётся из метаданных событий.

    На графиках показана разница долей успешных сравнений:
    пользовательское сходство минус сходство с опорным объявлением.
    Положительное значение соответствует преимуществу пользовательского сигнала.
    Здесь используются пары с сопоставимой популярностью.
    """),
        code("""
    names = {
        '1_under_15min':'До 15 минут','2_15min_1h':'15 минут – 1 час',
        '3_over_1h':'Больше часа','4_no_view_14d':'Нет просмотра за 14 дней',
        '1_under_25pct':'До 25%','2_25_75pct':'25–75%','3_over_75pct':'Больше 75%',
        '1_up_to_3':'До 3','2_4_10':'4–10','3_11_50':'11–50','4_over_50':'Больше 50',
    }
    fig, axes = plt.subplots(1,3,figsize=(14,4))
    for ax, dimension, title in zip(axes,
        ['recency_bin','concentration_bin','depth_bin'],
        ['Давность просмотра рынка','Доля просмотров рынка за сутки','Объявлений в истории рынка']):
        part = comparison.filter((pl.col('scope') == 'popularity_controlled') &
             (pl.col('feature') == 'user_minus_anchor') &
             (pl.col('dimension') == dimension)).sort('bin')
        value = part['query_mean'].to_numpy() * 100
        error = np.vstack([value - part['ci_low'].to_numpy()*100,
                           part['ci_high'].to_numpy()*100 - value])
        y = np.arange(part.height)
        ax.errorbar(value,y,xerr=error,fmt='o',capsize=4)
        ax.set_yticks(y,[f"{names[b]} (n={n})" for b,n in zip(part['bin'],part['queries'])])
        ax.axvline(0,color='gray',linestyle=':')
        ax.set_title(title,fontsize=10)
        ax.set_xlabel('Преимущество user-сигнала, п.п.')
        ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(ART/'user_anchor_context.png',dpi=140,bbox_inches='tight')
    plt.show()
    """),
        md("""
    ### Дополнительные разрезы

    Размер рынка считается по каталогу на момент сбора данных.
    Таблица проверяет, сохраняется ли направление разницы в разных размерах
    рынка и диапазонах исходных рангов. Это описательные разрезы той же валидации.
    Код 101 в прежнем ALS-ранге означает отсутствие в Top-100.
    """),
        code("""
    controls = comparison.filter((pl.col('scope') == 'popularity_controlled') &
        (pl.col('feature') == 'user_minus_anchor') &
        pl.col('dimension').is_in(['market_size_bin','rank_bin']))
    display(controls.select('dimension','bin','pairs','queries','query_mean','ci_low','ci_high')
            .sort('dimension','bin'))
    for scope in ['all','popularity_controlled','both_outside']:
        row = summary.filter((pl.col('scope') == scope) &
                             (pl.col('feature') == 'user_minus_anchor')).row(0,named=True)
        display(Markdown(f"**{labels[scope]}:** разница {row['query_mean']*100:+.2f} п.п., "
            f"95% интервал [{row['ci_low']*100:+.2f}, {row['ci_high']*100:+.2f}]. "
            f"Сравниваются {row['pairs']:,} пар из {row['queries']:,} запросов."))
    """),
        md("""
    ### Интерпретация

    Пользовательский сигнал в среднем сильнее. При сопоставимой популярности
    преимущество сохраняется. Вне Top-100 ALS разница между двумя сигналами мала,
    и её интервал включает ноль. Anchor остаётся полезным дополнительным сигналом.

    Во всех показанных группах давности, концентрации и глубины средняя разница
    направлена в пользу пользовательского сигнала. При истории больше 10 объявлений
    преимущество выражено сильнее, чем в группе 4–10. Простого порога для выбора
    anchor вместо user в этих разрезах не выделяется.

    Разрезы по контексту нужны, чтобы выбрать признаки для следующей проверяемой
    гипотезы. Вклад сходств в итоговый Top-10 проверяется отдельным экспериментом
    `07_full_als_and_matched_ranks.ipynb` на неизменных кандидатах.
    Этот эксперимент уже завершён: совместный блок даёт NDCG@10 0,17488
    и превосходит оба одиночных блока. Попарное преимущество user-сигнала
    сочетается с дополнительной полезностью anchor в составе ранкера.
    """),
    ]


def missed() -> list[nbformat.NotebookNode]:
    return [
        md("""
    # Какие цели пропускает ALS

    **Вопрос.** Какие промахи ALS исправляют другие источники и где остаются
    доступные поведенческие сигналы для нового retriever?

    Единицей учёта является пара «запрос, целевое объявление».
    Одна цель может встречаться в нескольких запросах.
    """),
        inputs("`als_target_sources.parquet`, `als_extra_sources.csv`, `coverage_intervals.json`"),
        setup(),
        md("""
    ### Откуда появляются потери

    ALS считается нашедшим цель, если она попала в его собственный Top-100.
    Заполнение выдачи fallback-объявлениями здесь не учитывается как находка ALS.
    Остальные источники проверяются по сохранённым спискам. Для co-visitation
    и персонализированного источника также исключён fallback. Память содержит до 50 объявлений.

    Затем проверяется, осталась ли цель в итоговом Top-300. Отдельно выделены
    цели без событий до отсечки. Первое появление события после отсечки
    описывает доступность поведенческого сигнала. Дата публикации неизвестна.
    """),
        code("""
    targets = pl.read_parquet(ART/'als_target_sources.parquet')
    names = {'als_kept':'Найдены ALS и сохранены', 'als_displaced':'Найдены ALS и вытеснены',
             'other_kept':'Найдены другими и сохранены',
             'other_displaced':'Найдены другими и вытеснены',
             'not_found_known':'Не найдены, история есть', 'no_events':'Нет событий до отсечки'}
    counts = targets.group_by('reason').len(name='pairs').sort('pairs',descending=True)
    counts = counts.with_columns((pl.col('pairs')/targets.height).alias('share'))
    display(counts)
    fig, ax = plt.subplots(figsize=(11,4))
    ax.barh([names[x] for x in counts['reason']],counts['pairs'])
    ax.invert_yaxis()
    ax.set_xlabel('Целевых пар')
    for i, value in enumerate(counts['pairs']):
        ax.text(value,i,f' {value:,}',va='center')
    ax.set_xlim(0,counts['pairs'].max()*1.14)
    plt.tight_layout()
    fig.savefig(ART/'als_miss_reasons.png',dpi=140,bbox_inches='tight')
    plt.show()
    """),
        md("""
    ### Аудитория и популярность

    Аудитория считает уникальных пользователей с любым взаимодействием с объявлением
    в датированной 14-дневной матрице ALS. Матрица содержит рынки исследуемых запросов.
    Просмотры за неделю считаются по всем пользователям в исходном логе до отсечки.
    На графике используется логарифм `1 + аудитория`, чтобы были видны небольшие значения.
    Дополнительный график сравнивает покрытие ALS по уровням просмотров
    внутри трёх диапазонов размера рынка. В нём используются цели с историей до отсечки.

    Пары без событий до отсечки рассматриваются отдельно. Среди объявлений с более
    ранней историей также могут встречаться объявления без событий в окне ALS.
    """),
        code("""
    groups = ['als_kept','other_kept','not_found_known']
    fig, axes = plt.subplots(1,2,figsize=(14,4))
    ax = axes[0]
    values = [np.log1p(targets.filter(pl.col('reason') == key)['audience_14d'].to_numpy())
              for key in groups]
    ax.boxplot(values,tick_labels=[names[key] for key in groups],showfliers=False)
    ax.set_ylabel('log(1 + аудитория за 14 дней)')
    ax.set_xticks([1,2,3],['Найдены ALS','Найдены другими','Не найдены'])
    known = targets.filter(pl.col('target_type') != 'no_events').with_columns(
        pl.when(pl.col('views_7d') == 0).then(pl.lit('0_zero'))
        .when(pl.col('views_7d') < 10).then(pl.lit('1_1_9'))
        .when(pl.col('views_7d') < 100).then(pl.lit('2_10_99'))
        .when(pl.col('views_7d') < 1000).then(pl.lit('3_100_999'))
        .otherwise(pl.lit('4_1000plus')).alias('view_bin'))
    control = known.group_by('market_size_bin','view_bin').agg(
        pl.len().alias('pairs'),pl.col('found_als').mean().alias('als_recall'))
    size_names = {'1_under_5000':'Рынок < 5 тыс.', '2_5000_50000':'Рынок 5–50 тыс.',
                  '3_over_50000':'Рынок > 50 тыс.'}
    for group in control.partition_by('market_size_bin'):
        group = group.sort('view_bin')
        axes[1].plot([int(x[0]) for x in group['view_bin']],
                     group['als_recall']*100,marker='o',
                     label=size_names[group['market_size_bin'][0]])
    axes[1].set_xticks(range(5),['0','1–9','10–99','100–999','1000+'])
    axes[1].set_xlabel('Просмотры объявления за неделю')
    axes[1].set_ylabel('Целевые пары, найденные ALS, %')
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(ART/'als_miss_audience.png',dpi=140,bbox_inches='tight')
    plt.show()
    display(targets.group_by('reason').agg(pl.len().alias('pairs'),
        pl.col('audience_14d','views_7d','market_catalog_items').median()).sort('pairs',descending=True))
    old_only = targets.filter((pl.col('target_type') != 'no_events') &
                              (pl.col('audience_14d') == 0)).height
    display(Markdown(f'История до отсечки есть, но аудитория в матрице ALS нулевая: '
                     f'**{old_only:,} целевых пар**.'))
    """),
        md("""
    ### Вклад других источников

    `extra_over_native_als` считает цели, найденные источником и отсутствующие в
    собственном Top-100 ALS. `extra_kept_final300` оставляет из них цели итогового
    пула. `exclusive_extra` считает цели, которые среди всех источников нашёл только этот.
    Находки разных источников пересекаются, поэтому первые два столбца нельзя суммировать.

    Отдельно приводится Recall по запросам с целями. Все их цели входят в знаменатель.
    Native ALS использует бюджет 100, итоговая система использует бюджет 300.
    Этот разбор показывает происхождение покрытия существующей системы.
    """),
        code("""
    sources = pl.read_csv(ART/'als_extra_sources.csv').group_by('source').agg(
        pl.col('targets_found','extra_over_native_als','extra_kept_final300','exclusive_extra').sum()
    ).sort('extra_kept_final300',descending=True)
    display(sources)
    coverage = json.loads((ART/'coverage_intervals.json').read_text(encoding='utf-8'))
    display(pl.DataFrame([{'metric':key,**value} for key,value in coverage.items()]))
    displaced = targets.filter(pl.col('reason').is_in(['als_displaced','other_displaced'])).height
    unfound = targets.filter(pl.col('reason') == 'not_found_known').height
    extra = targets.filter(pl.col('reason') == 'other_kept').height
    display(Markdown(f'Другие источники сохранили **{extra:,} целей**, пропущенных ALS. '
        f'При объединении вытеснены **{displaced:,} уже найденных целей**. '
        f'Не найдены при наличии истории до отсечки **{unfound:,} целей**.'))
    """),
        md("""
    ### Следующая гипотеза

    Потери найденных целей при объединении невелики. Основное направление для
    дополнительного retrieval связано с объявлениями, у которых есть история,
    но малая аудитория. Другие источники уже находят часть таких целей.

    Для нового представления стоит проверять дополнительное покрытие известных
    объявлений при неизменном итоговом бюджете Top-300. Холодные цели остаются
    отдельной частью задачи. Итоговый NDCG проверяется после добавления кандидатов
    и переобучения ранкера с признаками нового источника.
    """),
    ]


def run() -> None:
    destination = Path("notebooks/representations")
    destination.mkdir(parents=True, exist_ok=True)
    for name, cells in [("01_user_vs_anchor", user_anchor()), ("02_als_missed_targets", missed())]:
        notebook = nbformat.v4.new_notebook(
            cells=cells,
            metadata={
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
            },
        )
        path = destination / f"{name}.ipynb"
        nbformat.write(notebook, path)
        NotebookClient(
            notebook, timeout=300, resources={"metadata": {"path": str(Path.cwd())}}
        ).execute()
        nbformat.write(notebook, path)
        html, _ = HTMLExporter().from_notebook_node(notebook)
        (ROOT / f"{name}.html").write_text(html, encoding="utf-8")
        print(f"Executed {name}: {len(cells)} cells", flush=True)


if __name__ == "__main__":
    run()
