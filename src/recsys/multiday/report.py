from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

from recsys.multiday.worker import config
from recsys.representations.reports import code, md, setup


def run() -> None:
    root = Path(config()["output_dir"])
    initial = setup()
    initial.source = initial.source.replace(
        "artifacts/representation-eda-v1", "artifacts/multiday-v1"
    )
    initial.source += (
        "\nsummary = pl.read_csv(ART/'summary.csv')"
        "\ndaily = pl.read_csv(ART/'daily_summary.csv')"
        "\ngate = json.loads((ART/'retrieval_gate.json').read_text(encoding='utf-8'))"
    )
    cells = [
        md("""
    # Междневные связи между объявлениями

    **Вопрос.** Найдут ли перекрывающиеся окна co-visitation цели,
    которые пропускает существующий набор источников?

    Сравниваются окна 1, 3 и 7 календарных дней. Вариант на 7 дней дополнительно
    проверяется с затуханием событий внутри окна. Итоговый бюджет всегда Top-300.
    """),
        md("""
    ### Протокол и входные данные

    Ранние проверочные срезы retrieval: −8 и −7. Основная валидация: −4 и −3.
    Лучшее окно выбирается по Recall на ранних срезах. Контроль −2 и −1 остаётся закрытым.
    Здесь модели ранжирования не используются. Для NDCG на ранних срезах
    понадобилось бы обучение ранкера только на предшествующих данных.

    Отчёт использует `summary.csv`, `daily_summary.csv`, `costs.csv` и
    `retrieval_gate.json` из `artifacts/multiday-v1`.
    Подготовка исследования из корня:
    `uv run --locked --group training --group eda python -m recsys.multiday.run`.
    Нужны исходный каталог, временные срезы, исходные retrieval-списки,
    история пользователей и матрицы `artifacts/classic-cache` предыдущего цикла.

    Выполнение только отчёта:
    `uv run --locked --group training --group eda python -m recsys.multiday.report`.
    Архив `artifacts/multiday-v1/review-inputs.zip` содержит отчёт и готовые таблицы.
    """),
        initial,
        md("""
    ### Что именно меняется

    Для каждого активного дня пользователя собираются объявления этого дня и
    предшествующих дней окна. Окна перекрываются. Корзина ограничена 40 последними
    уникальными объявлениями. Соседство использует нормированный cosine и прежнее
    сглаживание. На одно опорное объявление сохраняется до 500 соседей.

    Профиль запроса остаётся прежним: до пяти последних объявлений по событиям
    и anchor с повышенным весом. Новый источник возвращает до 100 допустимых
    объявлений. Исключаются anchor и прежние контакты, сохраняются категория и регион.

    У всех вариантов остаётся прежнее затухание веса корзин с полупериодом 7 дней.
    Дополнительное затухание в последнем варианте уменьшает вклад события по его
    давности относительно конца окна с полупериодом 3 дня.

    Daily vote повторно добавляет голос существующего дневного источника.
    Это контроль изменения веса при fusion. Все источники объединяются RRF
    со смещением 60 и усекаются до 300 кандидатов.
    """),
        code("""
    labels = {'baseline':'Исходный Top-300','daily_vote':'Повторный дневной голос',
              'window3':'Окно 3 дня','window7':'Окно 7 дней','window7_decay':'7 дней и затухание'}
    all_targets = summary.filter(pl.col('scope') == 'all')
    display(all_targets.select('split','variant','recall','query_mean','ci_low','ci_high',
                               'source_recall','novel_retained').sort('split','recall',descending=True))
    fig, axes = plt.subplots(1,2,figsize=(13,4))
    for ax, split, title in zip(axes,['rolling','validation'],['Дни −8 и −7','Дни −4 и −3']):
        part = all_targets.filter(pl.col('split') == split).sort('variant')
        value = part['query_mean'].to_numpy()*100
        error = np.vstack([value-part['ci_low'].to_numpy()*100,
                           part['ci_high'].to_numpy()*100-value])
        y = np.arange(part.height)
        ax.errorbar(value,y,xerr=error,fmt='o',capsize=4)
        ax.set_yticks(y,[labels[v] for v in part['variant']])
        ax.axvline(0,color='gray',linestyle=':')
        ax.set_title(title)
        ax.set_xlabel('Изменение Recall@300, п.п.')
        ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(ART/'multiday_recall.png',dpi=140,bbox_inches='tight')
    plt.show()
    """),
        md("""
    ### Какие цели добавляются

    Recall усредняется по запросам с целями. Все их цели входят в знаменатель.
    Sparse-группа содержит цели с аудиторией от 1 до 5 пользователей в матрице
    своего рынка за 14 дней. Цели без событий в этой матрице учитываются отдельно.
    В каждом разрезе усредняются запросы, имеющие хотя бы одну цель этого разреза.
    Интервалы разницы получены 1000 повторными выборками пользователей.

    `novel_retained` считает цели, отсутствовавшие во всех исходных retrieval-списках
    и попавшие в новый Top-300. Added и lost считают находки и потери относительно
    прежнего Top-300. Эти числа показывают вклад новых связей после ограничения бюджета.
    """),
        code("""
    sparse = summary.filter(pl.col('scope') == 'sparse')
    display(sparse.select('split','variant','queries','recall','query_mean','ci_low','ci_high',
                         'novel_retained').sort('split','recall',descending=True))
    chosen = gate['chosen_on_rolling']
    chosen_rows = summary.filter((pl.col('scope') == 'all') & (pl.col('variant') == chosen))
    display(chosen_rows.select('split','variant','added_targets','lost_targets','novel_retained'))
    fig, ax = plt.subplots(figsize=(11,4))
    for variant in ['baseline','daily_vote',chosen]:
        part = daily.filter((pl.col('scope') == 'all') &
                            (pl.col('variant') == variant)).sort('day')
        ax.plot(part['day'],part['recall']*100,marker='o',label=labels[variant])
    ax.set_xlabel('День относительно сбора')
    ax.set_ylabel('Recall@300, %')
    ax.legend()
    plt.tight_layout()
    fig.savefig(ART/'multiday_daily.png',dpi=140,bbox_inches='tight')
    plt.show()
    """),
        md("""
    ### Стоимость и решение о ранкере

    Следующий этап открывается при положительном дополнительном покрытии на ранних
    срезах и основной валидации, улучшении sparse-покрытия и наличии новых целей
    после fusion. На ранних срезах требуется также превзойти дневной контроль.

    Новый пул потребует признаков для новых кандидатов и одинакового обучения
    сравниваемых ранкеров. Полные ALS-сходства доступны только для сохранённых
    векторов, поэтому перед NDCG отдельно проверяется покрытие этих признаков.
    """),
        code("""
    costs = pl.read_csv(ART/'costs.csv')
    display(costs.group_by('variant').agg(pl.col('seconds').sum(),
        (pl.col('peak_process_rss_bytes').max()/1e9).alias('peak_process_GB')))
    display(pl.DataFrame([{'condition':key,'passed':value}
                         for key,value in gate['conditions'].items()]))
    display(pl.DataFrame(gate['chosen_vs_daily_vote']))
    chosen_label = labels[gate['chosen_on_rolling']]
    decision = ('Критерии перехода к проверке ранкера выполнены.' if gate['passes'] else
                'Критерии перехода к проверке ранкера выполнены не все.')
    display(Markdown(f'На ранних срезах выбран **{chosen_label}**. {decision}'))
    """),
        md("""
    ### Интерпретация

    Сначала оценивается прирост после ограничения Top-300, затем его происхождение.
    Превосходство над дневным контролем указывает на пользу расширенных окон
    относительно простого дополнительного голоса источника.

    Итоговый NDCG остаётся отдельной проверкой. Результаты этого этапа определяют,
    какое окно стоит передавать ранкеру и какие разреженные цели остаются
    исследовательским сегментом для более сложных представлений.
    """),
    ]
    path = Path("notebooks/retrieval/01_multiday_covisitation.ipynb")
    path.parent.mkdir(parents=True, exist_ok=True)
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
    (root / "01_multiday_covisitation.html").write_text(html, encoding="utf-8")
    print(f"Executed multiday report: {len(cells)} cells", flush=True)


if __name__ == "__main__":
    run()
