from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

from recsys.representations.reports import code, md, setup


def run() -> None:
    root = Path("artifacts/sparse-coverage-v1")
    initial = setup()
    initial.source = initial.source.replace(
        "artifacts/representation-eda-v1", "artifacts/sparse-coverage-v1"
    )
    initial.source += (
        "\ntargets = pl.read_parquet(ART/'targets.parquet')"
        "\nunfound = targets.filter(pl.col('reason') == 'not_found_known')"
        "\nsummary = json.loads((ART/'complete.json').read_text(encoding='utf-8'))"
    )
    cells = [
        md("""
    # Почему не находятся объявления с небольшой аудиторией

    **Вопрос.** Какие из 7 706 целей, пропущенных всеми источниками,
    представлены в ALS и связаны с доступной историей пользователя?

    Аудит использует валидационные дни −4 и −3. ALS повторно не обучается.
    Единицей учёта является пара «запрос, целевое объявление».
    """),
        md("""
    ### Входы и воспроизведение

    Отчёт использует `targets.parquet`, `complete.json`, `within_market_audience.csv`
    и `native_recall_depth.csv` из `artifacts/sparse-coverage-v1`.

    Подготовка: `uv run --locked --group training python -m recsys.representations.sparse`.
    Нужны цели `artifacts/representation-eda-v1`, факторы `artifacts/full-als-v1`,
    запросы и история `artifacts/research-v1`, датированные матрицы `artifacts/classic-cache`
    и сохранённые собственные списки ALS из предыдущего retrieval.

    Отчёт:
    `uv run --locked --group training --group eda python -m recsys.representations.sparse_report`.
    Для повторного выполнения ячеек достаточно четырёх перечисленных файлов
    и окружения с группой `eda`. Контрольные дни остаются закрытыми.
    Готовые ноутбуки и таблицы включены в `artifacts/review-inputs.zip`.
    После переноса архива в корень проекта:
    `uv run --locked python -m recsys.review_bundle unpack --file review-inputs.zip`.
    """),
        initial,
        md("""
    ### Наличие фактора и сохранённого вектора

    ALS обучается отдельно для каждого сочетания микрокатегории и региона.
    Объявление представлено в модели запроса, если в его рынке есть хотя бы
    одно взаимодействие с ним за 14 дней до отсечки. Пользователь также должен
    присутствовать в этой матрице.

    В предыдущем цикле сохранены только векторы кандидатов Top-300 и опорных
    объявлений. Часть ненайденных целей встречается в пулах других запросов,
    поэтому их векторы тоже доступны. Отсутствие в сохранённом наборе отмечается
    отдельно от отсутствия в обучении ALS.

    Граница Top-100 является минимальным score в полном собственном списке ALS
    того же запроса. Для доступных векторов сравниваем score цели с этой границей.
    """),
        code("""
    labels = {'no_item_in_matrix':'Нет объявления в матрице рынка',
              'no_user_in_matrix':'Нет пользователя в матрице',
              'factor_not_persisted':'Фактор обучался, вектор не сохранён',
              'below_top100_boundary':'Score ниже границы Top-100',
              'near_top100_boundary':'Score около границы Top-100',
              'no_full_top100_boundary':'Нет полного списка Top-100'}
    status = unfound.group_by('score_status').len(name='pairs').sort('pairs',descending=True)
    display(status)
    fig, ax = plt.subplots(figsize=(11,4))
    ax.barh([labels[v] for v in status['score_status']],status['pairs'])
    ax.invert_yaxis()
    for i, count in enumerate(status['pairs']):
        ax.text(count,i,f' {count:,}',va='center')
    ax.set_xlim(0,status['pairs'].max()*1.14)
    ax.set_xlabel('Ненайденные целевые пары с историей')
    plt.tight_layout()
    fig.savefig(ART/'sparse_factor_status.png',dpi=140,bbox_inches='tight')
    plt.show()
    missing = unfound.filter(pl.col('matrix_users') == 0)
    other_market = missing.filter(pl.col('audience_14d') > 0).height
    supported = summary['unfound_with_item_in_matrix']
    display(Markdown(f"В матрице нужного рынка представлены **{supported:,} "
        f"из {unfound.height:,}** ненайденных целей. Среди {missing.height} отсутствующих "
        f"у {other_market} есть события в матрицах других рынков."))
    """),
        md("""
    ### Аудитория внутри одинаковых рынков и глубина retrieval

    Для контроля размера рынка выбраны одни и те же пары «рынок, день»,
    содержащие минимум пять целевых пар в каждой группе аудитории: 1–5, 6–19, 20+.
    Сначала считаем долю найденных целей внутри рынка и группы, затем усредняем
    рынки с одинаковым весом. Аудитория считается по матрице конкретного рынка.

    Сохранённые собственные списки ALS позволяют точно проверить глубины до 100.
    На втором графике Recall усредняется по запросам с целями. Все цели входят
    в знаменатель. Более глубокий Top-K требует оценок остальных допустимых
    объявлений, поэтому значения для 300 и 1000 здесь не рассчитываются.
    """),
        code("""
    market = pl.read_csv(ART/'within_market_audience.csv')
    display(market.group_by('audience_bin').agg(pl.len().alias('market_days'),
        pl.col('found_share').mean()).sort('audience_bin'))
    depth = pl.read_csv(ART/'native_recall_depth.csv')
    fig, axes = plt.subplots(1,2,figsize=(12,4))
    table = market.group_by('audience_bin').agg(pl.col('found_share').mean()).sort('audience_bin')
    axes[0].plot(['1–5','6–19','20+'],table['found_share']*100,marker='o')
    axes[0].set_xlabel('Аудитория объявления за 14 дней')
    axes[0].set_ylabel('Целевые пары, найденные ALS, %')
    axes[0].set_title('Одинаковые рынки и дни')
    for group in depth.partition_by('day'):
        group = group.sort('k')
        value = group['query_mean'].to_numpy()*100
        error = np.vstack([value-group['ci_low'].to_numpy()*100,
                           group['ci_high'].to_numpy()*100-value])
        axes[1].errorbar(group['k'],value,yerr=error,marker='o',capsize=3,
                         label=f"День {group['day'][0]}")
    axes[1].set_xlabel('Глубина собственного списка ALS')
    axes[1].set_ylabel('Recall по запросам, %')
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(ART/'sparse_market_and_depth.png',dpi=140,bbox_inches='tight')
    plt.show()
    """),
        md("""
    ### Связь с историей через других пользователей

    Берём до 20 последних уникальных просмотренных объявлений рынка за 14 дней,
    включая anchor. Для каждого проверяем общих пользователей с целевым объявлением
    в той же исторической матрице. Удаляем самого покупателя и само целевое объявление
    из опорных элементов маршрута.

    `bridge_users` считает разных других пользователей, связанных и с целью,
    и хотя бы с одним опорным объявлением. Такой маршрут оценивает доступный
    локальный поведенческий сигнал для retrieval.
    События другого пользователя могут относиться к разным дням окна.
    Текущий co-visitation строит связи внутри дневных корзин.

    Для сравнения score нормирован на размах значений собственного Top-100
    того же запроса. Ноль соответствует границе списка. Показаны только цели
    с сохранёнными векторами и полным Top-100.
    """),
        code("""
    reasons = ['als_kept','other_kept','not_found_known']
    names = ['Нашёл ALS','Нашли другие','Никто не нашёл']
    fig, axes = plt.subplots(1,2,figsize=(12,4))
    shares = [(targets.filter(pl.col('reason') == r)['bridge_users'] > 0).mean()*100
              for r in reasons]
    axes[0].bar(names,shares)
    axes[0].set_ylabel('Целевые пары со связью через другого пользователя, %')
    axes[0].set_ylim(0,100)
    for i, value in enumerate(shares):
        axes[0].text(i,value+2,f'{value:.1f}%',ha='center')
    for reason, label in [('als_kept','Найдены ALS'),('not_found_known','Не найдены никем')]:
        part = targets.filter((pl.col('reason') == reason) &
               (pl.col('native_count') == 100) & pl.col('relative_gap_to_native100').is_not_null())
        values = np.sort(part['relative_gap_to_native100'].to_numpy())
        axes[1].plot(values,np.arange(1,len(values)+1)/len(values),
                     label=f'{label} (n={len(values)})')
    axes[1].axvline(0,color='gray',linestyle=':')
    axes[1].set_xlabel('Отрыв от границы Top-100 в долях размаха score')
    axes[1].set_ylabel('Доля целевых пар')
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(ART/'sparse_paths_and_scores.png',dpi=140,bbox_inches='tight')
    plt.show()
    display(Markdown(f"Связь через других пользователей есть у "
        f"**{summary['unfound_with_bridge']:,} из {unfound.height:,}** ненайденных целей "
        f"({summary['unfound_with_bridge']/unfound.height:.1%}). "
        f"Точный ALS-score доступен для **{summary['unfound_score_available']:,}** целей."))
    """),
        md("""
    ### Интерпретация и следующий эксперимент

    Большинство ненайденных известных объявлений присутствует в матрице своего рынка.
    У значительной части есть локальные связи с историей покупателя. В одинаковых
    рынках покрытие ALS заметно ниже для небольшой аудитории.

    Кандидат для следующей проверки: retrieval, который лучше использует такие
    разреженные связи. Текущий co-visitation уже нормирует связи по аудитории
    и использует сглаживание. Имеет смысл проверять конкретные варианты весов,
    сглаживания, ограничений соседей и объединения событий разных дней
    на дополнительном Recall при фиксированном Top-300.

    Оценки примерно половины ненайденных целей ещё не сохранены. Для полного
    разбора глубины ALS при следующем обучении стоит сохранять более широкий
    набор item-векторов. Текущий аудит оставляет эти score неизвестными.
    """),
    ]
    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
    )
    path = Path("notebooks/representations/03_sparse_item_coverage.ipynb")
    nbformat.write(notebook, path)
    NotebookClient(
        notebook, timeout=300, resources={"metadata": {"path": str(Path.cwd())}}
    ).execute()
    nbformat.write(notebook, path)
    html, _ = HTMLExporter().from_notebook_node(notebook)
    (root / "03_sparse_item_coverage.html").write_text(html, encoding="utf-8")
    print(f"Executed sparse coverage: {len(cells)} cells", flush=True)


if __name__ == "__main__":
    run()
