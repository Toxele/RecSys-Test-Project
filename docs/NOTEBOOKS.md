# Карта ноутбуков

Карта описывает основные версии в Git.
## Данные и EDA

| Ноутбук | Вопрос |
|---|---|
| [Обзор данных](../notebooks/01_data_and_validation.ipynb) | Как устроены файлы, время, пользователи и рынки |
| [Временной протокол](../notebooks/validation/01_temporal_protocol.ipynb) | Что считать запросом, как разделить время и определить цель |
| [Потери целей](../notebooks/validation/02_target_losses.ipynb) | Где теряются положительные объявления при построении задачи |
| [Холодные цели](../notebooks/validation/03_cold_target_audit.ipynb) | Когда впервые появляются объявления без событий до отсечки |
| [Устойчивость моделей](../notebooks/validation/04_robustness.ipynb) | Сохраняется ли выигрыш ALS-признаков на разных периодах, сегментах и объёмах обучения |
| [Тренд активности](../notebooks/time/01_activity_trend.ipynb) | Как меняется активность и состав пользователей по дням |
| [Активность и повторы](../notebooks/users/01_activity_and_repeats.ipynb) | Насколько различаются объём истории и повторные действия |
| [Качество по истории](../notebooks/users/02_quality_by_history.ipynb) | Для каких пользователей сложнее найти цели |
| [Активные пользователи](../notebooks/users/03_active_users.ipynb) | Что объясняет снижение качества при большой истории |
| [Структура истории](../notebooks/users/04_history_structure.ipynb) | Как связаны давность, глубина истории и опорное объявление |
| [История рынка](../notebooks/users/05_market_history.ipynb) | Как отличается общая история от интереса внутри рынка запроса |
| [Повторы и контакт](../notebooks/intent/01_repeats_and_contact.ipynb) | Как повторные просмотры связаны с последующим сообщением |

## Бейзлайны и развитие ранжирования

| Ноутбук | Роль |
|---|---|
| [Классические методы](../notebooks/baselines/01_classic_comparison.ipynb) | Четыре источника на выборке 1% пользователей |
| [Шесть ранжировщиков](../notebooks/baselines/02_reranking_comparison.ipynb) | Деревья, MLP, Transformer и Tversky на фиксированной сотне кандидатов |
| [Отбор кандидатов](../notebooks/baselines/03_retrieval_benchmark.ipynb) | Оценка источников кандидатов и их объединений |
| [Бюджет памяти](../notebooks/baselines/04_source_budget.ipynb) | Сколько мест отдавать ранее просмотренным объявлениям |
| [Признаки из EDA](../notebooks/experiments/01_baseline_comparison.ipynb) | Отдельный вклад поведения пользователя, свежести спроса и недельного блока |
| [Обучающая выборка](../notebooks/experiments/02_training_sampling.ipynb) | Объём обучения, отрицательные примеры, источники и признаки их происхождения |
| [Память и ранкер](../notebooks/experiments/04_memory_ranker.ipynb) | Доходит ли польза личной памяти до Top-10 |
| [Общий retrieval](../notebooks/experiments/05_integrated_retrieval.ipynb) | Как объединяются широкий пул, ALS и память. Здесь зафиксированы рабочие профили |
| [Ошибки и признаки](../notebooks/experiments/06_ranking_errors_and_features.ipynb) | Что мешает найденным целям и помогают ли география и дополнительные ALS-сигналы |
| [Полные ALS-сходства](../notebooks/experiments/07_full_als_and_matched_ranks.ipynb) | Как отделить сходство от стартового ранга и проверить его в ранкере |
| [Междневной retrieval в ранкере](../notebooks/experiments/08_multiday_ranking.ipynb) | Даёт ли дополнительное покрытие улучшение итогового NDCG |

Отдельного `experiments/03` нет. Это пропуск нумерации. Ноутбук отбора с номером 03 находится в `baselines`.

Основная последовательность чтения: обучающая выборка → память → общий retrieval → ошибки → полные ALS-признаки → междневной retrieval в ранкере.

## Представления и дополнительные кандидаты

| Ноутбук | Вопрос |
|---|---|
| [Пользователь и anchor](../notebooks/representations/01_user_vs_anchor.ipynb) | Какие ALS-сходства лучше различают цели и отрицательные объявления |
| [Пропуски ALS](../notebooks/representations/02_als_missed_targets.ipynb) | Какие цели находят другие источники и что остаётся вне всех источников |
| [Небольшая аудитория](../notebooks/representations/03_sparse_item_coverage.ipynb) | Где возникает ограничение покрытия редких объявлений |
| [Междневные связи](../notebooks/retrieval/01_multiday_covisitation.ipynb) | Помогает ли объединять взаимодействия пользователя между днями |
| [GPU-пилот](../notebooks/representations/04_gpu_complementary_pilot.ipynb) | Может ли обучаемый источник дополнить текущие кандидаты на одном рынке |
| [Отрицательные примеры](../notebooks/representations/05_retrieval_negatives.ipynb) | Как влияют трудные примеры и заморозка начальных эмбеддингов |

Сводные результаты и рабочая конфигурация приведены в [пайплайне](PIPELINE.md). Числа старых сравнений и новых серий относятся к разным выборкам и способам усреднения, их нельзя сопоставлять как единый эксперимент.
