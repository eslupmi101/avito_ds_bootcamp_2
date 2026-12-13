# Avito DS Bootcamp 2

## О проекте

Проект посвящён ранжированию объявлений в поисковой выдаче Avito. Для каждой
пары `search_id` и `item_id` нужно вычислить числовой `score`. Чем выше score,
тем выше объявление должно оказаться в выдаче.

Целевая задача — поднять объявления, с которыми пользователь с большей
вероятностью совершит полезное действие. Открытие карточки имеет вес `1`, а
контакт с продавцом — вес `3`. Поэтому контакт ценится выше открытия карточки.

Проект запускается как воспроизводимый batch-процесс. В него входят подготовка
данных, запуск эксперимента, независимая проверка метрики и сохранение
результатов по уникальной метке запуска.

## Данные и метрика

Исходные файлы находятся в `data/` и не изменяются во время экспериментов.

- `train.csv` — обучающие показы с колонкой `target`.
- `test.csv` — показы для подготовки финального решения.
- `sample_submission.csv` — шаблон ответа.
- `search_id` — идентификатор одной поисковой выдачи.
- `item_id` — идентификатор объявления.
- `day` — день показа.
- `pctr` — базовый прогноз открытия карточки.
- `target` — `0` для отсутствия действия, `1` для открытия и `3` для контакта.

Оценка — средний `NDCG@10` по выдачам, где было действие. При равных score
выше ставится объявление с лексикографически меньшим `item_id`. Внутри проекта
дни `0–2` используются для обучения, день `3` — для валидации, а день `4`
зарезервирован для финальной проверки после выбора модели.

## Быстрый запуск

Команды выполняются из корня репозитория.

### 1. Создать окружение

```bash
uv venv --python 3.12
uv sync
```

Если нужен Jupyter, после установки запусти:

```bash
.venv/bin/jupyter lab
```

Перед запуском проверь, что локально существует `data/train.csv`.

### 2. Проверить инфраструктуру

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Тесты проверяют расчёт `NDCG@10`, выравнивание ключей, конечность прогнозов,
работу базового эксперимента и обработку новых или пропущенных категорий.

### 3. Запустить контрольный эксперимент

Каждый запуск получает новую метку `run`. Существующие результаты не
перезаписываются.

```bash
.venv/bin/python -m ranking.run E00 --run baseline-local
.venv/bin/python -m ranking.verify E00 baseline-local
```

`E00` воспроизводит базовый порядок по `pctr`. Команда запуска создаёт:

- `reports/E00/baseline-local/metrics.json` — метрики и хеши данных и кода;
- `artifacts/E00/baseline-local/predictions.parquet` — прогнозы, исключённые
  из Git.

Проверяющий читает сохранённые прогнозы и независимо пересчитывает метрику. Его
результат записывается в `reports/E00/baseline-local/checks.json`.

## Жизненный цикл эксперимента

1. Создай карточку гипотезы `research/E02.md` по образцу `research/E01.md`.
2. Добавь код модели в `experiments/E02.py`.
3. Запусти тесты и исследовательский запуск с новой меткой.
4. Сохрани в `reports/E02/<run>/research.md` гипотезу, параметры, результат и
   ограничения.
5. Передай проверяющему точные `experiment` и `run`.
6. Запусти независимую проверку и сохрани `review.md` рядом с `checks.json`.
7. Продвигай модель только после решения проверяющего `PASS` и положительной
   статистически подтверждённой разницы с контролем.

Для запуска через Codex в Zed используй запросы:

```text
Проведи полный цикл E01. Сначала researcher, затем verifier в отдельном контексте.
Запусти researcher для E01 и передай мне ID и run.
Запусти verifier для E01 и run trial01.
```

Протокол двух ролей описан в [agent.md](agent.md), профили находятся в
`.codex/agents/`.

## Добавление эксперимента

Модуль эксперимента должен объявить `FEATURES`, `PARAMS` и функцию
`predict(train, target, valid)`. Функция возвращает один конечный числовой
прогноз на каждую строку `valid` в исходном порядке. Обучающие преобразования
нельзя подгонять по меткам или данным валидационного дня.

Пример запуска новой гипотезы:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m ranking.run E01 --run trial01
.venv/bin/python -m ranking.verify E01 trial01
```

Для сравнения с другим проверенным запуском передай его как контроль:

```bash
.venv/bin/python -m ranking.verify E01 trial01 --control E00 baseline
```

Проверка сравнивает хеши, наборы пар, число групп, конечность score и средний
`NDCG@10`. Для разницы используется парный bootstrap по выдачам с `2 000`
выборок и `seed=42`. Срезы по контактам и только открытиям служат
диагностикой.

## Финальная упаковка решения

Для отправки подготовь CSV с ровно тремя колонками `search_id,item_id,score`
для всех пар из `test.csv`. Затем упакуй его в компактный текстовый файл:

```bash
.venv/bin/python data/pack_submission.py submission.csv \
  --candidates data/test.csv \
  --output submission-top10.txt
```

Скрипт проверяет уникальность пар, соответствие тестовым ключам и конечность
каждого score. В Git не добавляй исходные данные, прогнозы, модели и секреты.

Чтобы получить предикты для `test.csv` после выбора эксперимента, обучи его на
всех размеченных днях `0–4`:

```bash
.venv/bin/python -m ranking.predict_test E00 \
  --output artifacts/E00/final-test/predictions.parquet \
  --csv-output artifacts/E00/final-test/predictions.csv
```

Для промежуточного кандидата повтори команду с его ID и отдельной меткой:

```bash
.venv/bin/python -m ranking.predict_test E01 \
  --output artifacts/E01/final-candidate-01/test-predictions.parquet \
  --csv-output submissions/E01-final-candidate-01/submission.csv
```

После этого упакуй выбранный CSV командой выше. Результат должен быть
`submission-top10.txt` в отдельном каталоге `submissions/`.

## Структура репозитория

```text
.
├── data/                         # локальные данные и упаковка submission
├── research/                     # карточки гипотез и инженерные исследования
├── experiments/                  # код отдельных экспериментов E00, E01, ...
├── ranking/                      # запуск и независимая проверка метрики
├── tests/                        # автоматические тесты инфраструктуры
├── reports/<ID>/<run>/           # metrics.json, research.md, review.md, checks.json
├── artifacts/<ID>/<run>/         # локальные прогнозы и модели, вне Git
├── tools/gigachat/               # tool редактуры русскоязычных документов
├── docs/ru/                      # inbox, processing и approved документы
├── .codex/agents/                # профили researcher и verifier
├── .codex/skills/                # проектные skills
├── agent.md                      # протокол экспериментов и проверки
├── AGENTS.md                     # правила работы с проектом
├── pyproject.toml                # описание проекта и зависимости
└── uv.lock                       # зафиксированные версии зависимостей
```

Обоснование хранения tools и локальных `justfile` находится в
[research/tooling/justfile-tool-storage.md](research/tooling/justfile-tool-storage.md).

## Русскоязычные документы и GigaChat

Тексты для чтения человеком редактируются через
[skill GigaChat Russian Editor](.codex/skills/gigachat-russian-editor/SKILL.md).
Исходник сохраняется отдельно от результата. В API не отправляются CSV, JSON,
ноутбуки, исходные данные и секреты.

Настройка:

```bash
cp .env_example .env
```

В `.env` укажи `GIGACHAT_AUTH_KEY`. Файл `.env` игнорируется Git и не должен
попадать в коммиты.

Для tool установлен отдельный `justfile` рядом с кодом. Из корня репозитория:

```bash
just --justfile tools/gigachat/justfile \
  dry-run docs/ru/inbox/draft.md docs/ru/approved/draft.md

just --justfile tools/gigachat/justfile \
  edit docs/ru/inbox/draft.md docs/ru/approved/draft.md
```

`dry-run` проверяет входной файл без API-запроса. Команда `edit` получает
короткоживущий токен, отправляет только текстовый Markdown и не перезаписывает
существующий результат. Для осознанной замены используй `edit-force`.

## Контрольный результат

Проверенный запуск `E00` показывает `NDCG@10 = 0.2620607044` на `5 938`
выдачах с действием. Метрики и независимая проверка сохранены в
[reports/E00/baseline](reports/E00/baseline) и
[reports/E00/post-push](reports/E00/post-push).

Подробные правила проекта находятся в [AGENTS.md](AGENTS.md), а правила полного
цикла — в [agent.md](agent.md).

## Подготовленные результаты

Текущая финальная версия использует E00/pctr, потому что проверенный E01
уступил контролю. Готовый файл для отправки находится в
[submissions/final/submission-top10.txt](submissions/final/submission-top10.txt).
Исходный ответ с колонками `search_id,item_id,score` находится в
[submissions/final/submission.csv](submissions/final/submission.csv).

Промежуточные варианты сохранены отдельно:

- [E00 test predictions](artifacts/E00/final-test/) — Parquet и CSV базовой модели;
- [E00 submission](submissions/E00-baseline/submission-top10.txt) — упакованный baseline;
- [E01 validation predictions](artifacts/E01/final-candidate-01/predictions.parquet) —
  прогнозы на дне 3;
- [E01 test predictions](artifacts/E01/final-candidate-01/test-predictions.parquet) —
  прогнозы кандидата для `test.csv`;
- [E01 submission](submissions/E01-final-candidate-01/submission-top10.txt) —
  упакованный, но отклонённый по метрике кандидат.
