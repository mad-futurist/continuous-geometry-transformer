# Continuous Geometry Transformer — эксперимент 01

Исследовательский прототип связывания концов видимых штрихов. Сравнение CGT и
такого же Transformer без геометрической добавки в attention, при одинаковых
входах, supervision и matching. Исходный пилот находится в `starter/` без правок.

Выполненный CPU smoke: 400 train, 100 validation, по 200 сцен на тестовое условие,
пять seed обучения. На Composition OOD: парный MLP — **0,9778 F1**, Transformer —
**0,9686**, CGT — **0,9711**. Разность CGT−Transformer +0,0025, парный 95% интервал
[−0,0055; +0,0110]: заранее выбранный критерий практической пользы не выполнен.
Пройдены 16 тестов и сверены 61 600 результатов «сцена × метод × декодер».
Целевой benchmark 10k и внешние данные не запускались.

Основной отчёт: [research/experiment01_report_ru.md](research/experiment01_report_ru.md).
Протокол: [research/protocol.md](research/protocol.md).
Поставленный запрос сохранён в `EXPERIMENT_REQUEST.md`; исходный архивный — `CGT_prompt.md`.

## Установка (PowerShell, CPU)

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -r requirements-lock.txt
uv pip install --python .venv/Scripts/python.exe -e . --no-deps
```

Для иной платформы установите совместимую сборку PyTorch. Полный эксперимент
исполняется на CPU; наличие видеокарты не означает её использования.

## Команды

```powershell
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m cgt.cli audit --config configs/smoke.yaml
.venv/Scripts/python.exe -m cgt.cli run --config configs/smoke.yaml
.venv/Scripts/python.exe -m cgt.cli controls --config configs/smoke.yaml
.venv/Scripts/python.exe scripts/dataset_diagnostics.py
.venv/Scripts/python.exe scripts/transformation_diagnostics.py
.venv/Scripts/python.exe scripts/context_diagnostic_v1_1.py
.venv/Scripts/python.exe -m cgt.cli report --config configs/smoke.yaml
.venv/Scripts/python.exe scripts/append_report_analysis.py
```

Повтор `run` продолжает прерванные обучения по `last.pt`, использует уже законченные
запуски и повторно создаёт одинаковые сцены. Изменённый конфиг требует нового output,
чтобы не переписать замороженный протокол. Для независимого воспроизведения замените
только `output` в копии конфига. Исходники и конфиг протокола должны соответствовать
запуску; после исправления ошибки повторяются затронутые оценки.

Отдельные CLI:

```powershell
.venv/Scripts/python.exe -m cgt.cli generate --config configs/smoke.yaml
.venv/Scripts/python.exe -m cgt.cli train --method cgt --seed 42 --config configs/smoke.yaml
.venv/Scripts/python.exe -m cgt.cli evaluate --method cgt --seed 42 --config configs/smoke.yaml
```

`configs/benchmark.yaml` задаёт целевой 10k train / 2k validation / 2k test бюджет.
Наличие конфига не означает, что он был выполнен. Результаты — только в отчёте и CSV.
Дополнительные диагностические скрипты привязаны к smoke-output. Context v1.1 —
явно вторичная post-hoc проверка исправленного масштаба; первоначальные результаты
context сохранены отдельно и не заменялись. Обоснование — в отчёте.

Повтор исходного пилота без перезаписи архивных журналов:

```powershell
.venv/Scripts/python.exe scripts/reproduce_starter.py --seeds 42 43 44
```

## Реализация

- `geometry.py`, `data.py`: непрерывные исходные семейства, численная инверсия длины
  дуги, наблюдаемые фрагменты, маски, шум, независимые RNG, manifest и хеши.
- `baselines.py`: расстояние, геометрическая эвристика, энергия Hermite-моста;
  nuisance-контроль по длине, радиусу и плотности.
- `models.py`: pair MLP, local MLP, Transformer, message passing, CGT; симметричные
  логиты, NONE, padding, нулевой начальный attention bias.
- `decoding.py`, `metrics.py`: greedy и general-graph matching, метрики до/после
  сборки, контуры, циклы, bootstrap по сценам и seed.
- `training.py`, `controls.py`: checkpoints, resume, overfit 8, shuffled labels,
  случайная инициализация bias.
- `visualization.py`, `report.py`: рисунки и отчёт из полученных результатов.

`outputs/experiment01/` содержит CSV, manifests, протокол и графики. Точные массивы
наблюдений, полные логиты и checkpoints хранятся локально и исключены из Git;
их можно восстановить приведёнными командами. Входы и supervision сохранены
отдельными массивами. Кривизна отключена в основном сравнении.

Система не содержит растрового frontend, LLM и обученного непрерывного декодера.
Из данного эксперимента нельзя делать вывод о превосходстве над CNN/ViT.
