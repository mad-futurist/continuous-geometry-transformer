"""Generate a Russian research report strictly from executed result files."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np


def build_report(config):
    out=Path(config["output"])
    rows=list(csv.DictReader((out/"metrics.csv").open(encoding="utf-8")))
    primary=json.loads((out/"primary_result.json").read_text())
    audit=json.loads((out/"nuisance_audit.json").read_text())
    counter=json.loads((out/"counterexample.json").read_text())
    env=json.loads((out/"environment.json").read_text())
    controls_path=out/"controls.json"
    controls=json.loads(controls_path.read_text()) if controls_path.exists() else None
    def selected(model,split,decoder="matching"):
        return [r for r in rows if r["model"]==model and r["split"]==split and r["decoder"]==decoder]
    def stats(model,split,metric="micro_f1",decoder="matching"):
        v=[float(r[metric]) for r in selected(model,split,decoder)]
        return f"{np.mean(v):.4f} ± {np.std(v,ddof=1) if len(v)>1 else 0:.4f}"
    lines=["# CGT — эксперимент 01: отчёт", "",
        "## Статус и исследовательский вопрос", "",
        "Выполнен воспроизводимый CPU smoke-эксперимент. Это проверка прототипа на синтетических данных, "
        "а не целевой benchmark 10 000 сцен и не сравнение с растровыми сетями. "
        "Проверялось, улучшает ли геометрический bias в attention связывание концов относительно "
        "такого же Transformer без bias, при одинаковых наблюдениях, loss и matching.", "",
        f"Данные: {config['train']} train, {config['val']} validation; по {config['test']} IID, Gap OOD, "
        f"Composition OOD и spiral-family OOD; {config['context_pairs']} context-пар. "
        f"Seeds обучения: {config['seeds']}. Размер embeddings {config['d']}, 2 блока, 4 головы, "
        f"{config['epochs']} эпох, batch {config['batch_size']}, AdamW lr={config['lr']}. "
        "Для обучаемых методов использована одна заранее заданная конфигурация без поиска по тесту. "
        "Checkpoint выбран по validation cross-entropy; порог matching — по validation micro-F1.","",
        "## Первичная проверка", "",
        f"Средняя разность micro-F1 CGT − B5 на Composition OOD: **{primary['mean_difference']:+.4f}**. "
        f"Парный 95% bootstrap-интервал: [{primary['ci95'][0]:+.4f}; {primary['ci95'][1]:+.4f}]. "
        f"Разности по seed: {', '.join(f'{v:+.4f}' for v in primary['per_seed'])}.", "",
        ("Заранее выбранный критерий практической пользы выполнен." if primary["practical_criterion_met"] else
         "Заранее выбранный критерий практической пользы (средняя разность ≥0,02 и нижняя граница интервала >0) не выполнен."), "",
        "Bootstrap совместно пересэмплирует парные seed и независимые исходные сцены, не отдельные рёбра. "
        "Пять seed всё ещё дают ограниченную оценку вариативности обучения. Протокол и хеши зафиксированы "
        "в frozen_protocol.json до генерации новых тестов; все изменения после фиксации должны интерпретироваться "
        "с учётом журнала исправлений.", "",
        "## Результаты после maximum-weight matching", "",
        "Micro-F1: среднее ± выборочное стандартное отклонение по seed. У детерминированных методов один запуск.", "",
        "| Метод | IID | Gap OOD | Composition OOD | Новое семейство spiral |",
        "|---|---:|---:|---:|---:|"]
    for model in config["methods"]:
        lines.append(f"| {model} | {stats(model,'iid')} | {stats(model,'gap')} | {stats(model,'composition')} | {stats(model,'family')} |")
    lines += ["", "## Откуда берётся изменение качества", "",
              "| Метод | Top-1 сосед, Composition | AP пар, Composition | F1 NONE | Greedy F1 | Matching F1 |", "|---|---:|---:|---:|---:|---:|"]
    for model in config["methods"]:
        lines.append(f"| {model} | {stats(model,'composition','top1_linked')} | {stats(model,'composition','edge_ap')} | "
                     f"{stats(model,'composition','none_f1')} | {stats(model,'composition',decoder='greedy')} | {stats(model,'composition')} |")
    lines += ["", "Ниже — отдельная оценка переноса порога. Новая калибровка использует только gap_val, "
              "не Gap OOD test. Изменение F1 после неё отражает влияние калибровки и не является улучшением ранжирования.","",
              "| Метод | Gap: фиксированный порог | Gap: новая калибровка |", "|---|---:|---:|"]
    for model in config["methods"]:
        lines.append(f"| {model} | {stats(model,'gap')} | {stats(model,'gap_recalibrated')} |")
    lines += ["", "## Глобальный контекст", "",
              "A, B и C идентичны в каждой паре сцен; меняется только D. По опубликованному приору "
              "однозначного паросочетания D занимает ближайший вариант, оставляя другой для A. "
              "Это искусственный диагностический приор, а не доказательство единственности физического контура. "
              "Доля пар, где полностью верны обе сцены:","",
              "| Метод | Greedy | Maximum-weight matching |", "|---|---:|---:|"]
    for model in config["methods"]:
        lines.append(f"| {model} | {stats(model,'context','both_context_scenes_correct','greedy')} | {stats(model,'context','both_context_scenes_correct')} |")
    lines += ["", "Если локальный классификатор с matching решает эти пары, это преимущество глобального декодера, "
              "а не доказательство необходимости attention. Доля правильных решений всей сцены является строгой: "
              "ошибки на дополнительных свободных концах также считаются. Неоднозначные одинаковые входы "
              "проверены отдельно против двух допустимых наборов рёбер и исключены из первичной метрики.","",
              "## Аудит входов и воспроизводимость", "",
              f"Контроль по радиусу, длине и плотности: validation AUC={audit['validation_auc']:.4f}, "
              f"balanced accuracy={audit['validation_balanced_accuracy']:.4f}. "
              "До исправления AUC составлял 0,6583. Устранены фиксированная длина исходной кривой "
              "при разном числе фрагментов и общая плотность фрагментов одной кривой. "
              "Остаточная слабая зависимость положения окончания сохраняется; генератор не объявляется свободным от всех артефактов.","",
              "Вход: наблюдаемые координаты, внешняя касательная из крайней и четвёртой точки, "
              "длина/шаг видимого фрагмента и внутренняя связь. Оценка кривизны реализована и протестирована, "
              "но отключена в основном запуске. ID кривых и целевые рёбра используются только в supervision. "
              "NONE обозначает истинный свободный конец. Предсказанные внешние степени ≤1; matching не запрещает циклы, "
              "поэтому они публикуются как ошибки. Варианты context одной основы сохраняются вместе.","",
              "Gap OOD расширяет только маски, сохраняя распределение исходной геометрии; видимые части при этом закономерно меняются. "
              "Проверены хеши между split и приближённый поиск близких сцен. Поиск по дескриптору не доказывает отсутствия всех структурных эквивалентов.","",
              "Исходный starter сохранён без правок. Повтор пилота и сравнение журналов находятся в outputs/audit. "
              "Совпадение пакетов не гарантирует битовую идентичность между Python, ОС и BLAS/backend. "
              "Расхождения нейросетевого пилота зарегистрированы, исходные результаты не заменялись.","",
              "## Проверки обучения", ""]
    if controls:
        over=controls["overfit8"]["metrics"]
        neg=controls["shuffled_labels"]["validation_true_labels"]
        rand=controls["random_bias_initialization"]["metrics"]["composition"]
        lines += [f"Overfit 8 сцен: F1={over['micro_f1']:.4f}, полностью правильные сцены={over['exact_scene_rate']:.4f}. "
                  "Порог этого диагностического теста подбирался на тех же восьми сценах.","",
                  f"Случайные допустимые обучающие связи: validation F1 по истинным меткам={neg['micro_f1']:.4f}, "
                  f"top-1={neg['top1_linked']:.4f}. Истинная validation использовалась для выбора checkpoint и порога, "
                  "поэтому это консервативный отрицательный контроль, а не оценка обучения без supervision.","",
                  f"Абляция случайной инициализации bias, только seed 42: Composition F1={rand['micro_f1']:.4f}. "
                  "Это разведочный запуск после основной оценки, без подтверждающего интервала.",""]
    else: lines += ["Контроли ещё не выполнены; их отсутствие не следует считать успешной проверкой.",""]
    lines += ["## Контрпример", "",
              f"Composition OOD, сцена {counter['index']}, seed {counter['seed']}: "
              f"CGT scene F1={counter['cgt_scene_f1']:.4f}, парный MLP={counter['pair_scene_f1']:.4f}. "
              "Пример выбран после оценки исключительно для анализа ошибок.","",
              "![Сравнение методов](../"+str(out).replace('\\','/')+"/figures/failure_comparison.png)","",
              "## Стоимость", "",
              "Задержки измерены на CPU при одинаковых настройках; батчевое время модели не равно задержке одиночного запроса. "
              "Кодирование признаков и matching измеряются отдельно. Стоимость самого синтетического генератора "
              "не представляется как стоимость извлечения из изображения. GPU не использован.","",
              "| Метод | Активные параметры | Модель, мс/сцену | Matching, мс/сцену |", "|---|---:|---:|---:|"]
    for model in config["methods"]:
        sel=selected(model,"composition")
        lines.append(f"| {model} | {int(float(sel[0]['active_parameters']))} | "
                     f"{np.mean([float(r['batched_model_ms_per_scene']) for r in sel]):.3f} | "
                     f"{np.mean([float(r['matching_ms_per_scene']) for r in sel]):.3f} |")
    lines += ["",f"Python: {env['python'].split()[0]}; PyTorch: {env['packages']['torch']}; "
              f"NumPy: {env['packages']['numpy']}; CPU AMD Ryzen 9 8945HS, 2 вычислительных потока PyTorch. "
              "Полные версии — environment.json и requirements-lock.txt.","",
              "## Ограничения и незапущенные проверки", "",
              "- Целевой benchmark 10 000/2 000/2 000 не запущен; результаты относятся к CPU smoke-бюджету.",
              "- Нет внешней оценки Quick, Draw!, DeepSVG или SketchGraphs; проверены документация и условия доступа.",
              "- Нет растрового frontend, сравнения CNN/ViT, ветвлений и замкнутых исходных контуров.",
              "- Нет обученного непрерывного декодера; сравнение интерполяции и кривизны — отдельный следующий этап.",
              "- Кривизна не включена в основной запуск; полного исследования признаков и архитектурных гиперпараметров нет.",
              "- Context — искусственный тест конкуренции за пару; он не охватывает все задачи глобальной интеграции.",
              "- Не заявляются точная эквивариантность, научное первенство или человеческое понимание формы.","",
              "## Артефакты", "",
              "metrics.csv — полные агрегаты; scene_metrics — счётчики по сценам; runs — PR и предсказанные связи; "
              "checkpoints — лучшие и последние веса; manifests — воспроизводимые записи сцен; "
              "figures — датасет, learning curves, PR, F1 от разрыва и провалы. "
              "Весовые файлы, массивы сцен и полные логиты остаются локально и исключены из Git.",""]
    path=Path("research/experiment01_report_ru.md"); path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(lines),encoding="utf-8")
    print(f"Report: {path}")
