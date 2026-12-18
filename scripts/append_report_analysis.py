"""Append interpretation of executed diagnostics, keeping primary output intact."""
import csv
import json
from pathlib import Path
import numpy as np

root=Path("outputs/experiment01")
report=Path("research/experiment01_report_ru.md")
rows=list(csv.DictReader((root/"metrics.csv").open(encoding="utf-8")))
def mean(model,split,metric="micro_f1",decoder="matching"):
    return np.mean([float(r[metric]) for r in rows if r["model"]==model and r["split"]==split and r["decoder"]==decoder])
data=json.loads((root/"dataset_diagnostics.json").read_text())
text=["", "## Интерпретация полученных результатов", "",
      f"Парный MLP на Composition OOD даёт {mean('pair','composition'):.4f} F1; "
      f"Transformer — {mean('transformer','composition'):.4f}, CGT — {mean('cgt','composition'):.4f}. "
      "В рамках этого генератора и выбранного бюджета сложные модели не дают основания заменить простой парный классификатор. "
      "Это ограниченный экспериментальный вывод, а не утверждение, что attention бесполезен для любых контуров.","",
      f"Доля связанных концов, для которых ближайший конец неправильный: IID {data['iid']['hard_negative_nearest_is_wrong_fraction']:.1%}, "
      f"Gap OOD {data['gap']['hard_negative_nearest_is_wrong_fraction']:.1%}, "
      f"Composition OOD {data['composition']['hard_negative_nearest_is_wrong_fraction']:.1%}. "
      "Таким образом, усложнение композиций действительно повышает число трудных отрицательных кандидатов. "
      "При этом обучающая выборка остаётся преимущественно локально простой, что ограничивает проверку пользы глобального обучения.","",
      "В выбранном контрпримере скрытых связей вообще нет: все штрихи уже полностью видимы. "
      "Парный MLP правильно оставляет их раздельными, а CGT, Transformer и некоторые другие методы добавляют ложное соединение. "
      "Это ошибка определения необходимости соединения/NONE, а не ошибка восстановления формы скрытого участка.","",
      "Колонки NONE, NLL и ECE в основном CSV рассчитаны по сырым endpoint-логитам до применения tau. "
      "Для нейросетей это диагностика классификационной головы. У классических эвристик NONE принят за нулевую "
      "стоимость, поэтому их сырые NLL/ECE и NONE-F1 не следует интерпретировать как оценку обученной вероятностной калибровки. "
      "Основное сравнение эвристик опирается на AP, ранжирование и откалиброванный matching.","",
      "Для проверки чувствительности к порогу:","",
      "| Метод | Gap F1: замороженный tau | Gap F1: отдельная gap-validation | Изменение |",
      "|---|---:|---:|---:|"]
for model in ("pair","transformer","cgt"):
    a,b=mean(model,"gap"),mean(model,"gap_recalibrated")
    text.append(f"| {model} | {a:.4f} | {b:.4f} | {b-a:+.4f} |")
text += ["", "## Исправленная вторичная context-диагностика v1.1", "",
         "Исходный context-тест оказался смешан с сильным gap OOD: отношение расстояния между концами к длине "
         "видимого фрагмента около 1,76 при обучающем диапазоне 0,12–0,35. Исходные нулевые результаты выше "
         "сохранены и не считаются свидетельством отсутствия контекстных способностей. "
         "После их анализа выполнена явно post-hoc проверка: те же соединяемые концы ABCD и метки, "
         "но длина видимого прямого фрагмента увеличена с 0,13 до 0,8, число точек до 32. "
         "Отношение разрыва становится 0,286, шаг — 0,026. Использованы прежние веса и прежние tau, "
         "без обучения или подбора по новым ответам. Это разведочный результат, не часть первичной проверки.","",
         "| Метод | Обе сцены верны, greedy | Обе сцены верны, matching |", "|---|---:|---:|"]
ctx=list(csv.DictReader((root/"context_v1_1_metrics.csv").open(encoding="utf-8")))
for model in dict.fromkeys(r["model"] for r in ctx):
    def stat(dec):
        return np.mean([float(r["both_context_scenes_correct"]) for r in ctx if r["model"]==model and r["decoder"]==dec])
    text.append(f"| {model} | {stat('greedy'):.4f} | {stat('matching'):.4f} |")
text += ["", "Различающая информация доступна matching через оценки рёбер D-B и D-C. "
         "Успех парного MLP с matching показывает пользу глобального ограничения назначения; "
         "он сам по себе не доказывает пользу обмена информацией внутри encoder. "
         "Нужен новый заранее зафиксированный context-набор без изменения масштаба для подтверждающей оценки.","",
         "## Преобразования и вычислительные ограничения", "",
         "Описательная проверка выполнена на 40 validation-сценах и seed42. "
         "Доля сцен с изменившимся набором рёбер при прежнем tau:","",
         "| Метод | Поворот | Перенос | Масштаб ×2 | Отражение |", "|---|---:|---:|---:|---:|"]
trans=json.loads((root/"transformation_diagnostics.json").read_text())
for model,values in trans.items():
    text.append(f"| {model} | "+" | ".join(f"{values[t]['fraction_scenes_changed_edges']:.3f}" for t in ("rotation","translation","scaling","reflection"))+" |")
text += ["", "Отсутствие изменений рёбер на этой выборке не является математическим доказательством инвариантности. "
         "Парные относительные признаки устойчивы к переносу, повороту и масштабу с точностью вычислений; "
         "encoder использует абсолютные координаты, а подписанные поперечные признаки меняют знак при отражении.","",
         "Замер времени — короткая описательная CPU-проверка, а не строгий аппаратный benchmark: "
         "один прогретый проход, без выделенной машины и доверительных интервалов задержки. "
         "Отдельный замер оценки касательных/длин из готовых видимых точек находится в dataset_diagnostics.json; "
         "это не стоимость извлечения штрихов из растрового изображения.","",
         "Следующий обоснованный шаг — расширить обучающие context-задачи и проверить достаточность "
         "MLP + matching на независимых композициях и реальных штрихах. Добавление непрерывного декодера "
         "не устраняет выявленные ошибки выбора связи и должно оцениваться отдельно на истинных парах.",""]
from cgt.models import LinkNet
inventory={}
text += ["## Учёт параметров реализации", "",
         "Для сохранения одинакового порядка инициализации общий класс регистрирует также неиспользуемые "
         "в данном варианте подмодули. Они не получают градиент и не влияют на предсказание. "
         "Основная таблица показывает активные параметры; ниже отдельно приведено полное число "
         "зарегистрированных параметров с requires_grad=True. Экономия памяти по активному числу не заявляется.","",
         "| Метод | Активные параметры | Все зарегистрированные trainable |", "|---|---:|---:|"]
for model in ("pair","local","transformer","gnn","cgt"):
    net=LinkNet(model,32)
    active=net.active_parameters(); registered=sum(p.numel() for p in net.parameters() if p.requires_grad)
    inventory[model]={"active_parameters":active,"registered_trainable_parameters":registered}
    text.append(f"| {model} | {active} | {registered} |")
(root/"parameter_inventory.json").write_text(json.dumps(inventory,indent=2))
report.write_text(report.read_text(encoding="utf-8")+"\n".join(text),encoding="utf-8")
print("Appended executed diagnostic analysis")
