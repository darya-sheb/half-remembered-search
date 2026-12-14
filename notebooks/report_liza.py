import argparse
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def number(value):
    return "—" if value is None else f"{value:.4f}"


def table(columns, rows):
    return "\n".join(["| " + " | ".join(columns) + " |",
                       "| " + " | ".join(["---"] * len(columns)) + " |",
                       *["| " + " | ".join(str(v) for v in row) + " |" for row in rows]])


def report_e2(summary):
    first = summary["lead"]
    config = first["config"]
    lines = ["# E2 · Чанкинг", "", f"Срез: {first['version']}, {first['docs']} статей, "
             f"{first['queries']} запросов dev3. SHA-256 ID: `{first['id_sha256']}`.", "",
             f"Устройство запросов: {config['device']}, CPU-потоков: {config['threads']}.", "",
             "MiniLM-L6-v2, L2, FlatIP. Ищем 500 чанков, сворачиваем по лучшему score до 100 статей. "
             f"Fixed и recursive получают одинаковые {config['max_doc_tokens']} токенов исходного текста, "
             f"overlap {config['overlap']} и вход до 256 токенов. "
             "Заголовок повторяется в каждом чанке (до 64 токенов).", ""]
    lines.append(table(["Схема", "Векторы", "MRR@10", "Success@10", "Success@100", "Index p95, мс", "E2E p95, мс"],
        [[name, row["build"]["n_vectors"], *[number(row[key]) for key in
          ("MRR@10", "Success@10", "Success@100", "index_query_p95_ms", "query_p95_ms")]]
         for name, row in summary.items()]))
    lines.extend(["", table(["Схема", "Чанкинг, с", "Кодирование, с", "Сборка, с", "Матрица, МБ", "Индекс, МБ", "RSS сборки, МБ", "RSS поиска, МБ"],
        [[name, number(row["build"]["chunk_time_s"]), number(row["build"]["encoding"]["encode_time_s"]),
          number(row["build"]["index"]["build_time_s"]), number(row["build"]["encoding"]["vectors_disk_mb"]),
          number(row["build"]["index"]["disk_mb"]), number(row["build"]["peak_ram_build_mb"]),
          number(row["peak_ram_query_mb"])] for name, row in summary.items()]), ""])
    for left, right in (("lead", "recursive"), ("fixed", "recursive")):
        delta = summary[right]["MRR@10"] - summary[left]["MRR@10"]
        lines.append(f"{right} − {left}: ΔMRR@10 = {delta:+.4f}.")
    selected = max(summary, key=lambda name: (summary[name]["MRR@10"], summary[name]["Success@100"]))
    lines.extend(["", f"На пилоте наибольший MRR@10 у {selected}.",
                  "Разница recursive и fixed мала; отдельное преимущество границ чанков не подтверждено."])
    lines.extend(["", "Index p95 включает поиск и свёртку чанков на общих заранее вычисленных векторах запросов. "
                  "E2E включает кодирование текста запроса; кеш выдач и векторов запросов выключен. "
                  "Каждая схема измерена отдельным процессом после одного прогрева. "
                  "Для lead переиспользованы векторы Андрея, поэтому время их кодирования не измерялось. "
                  "Пилотные результаты не подтверждают эффект на 500k.", ""])
    return "\n".join(lines)


def report_e4(summaries):
    lines = ["# E4 · Тематическая перестановка", "", "TF-IDF + NMF, seed 42. "
             "Вход модели: заголовок и первые 3000 символов статьи. "
             "Сортировка по возрастанию `rrf_rank + weight * topic_rank`. "
             "При нулевом векторе запроса сохраняется порядок RRF.", ""]
    for name, summary in summaries.items():
        lines.extend([f"## {name}", "", f"{summary['docs']} статей, {summary['queries']} запросов dev3. "
                      f"Тем: {summary['n_topics']}. "
                      f"SHA-256 ID: `{summary['id_sha256']}`. SHA-256 пула: `{summary['pool_sha256']}`.", "",
                      table(["Вес", "MRR@10", "Success@10", "Success@100", "p95, мс", "RSS, МБ"],
                        [[row["weight"], *[number(row[key]) for key in
                          ("MRR@10", "Success@10", "Success@100", "query_p95_ms", "peak_ram_query_mb")]]
                         for row in summary["results"]]), "",
                      f"Выбранный на dev3 вес: {summary['selected_weight']:g}. "
                      f"Обучение: {summary['train_time_s']:.2f} с. Модель: {summary['model_disk_mb']:.2f} МБ. "
                      f"Векторы кандидатов: {summary['candidate_vectors_disk_mb']:.2f} МБ. "
                      f"RSS подготовки: {summary['peak_ram_build_mb']:.2f} МБ.", ""])
        if summary["selected_weight"] == 0:
            lines.extend(["Тематический сигнал не улучшил критерий выбора; сохраняем RRF с весом 0.", ""])
        else:
            before = summary["results"][0]["MRR@10"]
            after = next(row["MRR@10"] for row in summary["results"] if row["weight"] == summary["selected_weight"])
            lines.extend([f"Изменение MRR@10 на этом dev3: {after - before:+.4f}. "
                          "Вес выбран на тех же запросах; независимой оценки нет.", ""])
    lines.extend(["Во всех вариантах сохранён тот же набор кандидатов Иры из E1; Success@100 не меняется. "
                  "Веса выбираются по MRR@10, затем Success@10; при равенстве берётся меньший вес. "
                  "p95 измеряет только перестановку по сохранённым тематическим векторам и создание Hit, "
                  "в отдельном процессе для каждого веса после прогрева. "
                  "Полный срез использует модель, обученную на пилоте. Test не запускался.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--e2", type=Path, required=True)
    parser.add_argument("--e4-pilot", type=Path, required=True)
    parser.add_argument("--e4-full", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    e2 = read_json(args.e2 / "summary.json")
    e4 = dict(pilot=read_json(args.e4_pilot / "summary.json"))
    if args.e4_full:
        e4["full_500k_v1"] = read_json(args.e4_full / "summary.json")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "e2.md").write_text(report_e2(e2), encoding="utf-8")
    (args.output / "e4.md").write_text(report_e4(e4), encoding="utf-8")
    for name, data in (("e2", e2), ("e4", e4)):
        (args.output / f"{name}_results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
