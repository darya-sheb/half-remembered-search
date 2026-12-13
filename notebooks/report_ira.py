import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLICES = ("pilot", "full_500k_v1")
LABELS = {"pilot": "Пилот, 10 000 статей", "full_500k_v1": "Полный срез, 500 000 статей"}
EXPECTED = {
    "pilot": (10_000, "f3aeddee2fa056439717321d57e269ba43a310f31c376448e79568faadcbd2a1"),
    "full_500k_v1": (500_000, "cd96b5b2e895ed6fd8b566ddc965affc43856284f28dd225fd60b1cfc5c618af"),
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(metrics):
    lines = ["| Режим | MRR@10 | Success@10 | Success@100 | p50, мс | p95, мс | Пик RAM, МБ | Индексы, МБ |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in metrics.items():
        lines.append(f"| {name} | {m['MRR@10']:.4f} | {m['Success@10']:.4f} | {m['Success@100']:.4f} | "
                     f"{m['query_p50_ms']:.2f} | {m['query_p95_ms']:.2f} | {m['peak_ram_query_mb']:.1f} | "
                     f"{m['config']['index_disk_mb']:.2f} |")
    return "\n".join(lines)


def protocol(summary):
    stats = next(iter(summary["metrics"].values()))
    config = stats["config"]
    dense = next((m["config"] for m in summary["metrics"].values() if "encoder" in m["config"]), None)
    notes = [
        f"dev3, {stats['queries']} запросов, итоговый top-100. Каждый режим — отдельный процесс, "
        "один прогревочный запрос, кэш выдач и эмбеддингов выключен.",
        f"{stats['platform']}, `{config['processor']}`, Python {config['python']}, SQLite {config['sqlite']}. "
        f"BM25: один поток; MiniLM и FAISS: {config['dense_threads']} потока, CPU.",
        "p95 включает переписывание, кодирование, поиск и слияние. RAM — пиковый working set процесса; "
        "размеры файлов указаны в десятичных МБ.",
    ]
    if dense:
        notes.append(f"Энкодер `{dense['encoder']}`: lead до 256 токенов, 384D, float32, L2-норма, "
                     f"FlatIP; минимум {dense['dense_candidate_k']} dense-кандидатов до свёртки.")
    return "\n\n".join(notes) + "\n"


def examples(changes):
    lines = []
    for direction, label in (("improvement", "Улучшения"), ("regression", "Ухудшения")):
        rows = [row for row in changes if row["change"] == direction][:3]
        lines.append(f"### {label}\n")
        if not rows:
            lines.append("Таких изменений ранга в итоговом top-100 не обнаружено.\n")
            continue
        for row in rows:
            ranks = ", ".join(f"{name}={rank if rank is not None else '>100'}"
                              for name, rank in row["ranks"].items())
            text = " ".join(row["text"].split())
            if len(text) > 400:
                text = text[:397] + "..."
            lines.append(f"- `{row['query_id']}`: {ranks}. {text}\n")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=ROOT / "storage/runs/ira")
    args = parser.parse_args()
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    data = {}
    for experiment in ("e1", "e3"):
        sections, compact = [], {}
        for case in SLICES:
            path = args.runs / case / f"{experiment}_summary.json"
            if not path.exists():
                sections.append(f"## {LABELS[case]}\n\nПрогон пока не завершён.\n")
                continue
            summary = load(path)
            count, digest = EXPECTED[case]
            if (summary["version"] != case or summary["id_sha256"] != digest or summary["split"] != "dev3"
                    or any(m["docs"] != count or m["queries"] != 536 or m["id_sha256"] != digest
                           for m in summary["metrics"].values())):
                raise ValueError(f"Results do not match the documented slice: {path}")
            data[experiment, case] = summary
            stats = next(iter(summary["metrics"].values()))
            info = (f"Срез `{summary['version']}`, хеш ID: `{summary['id_sha256']}`. "
                    f"Общий корпус — {stats['config']['shared_corpus_disk_mb']:.2f} МБ.\n")
            sections.extend([f"## {LABELS[case]}\n", info, table(summary["metrics"]), ""])
            compact[case] = {key: value for key, value in summary.items() if key != "rank_changes"}
            if experiment == "e1":
                pairs, coverage = summary["gold_pairs"], summary["query_coverage"]
                sections.append(
                    f"Правильные пары `(query_id, doc_id)` в top-100: только BM25 — {pairs['bm25_only']}, "
                    f"только dense — {pairs['dense_only']}, обе ветки — {pairs['both']}. "
                    f"Из объединения {pairs['union']} правильных пар RRF сохранил {pairs['rrf_retained']}; "
                    f"за cutoff выпали {pairs['rrf_dropped']}.\n\n"
                    f"Запросы: только BM25 нашёл ответ для {coverage['bm25_only']}, только dense — "
                    f"для {coverage['dense_only']}, обе ветки — для {coverage['both']}, "
                    f"ни одна — для {coverage['neither']}.\n")
                bm25, hybrid = summary["metrics"]["bm25"], summary["metrics"]["hybrid"]
                sections.append(f"Гибрид относительно BM25: ΔMRR@10 = {hybrid['MRR@10'] - bm25['MRR@10']:+.4f}, "
                                f"ΔSuccess@100 = {hybrid['Success@100'] - bm25['Success@100']:+.4f}; "
                                f"отношение p95 = {hybrid['query_p95_ms'] / bm25['query_p95_ms']:.2f}.\n")
                sections.append(f"Пул для Лизы: `storage/runs/ira/{case}/e1/hybrid/pool.json`. "
                                "В файле есть `query_id → doc_id`, конфиг и хеш среза.\n")
            else:
                sections.extend(["| Режим | Поисков/запрос | Получено кандидатов | Уникальных статей |",
                                 "|---|---:|---:|---:|"])
                for name, metrics in summary["metrics"].items():
                    sections.append(f"| {name} | {metrics['searches_mean']:.2f} | "
                                    f"{metrics['retrieved_candidates_mean']:.1f} | "
                                    f"{metrics['unique_candidates_mean']:.1f} |")
                multi, deep = summary["metrics"]["multi"], summary["metrics"]["raw_deep"]
                sections.append(
                    f"\nКонтроль raw_deep относительно multi: ΔMRR@10 = "
                    f"{deep['MRR@10'] - multi['MRR@10']:+.4f}, ΔSuccess@100 = "
                    f"{deep['Success@100'] - multi['Success@100']:+.4f}. "
                    f"Число кандидатов до RRF: multi — {multi['retrieved_candidates_mean']:.1f}, "
                    f"raw_deep — {deep['retrieved_candidates_mean']:.1f}; "
                    f"уникальных статей — {multi['unique_candidates_mean']:.1f} и "
                    f"{deep['unique_candidates_mean']:.1f}.\n")
                if deep["MRR@10"] > multi["MRR@10"] and deep["Success@100"] >= multi["Success@100"]:
                    sections.append("В этой проверке преимущество нескольких формулировок над контролем "
                                    "числа кандидатов не подтвердилось. Увеличение глубины исходного запроса "
                                    "дало более полезный пул, чем повторный поиск по вариантам.\n")
                sections.append(f"По dev3 выбран `{summary['selected_query_mode']}`: сначала MRR@10, "
                                "при равенстве Success@100, затем меньший p95. Выбор пилота и полного среза "
                                "хранится отдельно; итоговая рекомендация использует полный срез.\n")
                changes = summary["rank_changes"]
                sections.append("Изменение ранга первого правильного ответа при raw → multi: "
                                f"улучшений — {sum(row['change'] == 'improvement' for row in changes)}, "
                                f"ухудшений — {sum(row['change'] == 'regression' for row in changes)}. "
                                "Ранги за пределами итогового пула обозначены `>100`.\n")
                sections.append(examples(changes))
                samples = []
                for direction in ("improvement", "regression"):
                    samples.extend([row for row in changes if row["change"] == direction][:3])
                compact[case]["examples"] = samples
        if experiment == "e1":
            intro = ("# E1 — BM25, dense и гибрид\n\n"
                     "BM25 использует `max_df=0.03`; dense — lead MiniLM и точный FlatIP Андрея. "
                     "В каждую ветку передаётся исходный запрос и глубина 100. "
                     "RRF суммирует `1 / (60 + rank)`, ничьи разрешаются по строковому `doc_id`.\n\n")
        else:
            intro = ("# E3 — Варианты запроса\n\n"
                     "Во всех режимах используются те же BM25, lead FlatIP и RRF из E1. "
                     "`raw` оставляет текст исходным; `clean` удаляет фиксированные приветствия, вводные "
                     "и благодарности вне цитат. Регистр, имена, цитаты и отрицания сохраняются. "
                     "`relaxed` ослабляет явно сомнительный год после маркеров вроде `around`, `maybe`, "
                     "`I think`; точные годы и цитаты сохраняются, ослабление после близкого отрицания пропускается.\n\n"
                     "`multi` сливает списки raw/clean/relaxed, различных после нормализации пробелов. Одинаковый текст "
                     "выполняется один раз. Контроль `raw_deep` увеличивает глубину каждой ветки "
                     "до `100 × m`, где `m` — число различных вариантов исходного запроса. "
                     "Итоговый cutoff всех режимов — 100, фактические размеры пулов приведены ниже. "
                     "Результаты raw взяты из E1.\n\n")
        completed = [summary for (name, _), summary in data.items() if name == experiment]
        if completed:
            intro += protocol(completed[0]) + "\n"
        commands = ("## Воспроизведение\n\n```bash\n"
                    f"python notebooks/run_ira.py --root storage/pilot --output storage/runs/ira/pilot --experiment {experiment}\n"
                    f"python notebooks/run_ira.py --root storage/full_500k_v1 --output storage/runs/ira/full_500k_v1 --experiment {experiment}\n"
                    "python notebooks/report_ira.py\n```\n\n"
                    "Для повторного измерения выберите новую папку output. `run.jsonl` содержит итоговые выдачи; "
                    "`trace.jsonl` — списки до RRF, ранги общего пула и поля `query_id`, `candidates`, `ms`. "
                    "Варианты и записанные эмбеддинги доступны в `variants.jsonl` и `query_vectors.npy/json`. "
                    "Полные выдачи, тексты и индексы остаются в игнорируемой папке `storage/`.\n")
        (reports / f"{experiment}.md").write_text(intro + "\n".join(sections) + "\n" + commands, encoding="utf-8")
        (reports / f"{experiment}_results.json").write_text(json.dumps(compact, indent=2) + "\n", encoding="utf-8")
    final = data.get(("e3", "full_500k_v1"))
    if final:
        config = dict(version="full_500k_v1", id_sha256=final["id_sha256"], source="hybrid",
                      query_mode=final["selected_query_mode"], depth=100, rrf_constant=60,
                      bm25=dict(max_df=0.03), dense=dict(storage_name="lead", index_name="flat.faiss",
                      model_name="sentence-transformers/all-MiniLM-L6-v2", n_threads=4, device="cpu", candidate_k=500),
                      selected_on="dev3", selection_rule=final["selection_rule"])
        (ROOT / "configs").mkdir(exist_ok=True)
        (ROOT / "configs/ira_hybrid.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        trace = args.runs / "full_500k_v1/e1/hybrid/trace.jsonl"
        with trace.open(encoding="utf-8") as file:
            example = json.loads(next(file))
        (reports / "ira_trace_sample.json").write_text(json.dumps(example, indent=2) + "\n", encoding="utf-8")
    print("Saved reports/e1.md and reports/e3.md")


if __name__ == "__main__":
    main()
