import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sqlite3
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from time import perf_counter

from tot_search.contracts import Hit, Variant
from tot_search.data.corpus import load_split
from tot_search.evaluation.benchmark import percentiles, peak_mb
from tot_search.evaluation.llm_queries import (
    DenseQueryExperiment, compare_candidates, missed_queries, read_traces, union_ids,
)
from tot_search.evaluation.metrics import evaluate
from tot_search.evaluation.runner import run
from tot_search.pipeline import Pipeline
from tot_search.text.llm import ChatGenerator, GenerationStore, PROMPTS, fingerprint, validate_variants

ROOT = Path(__file__).resolve().parents[1]
MODES = ("control", "llm_rewrite", "hyde")
DIGEST = "cd96b5b2e895ed6fd8b566ddc965affc43856284f28dd225fd60b1cfc5c618af"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def source_hash():
    paths = sorted((ROOT / "src/tot_search").rglob("*.py")) + [Path(__file__).resolve()]
    return fingerprint({path.relative_to(ROOT).as_posix(): sha256(path) for path in paths})


def dataset(args):
    manifest = load(args.root / "corpus/manifest.json")
    queries, gold = load_split(args.root, "dev3")
    if (manifest["version"] != "full_500k_v1" or manifest["id_sha256"] != DIGEST
            or manifest["docs"] != 500_000 or len(queries) != 536):
        raise ValueError("Expected the documented 500k corpus and all 536 dev3 queries")
    return manifest, queries, gold


def export_queries(args):
    manifest, queries, _ = dataset(args)
    target = args.output / "inputs/queries_dev3.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(dict(query_id=q.query_id, text=q.text), ensure_ascii=False) + "\n" for q in queries)
    if target.exists() and target.read_text(encoding="utf-8") != payload:
        raise FileExistsError("A different query export already exists")
    target.write_text(payload, encoding="utf-8")
    print(f"Exported {len(queries)} queries ({len({q.text for q in queries})} distinct texts): {target}")


def coverage(gold, traces):
    covered = {qid for qid in gold if union_ids(traces[qid]) & gold[qid]}
    retained = {qid for qid in gold if set(traces[qid]["final_ranks"]) & gold[qid]}
    return dict(union_success=len(covered) / len(gold), union_success_queries=len(covered),
                rrf_dropped_queries=len(covered - retained),
                unique_candidates_mean=mean(len(union_ids(row)) for row in traces.values()))


def child(args, job, name, *, query_mode="raw", depth=100):
    target = args.output / job / name
    if (target / "metrics.json").exists():
        stats = load(target / "metrics.json")
        if stats["config"]["source_sha256"] != source_hash():
            raise ValueError("Saved run used different source; choose a new output directory")
        print(f"Using saved measurement: {job}/{name}", flush=True)
        return stats
    command = [sys.executable, str(Path(__file__).resolve()), "worker", "--root", str(args.root),
               "--output", str(args.output), "--job", job, "--name", name,
               "--query-mode", query_mode, "--depth", str(depth), "--threads", str(args.threads)]
    for option in ("variants", "model", "base_url"):
        value = getattr(args, option, None)
        if value is not None:
            command.extend(["--" + option.replace("_", "-"), str(value)])
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads), PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1")
    subprocess.run(command, check=True, env=env)
    return load(target / "metrics.json")


def worker(args):
    import faiss
    import torch
    from tot_search.retrieval.bm25 import BM25
    from tot_search.retrieval.dense import DenseRetriever

    manifest, queries, gold = dataset(args)
    target = args.output / args.job / args.name
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    faiss.omp_set_num_threads(args.threads)
    bm25 = BM25(args.root, max_df=0.03)
    try:
        dense = DenseRetriever(args.root, device="cpu", n_threads=args.threads)
        by_text = None
        if args.job == "query" and args.name != "control":
            by_text = validate_variants(jsonl(args.variants), queries)

        def dense_branch(variant, k):
            text = by_text[variant.text][args.name] if by_text else variant.text
            return dense.retrieve(replace(variant, text=text), k)

        class TracedPipeline(Pipeline):
            def retrieve(self, variant, k=100):
                hits = super().retrieve(variant, k)
                self.last_trace["dense_text"] = by_text[variant.text][args.name] if by_text else variant.text
                return hits

        engine = TracedPipeline(bm25.retrieve, dense_branch, query_mode=args.query_mode, depth=args.depth)
        config = dict(experiment="E3-followup", mode=args.name, query_mode=args.query_mode,
                      base_depth=args.depth, max_df=0.03, rrf_constant=60, weights="equal",
                      index="lead/flat.faiss", encoder=dense.model_name, dense_candidate_k=500,
                      device="cpu", dense_threads=args.threads, bm25_threads=1, retrieval_cache=False,
                      query_embedding_cache=False, source_sha256=source_hash(), python=platform.python_version(),
                      filesystem_note="BM25 and environment NTFS-compressed before follow-up measurements",
                      sqlite=sqlite3.sqlite_version, processor=platform.processor(),
                      query_sha256=fingerprint([asdict(q) for q in queries]),
                      packages={name: importlib.metadata.version(name) for name in
                                ("numpy", "torch", "transformers", "sentence-transformers", "faiss-cpu")},
                      latency_scope="search with pregenerated text, including MiniLM, both searches and RRF; excludes LLM generation")
        if args.job == "query":
            config["variants_sha256"] = sha256(args.variants)
            meta = args.variants.with_name("generation_meta.json")
            config["generation"] = load(meta) if meta.exists() else {"source": "external JSONL; metadata not supplied"}
        if args.job == "service":
            service_worker(args, target, queries, gold, bm25, dense, config)
            return
        stats = run(args.root, engine.retrieve, target, split="dev3", config=config)
        traces = read_traces(target / "trace.jsonl")
        stats.update(coverage(gold, traces))
        save(target / "metrics.json", stats)
        print(json.dumps(dict(job=args.job, mode=args.name, MRR10=stats["MRR@10"],
                              success100=stats["Success@100"], p95_ms=stats["query_p95_ms"])), flush=True)
    finally:
        bm25.close()


def service_worker(args, target, queries, gold, bm25, dense, config):
    from tot_search.text.query import rewrite

    target.mkdir(parents=True, exist_ok=False)
    depths = {q.query_id: args.depth * len({" ".join(v.text.split()) for v in rewrite(q.text)})
              if args.query_mode == "raw_deep" else args.depth for q in queries}
    generator = ChatGenerator(args.model, base_url=args.base_url, api_key="local", max_tokens=256,
                              timeout=180, cache_prompt=False, max_words=80)
    store = GenerationStore(args.output / "inputs/generations" / f"{args.name}.jsonl")
    engine = DenseQueryExperiment(bm25.retrieve, dense.retrieve, mode=args.name, depths=depths,
                                  generator=generator, store=store)
    first = Variant("warmup", "raw", queries[0].text)
    bm25.retrieve(first, depths[queries[0].query_id])
    dense.retrieve(first, depths[queries[0].query_id])
    traces, runs = [], {}
    with (target / "run.jsonl").open("w", encoding="utf-8") as output, \
            (target / "trace.jsonl").open("w", encoding="utf-8") as trace_file:
        for index, query in enumerate(queries, 1):
            hits = engine.retrieve(query)
            row = engine.last_trace
            if len(row["variants"][1]["text"].split()) > 80:
                raise ValueError(f"Local generation exceeded 80 words for {query.query_id}")
            traces.append(row)
            runs[query.query_id] = [hit.doc_id for hit in hits]
            for hit in hits:
                output.write(json.dumps(dict(query_id=query.query_id, **asdict(hit))) + "\n")
            trace_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            trace_file.flush()
            if index % 10 == 0 or index == len(queries):
                print(f"local {args.name}: {index}/{len(queries)}", flush=True)
    config.update(generator=generator.config, latency_scope="live local generation, BM25, MiniLM, FlatIP and RRF")
    stats = dict(evaluate(gold, runs), queries=len(queries), split="dev3", k=100,
                 version="full_500k_v1", id_sha256=DIGEST, config=config, peak_ram_query_mb=peak_mb(),
                 service_latency_ms=percentiles([row["service_ms"] for row in traces]),
                 generation_latency_ms=percentiles([row["generation_ms"] for row in traces]))
    stats["api_truncated_responses"] = sum(bool(row.get("api_truncated")) for row in traces)
    server_info = ROOT / "storage/local_llm/server.json"
    if server_info.exists():
        import psutil
        memory = psutil.Process(load(server_info)["pid"]).memory_info()
        stats["llm_server_peak_ram_mb"] = getattr(memory, "peak_wset", memory.rss) / 1_000_000
    stats["memory_scope"] = "Search client and local LLM server are separate processes; peaks are reported separately"
    save(target / "metrics.json", stats)


def depth_quality(args, queries, gold):
    top = read_traces(args.output / "depth/top300/trace.jsonl")
    saved = {source: {} for source in ("bm25", "dense")}
    for query in queries:
        for branch in top[query.query_id]["branches"]:
            hits = [Hit(**row) for row in branch["hits"]]
            previous = saved[branch["source"]].setdefault(query.text, hits)
            if previous != hits:
                raise ValueError("Duplicate input texts produced different top-300 branches")

    def branch(source):
        return lambda variant, k: [replace(hit, variant_id=variant.variant_id)
                                   for hit in saved[source][variant.text][:k]]

    results = {}
    for name, mode, depth in (("fixed_100", "raw", 100), ("fixed_200", "raw", 200),
                               ("fixed_300", "raw", 300), ("raw_deep", "raw_deep", 100)):
        engine = Pipeline(branch("bm25"), branch("dense"), query_mode=mode, depth=depth)
        runs, traces = {}, {}
        started = perf_counter()
        for query in queries:
            hits = engine.retrieve(Variant(query.query_id, "raw", query.text))
            runs[query.query_id] = [hit.doc_id for hit in hits]
            traces[query.query_id] = engine.last_trace
        results[name] = dict(evaluate(gold, runs), **coverage(gold, traces), query_mode=mode, depth=depth,
                             replay_analysis_s=perf_counter() - started, query_p95_ms=None)
    reference = ROOT / "storage/runs/ira/full_500k_v1"
    for name, path in (("fixed_100", "e1/hybrid"), ("raw_deep", "e3/raw_deep")):
        expected = load(reference / path / "metrics.json")
        for metric in ("MRR@10", "Success@10", "Success@100"):
            if abs(results[name][metric] - expected[metric]) > 1e-12:
                raise ValueError(f"{name} does not reproduce saved {metric}")
    return results


def choose_depth(args):
    manifest, queries, gold = dataset(args)
    top300 = child(args, "depth", "top300", depth=300)
    results = depth_quality(args, queries, gold)
    results["fixed_300"]["query_p95_ms"] = top300["query_p95_ms"]
    best_quality = max((results[name]["MRR@10"], results[name]["Success@100"]) for name in results if name != "raw_deep")
    for name in ("fixed_100", "fixed_200", "fixed_300"):
        row = results[name]
        if (row["MRR@10"], row["Success@100"]) == best_quality and row["query_p95_ms"] is None:
            stats = child(args, "depth", name, depth=row["depth"])
            row["query_p95_ms"] = stats["query_p95_ms"]
    adaptive = child(args, "depth", "raw_deep", query_mode="raw_deep")
    results["raw_deep"]["query_p95_ms"] = adaptive["query_p95_ms"]
    selected = max(results, key=lambda name: (results[name]["MRR@10"], results[name]["Success@100"],
                                             -(results[name]["query_p95_ms"] or float("inf"))))
    summary = dict(version=manifest["version"], id_sha256=DIGEST, split="dev3", queries=len(queries),
                   metrics=results, selected_mode=selected, query_mode=results[selected]["query_mode"],
                   depth=results[selected]["depth"], selection_rule="MRR@10, Success@100, then lower measured search p95",
                   source_sha256=source_hash())
    save(args.output / "depth/summary.json", summary)
    report(args)
    print("Selected depth:", selected, flush=True)


def generate_local(args):
    export_queries(args)
    selected = load(args.output / "depth/summary.json")
    if not args.model or not args.base_url:
        raise ValueError("Local generation requires --model and --base-url")
    if not args.base_url.startswith(("http://127.0.0.1:", "http://localhost:")):
        raise ValueError("generate-local requires a localhost model endpoint")
    for mode in MODES[1:]:
        child(args, "service", mode, query_mode=selected["query_mode"], depth=selected["depth"])
    _, queries, _ = dataset(args)
    generated = {mode: {row["query_id"]: row for row in jsonl(args.output / f"inputs/generations/{mode}.jsonl")}
                 for mode in MODES[1:]}
    rows = [dict(query_id=query.query_id, **{mode: generated[mode][query.query_id]["text"] for mode in MODES[1:]})
            for query in queries]
    validate_variants(rows, queries)
    target = args.output / "inputs/query_variants_dev3.jsonl"
    target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    runtime_meta = ROOT / "storage/local_llm/provenance.json"
    meta = dict(source="local llama.cpp; not cloud Codex", model=args.model, queries=len(queries),
                input_sha256=sha256(args.output / "inputs/queries_dev3.jsonl"), output_sha256=sha256(target),
                prompts=PROMPTS, prompt_sha256=fingerprint(PROMPTS), max_words=80,
                postprocess="The raw model response is preserved in generations/*.jsonl; text sent to MiniLM is the first 80 whitespace-separated words.",
                runtime=load(runtime_meta) if runtime_meta.exists() else None)
    save(target.with_name("generation_meta.json"), meta)
    print("Saved and validated all 536 local rewrite/HyDE pairs", flush=True)


def query_experiment(args):
    _, queries, gold = dataset(args)
    selected = load(args.output / "depth/summary.json")
    args.variants = args.variants or args.output / "inputs/query_variants_dev3.jsonl"
    validate_variants(jsonl(args.variants), queries)
    metrics = {mode: child(args, "query", mode, query_mode=selected["query_mode"], depth=selected["depth"])
               for mode in MODES}
    traces = {mode: read_traces(args.output / f"query/{mode}/trace.jsonl") for mode in MODES}
    e1 = read_traces(ROOT / "storage/runs/ira/full_500k_v1/e1/hybrid/trace.jsonl")
    cohort = missed_queries(gold, e1)
    if len(cohort) != 115:
        raise ValueError("The original E1 missed-query cohort must contain 115 queries")
    changes = {mode: dict(vs_control=compare_candidates(gold, traces["control"], traces[mode]),
                         cohort115_vs_control=compare_candidates(gold, traces["control"], traces[mode], cohort=cohort),
                         cohort115_vs_e1=compare_candidates(gold, e1, traces[mode], cohort=cohort)) for mode in MODES}
    examples = []
    variants = validate_variants(jsonl(args.variants), queries)
    for mode in MODES[1:]:
        altered = []
        for query in queries:
            ranks = {name: next((rank for doc_id, rank in traces[name][query.query_id]["final_ranks"].items()
                                if doc_id in gold[query.query_id]), 101) for name in ("control", mode)}
            if ranks[mode] != ranks["control"]:
                altered.append(dict(query_id=query.query_id, mode=mode, raw=query.text,
                                    generated=variants[query.text][mode], before=ranks["control"], after=ranks[mode],
                                    change="improvement" if ranks[mode] < ranks["control"] else "regression"))
        for direction in ("improvement", "regression"):
            examples.extend([row for row in altered if row["change"] == direction][:2])
    summary = dict(version="full_500k_v1", id_sha256=DIGEST, split="dev3", queries=len(queries),
                   selected_depth=selected["selected_mode"], metrics=metrics, changes=changes,
                   e1_missed_query_ids=cohort, examples=examples, variants_sha256=sha256(args.variants))
    save(args.output / "query/summary.json", summary)
    best = max(MODES, key=lambda mode: (metrics[mode]["MRR@10"], metrics[mode]["Success@100"],
                                      -metrics[mode]["query_p95_ms"]))
    save(ROOT / "configs/ira_e3_followup.json", dict(source="hybrid", mode=best, version="full_500k_v1",
         id_sha256=DIGEST, query_mode=selected["query_mode"], depth=selected["depth"], rrf_constant=60,
         max_df=0.03, dense_index="lead/flat.faiss", dense_candidate_k=500, n_threads=4,
         selected_on="dev3", variants_sha256=sha256(args.variants)))
    report(args)


def report(args):
    depth_path, query_path = args.output / "depth/summary.json", args.output / "query/summary.json"
    depth = load(depth_path) if depth_path.exists() else None
    query = load(query_path) if query_path.exists() else None
    rows = ["# E3 follow-up — глубина, LLM rewrite и HyDE\n",
            "Срез 500k, все 536 запросов dev3. BM25 max_df=0.03, lead MiniLM/FlatIP, "
            "candidate_k=500, CPU, 4 потока. RRF=60, равные веса, итоговый top-100. "
            "Перед новыми замерами индекс BM25 и окружение сжаты NTFS для освобождения диска. "
            "Поэтому задержки сравниваются между новыми прогонами; старые E1/E3 служат проверкой качества.\n"]
    if depth:
        rows.extend(["## Глубина\n", "Качество рассчитано по префиксам сохранённых полных веток top-300. "
                     "p95 относится только к реальным поисковым прогонам; прочерк означает, что этот режим "
                     "не измерялся отдельно. Время пересчёта сохранённых выдач не считается временем поиска.\n",
                     "| Режим | MRR@10 | Success@10 | Success@100 | Покрытие пула | Выпали после RRF | Уникальных кандидатов | p95 поиска, мс |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for name, row in depth["metrics"].items():
            latency = f"{row['query_p95_ms']:.2f}" if row["query_p95_ms"] is not None else "—"
            rows.append(f"| {name} | {row['MRR@10']:.4f} | {row['Success@10']:.4f} | {row['Success@100']:.4f} | "
                        f"{row['union_success']:.4f} | {row['rrf_dropped_queries']} | {row['unique_candidates_mean']:.1f} | {latency} |")
        chosen = depth["metrics"][depth["selected_mode"]]
        adaptive = depth["metrics"]["raw_deep"]
        rows.append(f"\nВыбран `{depth['selected_mode']}` по MRR@10, затем Success@100 и меньшему p95. "
                    f"ΔMRR@10 к raw_deep: {chosen['MRR@10'] - adaptive['MRR@10']:+.4f}; "
                    f"p95: {chosen['query_p95_ms']:.2f} против {adaptive['query_p95_ms']:.2f} мс. "
                    "fixed_100 воспроизвёл E1 raw, адаптивный пересчёт воспроизвёл E3 raw_deep.\n")
    if query:
        rows.extend(["## Текст dense-запроса\n", "BM25 всегда получает исходный запрос. Во всех трёх вариантах "
                     "одинаковая выбранная глубина. p95 поиска с предгенерированным текстом включает MiniLM, "
                     "поиск и RRF; генерация в него не входит.\n",
                     "| Режим | MRR@10 | Success@10 | Success@100 | Покрытие пула | Новые ответы до RRF | Потери до RRF | p95 поиска, мс |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for mode, row in query["metrics"].items():
            change = query["changes"][mode]["vs_control"]
            rows.append(f"| {mode} | {row['MRR@10']:.4f} | {row['Success@10']:.4f} | {row['Success@100']:.4f} | "
                        f"{row['union_success']:.4f} | {change['union_gained_count']} | {change['union_lost_count']} | {row['query_p95_ms']:.2f} |")
        rows.extend(["", "### 115 пропусков обеих веток E1\n",
                     "| Режим | Восстановлены до RRF | Восстановлены в top-100 | Новые против контроля до RRF | Потеряны против контроля до RRF |",
                     "|---|---:|---:|---:|---:|"])
        for mode in MODES:
            original = query["changes"][mode]["cohort115_vs_e1"]
            current = query["changes"][mode]["cohort115_vs_control"]
            rows.append(f"| {mode} | {original['union_gained_count']} | {original['top100_gained_count']} | "
                        f"{current['union_gained_count']} | {current['union_lost_count']} |")
        rows.append("\n### Изменения ранга правильной статьи\n")
        for example in query["examples"]:
            before = str(example["before"]) if example["before"] <= 100 else ">100"
            after = str(example["after"]) if example["after"] <= 100 else ">100"
            rows.append(f"- `{example['query_id']}`, {example['mode']}, {example['change']}: {before} → {after}.\n"
                        f"  Исходный текст: {example['raw']}\n\n  Вариант: {example['generated']}\n")
    else:
        rows.append("\nСравнение текстов ещё не завершено; результатов LLM пока нет.\n")
    service = {}
    for mode in MODES[1:]:
        path = args.output / f"service/{mode}/metrics.json"
        if path.exists():
            service[mode] = load(path)
    if service:
        rows.extend(["## Задержка с живой локальной генерацией\n",
                     "Отдельный замер на каждом исходном запросе одним таймером: генерация, BM25, MiniLM, "
                     "FlatIP и RRF. Время не восстановлено суммированием p95.\n",
                     "| Вариант | p95 генерации, мс | p95 сервиса, мс |",
                     "|---|---:|---:|"])
        for mode, row in service.items():
            rows.append(f"| {mode} | {row['generation_latency_ms']['p95']:.2f} | {row['service_latency_ms']['p95']:.2f} |")
    rows.extend(["", "## Воспроизведение\n", "```bash",
                 "python notebooks/run_e3_followup.py export-queries --root storage/full_500k_v1 --output storage/runs/ira/full_500k_v1/e3_followup",
                 "python notebooks/run_e3_followup.py depth --root storage/full_500k_v1 --output storage/runs/ira/full_500k_v1/e3_followup",
                 "python notebooks/run_e3_followup.py query --root storage/full_500k_v1 --output storage/runs/ira/full_500k_v1/e3_followup --variants storage/runs/ira/full_500k_v1/e3_followup/inputs/query_variants_dev3.jsonl",
                 "```\n", "Варианты получены выбранной пользователем локальной моделью, а не облачным Codex. "
                 "Промпты: `notebooks/prompts/e3_llm.md`. Модель, её ревизия, параметры runtime и SHA-256 входного "
                 "и выходного JSONL записаны в `inputs/generation_meta.json`. Вывод относится к этой модели и этим промптам. "
                 "Готовые тексты проверяются до поиска: "
                 "все ID, непустые поля, максимум 80 слов, одинаковые варианты для одинаковых исходных текстов.\n",
                 "Генерации и полные трассы находятся в игнорируемом `storage/`. Весов RRF и test/E6 этот эксперимент не касается.\n"])
    (ROOT / "reports/e3_followup.md").write_text("\n".join(rows), encoding="utf-8")
    save(ROOT / "reports/e3_followup_results.json", dict(status="completed" if query else "in_progress",
         depth=depth, query=query, service=service))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("export-queries", "depth", "generate-local", "query", "report", "worker"))
    parser.add_argument("--root", type=Path, default=ROOT / "storage/full_500k_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "storage/runs/ira/full_500k_v1/e3_followup")
    parser.add_argument("--variants", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--job", choices=("depth", "query", "service"))
    parser.add_argument("--name")
    parser.add_argument("--query-mode", choices=("raw", "raw_deep"), default="raw")
    parser.add_argument("--depth", type=int, choices=(100, 200, 300), default=100)
    args = parser.parse_args()
    if args.threads != 4:
        parser.error("This protocol fixes MiniLM/FAISS to four CPU threads")
    actions = {"export-queries": export_queries, "depth": choose_depth, "generate-local": generate_local,
               "query": query_experiment, "report": report, "worker": worker}
    actions[args.command](args)


if __name__ == "__main__":
    main()
