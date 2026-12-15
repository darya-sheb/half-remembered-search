"""Reproducible diagnostics used by 06/07; raw corpora and runs stay in storage/.

Only corpus auditing uses test qrels, to disclose the existing sampling design.
All retrieval, parameter comparisons and uncertainty estimates use dev3 only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from pathlib import Path
from statistics import mean
from time import perf_counter

from tot_search.contracts import Qrel, Query, Variant
from tot_search.data.corpus import iter_docs, iter_ids, load_split, read_ids, read_rows
from tot_search.data.sampling import id_hash, select_ids
from tot_search.evaluation.benchmark import percentiles
from tot_search.evaluation.metrics import evaluate
from tot_search.retrieval.bm25 import BM25

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "notebooks/analysis_data"
PILOT_GRID = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.075,
              0.1, 0.125, 0.15, 0.2, 0.3, 1.0]
SOURCES = {
    "guidelines": "https://trec-tot.github.io/guidelines",
    "dataset": "https://zenodo.org/records/15356599",
    "ir_datasets": "https://ir-datasets.com/trec-tot.html#trec-tot/2025",
    "offsets_md5": "00678e3155d962bb244e034e6401b79b",
    "original_docs": 6_407_814,
    "checked_on": "2026-12-14",
}
LEXICAL_GROUPS = {
    "film_tv": {"film", "movie", "cinema", "television", "actor", "actress"},
    "music": {"music", "musician", "album", "singer", "composer", "band"},
    "geography": {"village", "municipality", "province", "district", "city", "county"},
    "sports": {"football", "basketball", "athlete", "championship", "league", "olympic"},
    "science_nature": {"species", "genus", "chemical", "physics", "scientist", "biology"},
    "history_politics": {"politician", "emperor", "dynasty", "battle", "election", "parliament"},
    "arts_books": {"novel", "writer", "author", "museum", "painting", "architect"},
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def query_order(queries):
    return sorted(queries, key=lambda q: hashlib.sha256(
        f"max-df:42:{q.query_id}".encode()).digest())


def quality_from_ranks(ranks):
    values = list(ranks.values())
    return {"MRR@10": mean(1 / r if r is not None and r <= 10 else 0 for r in values),
            **{f"Success@{k}": mean(r is not None and r <= k for r in values)
               for k in (10, 100)}}


def metric_values(ranks, qids, metric):
    import numpy as np
    if metric == "MRR@10":
        return np.array([1 / ranks[q] if ranks[q] is not None and ranks[q] <= 10 else 0
                         for q in qids], dtype=float)
    k = int(metric.split("@")[1])
    return np.array([ranks[q] is not None and ranks[q] <= k for q in qids], dtype=float)


def paired_comparison(left, right, *, samples=10_000, seed=42):
    """Difference right-left; pair by ID, not by the order in result files."""
    import numpy as np
    if left.keys() != right.keys():
        raise ValueError("Paired comparison requires identical query IDs")
    qids = sorted(left)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(qids), size=(samples, len(qids)))
    result = {}
    for metric in ("MRR@10", "Success@10", "Success@100"):
        delta = metric_values(right, qids, metric) - metric_values(left, qids, metric)
        boot = delta[draws].mean(axis=1)
        result[metric] = dict(delta=float(delta.mean()),
                             paired_bootstrap_ci95=np.quantile(boot, [.025, .975]).tolist(),
                             improved=int((delta > 0).sum()), worsened=int((delta < 0).sum()),
                             unchanged=int((delta == 0).sum()))
    return result


def summarize_runs(root, log, output, *, expected_dfs, sample_size=None, baseline=None):
    root, log = Path(root), Path(log)
    manifest = read_json(root / "corpus/manifest.json")
    queries, all_gold = load_split(root, "dev3")
    queries = query_order(queries)
    if sample_size is not None:
        queries = queries[:sample_size]
    qids = {q.query_id for q in queries}
    gold = {qid: all_gold[qid] for qid in qids}
    runs, times = defaultdict(dict), defaultdict(dict)
    for line in log.read_text().splitlines():
        row = json.loads(line)
        key = str(float(row["max_df"]))
        qid = row["query_id"]
        if qid not in qids:
            raise ValueError(f"Unexpected query in run: {qid}")
        ids = row["doc_ids"]
        if qid in runs[key] or len(ids) != len(set(ids)) or len(ids) > 100:
            raise ValueError("Duplicate run row or invalid ranking")
        runs[key][qid], times[key][qid] = ids, row["ms"]
    expected = {str(float(df)) for df in expected_dfs}
    if set(runs) != expected or any(set(run) != qids for run in runs.values()):
        raise ValueError("Incomplete sweep; all query/threshold pairs must be present")
    ranks = {df: {qid: next((i for i, doc in enumerate(ids, 1) if doc in gold[qid]), None)
                  for qid, ids in run.items()} for df, run in runs.items()}
    stats = {}
    filter_stats = {}
    for df in sorted(runs, key=float):
        with closing(BM25(root, float(df))) as engine:
            kept, before = [], []
            fallbacks = 0
            for query in queries:
                words = set(re.findall(r"[^\W_]+", query.text.lower()))
                filtered = words - engine.stop
                before.append(len(words))
                kept.append(len(filtered))
                fallbacks += not bool(filtered)
            filter_stats[df] = dict(excluded_terms=len(engine.stop),
                                    unique_words_mean=mean(before), kept_words_mean=mean(kept),
                                    removed_fraction=1-sum(kept)/sum(before),
                                    empty_after_filter=fallbacks)
        stats[df] = dict(evaluate(gold, runs[df]), latency_ms=percentiles(times[df].values()),
                         **filter_stats[df])
        if any(not math.isclose(v, stats[df][m]) for m, v in quality_from_ranks(ranks[df]).items()):
            raise AssertionError("Saved ranks and retrieved rankings disagree")
    matching = None
    if baseline:
        base = defaultdict(list)
        for line in Path(baseline).read_text().splitlines():
            row = json.loads(line)
            base[row["query_id"]].append(row["doc_id"])
        matching = sum(ids == base[q] for q, ids in runs["0.03"].items())
        if matching != len(qids):
            raise ValueError("max_df=0.03 differs from the recorded baseline")
    comparisons = {df: paired_comparison(ranks["0.03"], rs)
                   for df, rs in ranks.items() if df != "0.03"}
    summary = dict(schema_version=1, corpus=manifest["version"], docs=manifest["docs"],
                   id_sha256=manifest["id_sha256"], split="dev3", queries=len(qids),
                   query_ids=sorted(qids), query_selection="all" if sample_size is None else
                   f"lowest {sample_size} SHA256(max-df:42:query_id)",
                   query_sha256=fingerprint([(q.query_id, q.text) for q in queries]),
                   dev3_qrels_sha256=fingerprint({q: sorted(v) for q, v in gold.items()}),
                   k=100, raw_query=True, sqlite=sqlite3.sqlite_version,
                   platform=platform.platform(), bm25_source_sha256=hashlib.sha256(
                       (REPO / "src/tot_search/retrieval/bm25.py").read_bytes()).hexdigest(),
                   raw_log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
                   baseline_identical_queries=matching, results=stats, ranks=ranks,
                   paired_comparisons_vs_0_03=comparisons,
                   bootstrap=dict(samples=10000, seed=42, generator="numpy.default_rng",
                                  unit="query", interval="percentile 95%", adjusted=False),
                   timing_note="Rotating settings, warm caches, one thread. Some settings reuse "
                   "the first sweep; new settings are a separate batch. Diagnostic latency only.")
    if baseline and (Path(baseline).parent / "metrics.json").exists():
        reference = read_json(Path(baseline).parent / "metrics.json")
        summary["reference_baseline_full_dev3"] = {k: reference[k] for k in
            ("queries", "docs", "MRR@10", "Success@10", "Success@100")}
    write_json(output, summary)
    return summary


def run_max_df(root, log, dfs, *, sample_size=None, import_log=None):
    """Append only missing query/threshold pairs; safe to resume after interruption."""
    root, log = Path(root), Path(log)
    if len(set(dfs)) != len(dfs) or .03 not in dfs or any(not 0 < df <= 1 for df in dfs):
        raise ValueError("Use unique thresholds in (0, 1], including the 0.03 reference")
    queries, gold = load_split(root, "dev3")
    queries = query_order(queries)
    if sample_size is not None:
        queries = queries[:sample_size]
    log.parent.mkdir(parents=True, exist_ok=True)
    signature = dict(corpus_id_sha256=read_json(root / "corpus/manifest.json")["id_sha256"],
                     split="dev3", sample_size=sample_size, k=100,
                     query_sha256=fingerprint([(q.query_id,q.text) for q in queries]),
                     dev3_qrels_sha256=fingerprint({q.query_id:sorted(gold[q.query_id]) for q in queries}),
                     bm25_source_sha256=hashlib.sha256(
                         (REPO / "src/tot_search/retrieval/bm25.py").read_bytes()).hexdigest())
    sigpath = log.with_suffix(".signature.json")
    if sigpath.exists() and read_json(sigpath) != signature:
        raise ValueError("Existing log has a different corpus, sample or BM25 implementation")
    if not sigpath.exists() and log.exists():
        raise ValueError("Existing log lacks its signature; use a new output path")
    if not log.exists() and import_log:
        log.write_bytes(Path(import_log).read_bytes())
    write_json(sigpath, signature)
    done = set()
    if log.exists():
        for line in log.read_text().splitlines():
            row = json.loads(line)
            key = row["query_id"], float(row["max_df"])
            if key in done:
                raise ValueError("Duplicate query/threshold row")
            done.add(key)
    active = [df for df in dfs if any((q.query_id, df) not in done for q in queries)]
    print(f"{root.name}: {len(queries)} queries; {len(active)} settings need work", flush=True)
    with ExitStack() as stack, log.open("a", encoding="utf-8") as file:
        engines = {df: stack.enter_context(closing(BM25(root, df))) for df in active}
        for engine in engines.values():
            engine.retrieve(Variant("raw", "raw", queries[0].text), 100)
        for i, query in enumerate(queries):
            order = active[i % len(active):] + active[:i % len(active)] if active else []
            for df in order:
                if (query.query_id, df) in done:
                    continue
                start = perf_counter()
                hits = engines[df].retrieve(Variant("raw", "raw", query.text), 100)
                print(json.dumps(dict(query_id=query.query_id, max_df=df,
                                      ms=(perf_counter()-start)*1000,
                                      doc_ids=[h.doc_id for h in hits])), file=file, flush=True)
            if (i+1) % 64 == 0:
                print(f"{root.name}: {i+1}/{len(queries)}", flush=True)


def original_id_audit(offsets, full_ids, gold, seed):
    if offsets is None:
        return dict(status="not_verified", reason="Original ID reconstruction was explicitly skipped; "
                    "local pilot-vs-500k checks do not establish membership in the original corpus.")
    offsets = Path(offsets)
    if not offsets.exists():
        return dict(status="not_available", note="Original ID list is not present; no claim of exact validation")
    with offsets.open("rb") as file:
        digest = hashlib.file_digest(file, "md5").hexdigest()
    if digest != SOURCES["offsets_md5"]:
        raise ValueError("Official offsets checksum mismatch or incomplete download")
    count = 0

    def ids():
        nonlocal count
        for doc_id in read_ids(offsets):
            count += 1
            yield doc_id

    expected = select_ids(ids(), gold, len(full_ids), seed)
    if count != SOURCES["original_docs"]:
        raise ValueError("Unexpected original corpus size")
    return dict(status="verified", offsets_md5=digest, original_entries=count,
                selected_count=len(expected), exact_selection_match=expected == full_ids,
                missing=len(expected-full_ids), extra=len(full_ids-expected),
                selected_id_sha256=id_hash(expected))


def ks_population(sample, population_sorted):
    """Exact empirical CDF distance, including ties; population contains sample."""
    import numpy as np
    values, counts = np.unique(sample, return_counts=True)
    cumulative = np.cumsum(counts)
    left = np.searchsorted(population_sorted, values, side="left") / len(population_sorted)
    right = np.searchsorted(population_sorted, values, side="right") / len(population_sorted)
    return float(max(np.max(np.abs((cumulative-counts)/len(sample)-left)),
                     np.max(np.abs(cumulative/len(sample)-right))))


def distribution_check(sample, population, *, repeats=1000, seed=42):
    """Finite population calibration: draw without replacement, not iid KS p-values."""
    import numpy as np
    sample, population = np.asarray(sample), np.sort(population)
    observed = ks_population(sample, population)
    rng = np.random.default_rng(seed)
    null = [ks_population(rng.choice(population, size=len(sample), replace=False), population)
            for _ in range(repeats)]
    return dict(sample_n=len(sample), population_n=len(population), ks_distance=observed,
                random_sample_ks_p95=float(np.quantile(null, .95)),
                randomization_tail_probability=(1+sum(x >= observed for x in null))/(repeats+1),
                null_repeats=repeats, seed=seed, sampling="without replacement",
                sample_quantiles={str(q): float(np.quantile(sample, q)) for q in (.1,.5,.9,.95,.99)},
                population_quantiles={str(q): float(np.quantile(population, q)) for q in (.1,.5,.9,.95,.99)},
                quantile_method="numpy.quantile, linear interpolation",
                population_cdf=[[float(x), float(np.searchsorted(population, x, side="right")/len(population))]
                                for x in np.unique(np.quantile(population, np.linspace(0,1,101)))],
                sample_cdf=[[float(x), float(np.mean(sample <= x))]
                            for x in np.unique(np.quantile(sample, np.linspace(0,1,101)))])


def corpus_audit(full, pilot, offsets, output):
    import numpy as np
    full, pilot = Path(full), Path(pilot)
    fm, pm = [read_json(p / "corpus/manifest.json") for p in (full, pilot)]
    fqueries = list(read_rows(full / "corpus/queries.parquet", Query))
    pqueries = list(read_rows(pilot / "corpus/queries.parquet", Query))
    frels = list(read_rows(full / "corpus/qrels.parquet", Qrel))
    prels = list(read_rows(pilot / "corpus/qrels.parquet", Qrel))
    dev_qids = {q.query_id for q in fqueries if q.split == "dev3"}
    dev_gold = {r.doc_id for r in frels if r.query_id in dev_qids and r.relevance > 0}
    all_gold = {r.doc_id for r in frels if r.relevance > 0}
    pilot_hashes, pilot_features = {}, {}

    def features(doc):
        words = set(re.findall(r"[a-z]+", doc.text[:2000].lower()))
        return [len(doc.text), len(doc.title), doc.text.count("\n"),
                *[int(bool(words & terms)) for terms in LEXICAL_GROUPS.values()]]

    for doc in iter_docs(pilot):
        if doc.doc_id in pilot_hashes:
            raise ValueError("Duplicate pilot ID")
        pilot_hashes[doc.doc_id] = fingerprint([doc.title, doc.url, doc.text])
        pilot_features[doc.doc_id] = features(doc)
    ids, values, bg_values, pbg_values = set(), [], [], []
    mismatches, malformed, foreign_url, empty_text = [], 0, 0, 0
    from urllib.parse import urlsplit
    for i, doc in enumerate(iter_docs(full), 1):
        if not doc.doc_id or doc.doc_id in ids:
            raise ValueError("Empty or duplicate full corpus ID")
        ids.add(doc.doc_id)
        row = features(doc)
        values.append(row)
        malformed += not bool(doc.title and doc.url and isinstance(doc.text, str))
        foreign_url += urlsplit(doc.url).netloc != "en.wikipedia.org"
        empty_text += not bool(doc.text.strip())
        if doc.doc_id not in all_gold:
            bg_values.append(row)
            if doc.doc_id in pilot_hashes:
                pbg_values.append(row)
        if doc.doc_id in pilot_hashes and pilot_hashes[doc.doc_id] != fingerprint([doc.title, doc.url, doc.text]):
            mismatches.append(doc.doc_id)
        if i % 100_000 == 0:
            print(f"Corpus audit: {i:,} documents", flush=True)
    pids = set(pilot_hashes)
    expected_pilot = select_ids(ids, dev_gold, pm["docs"], fm["seed"])
    checks = dict(full_count=len(ids), pilot_count=len(pids),
                  full_id_hash_matches=id_hash(ids) == fm["id_sha256"],
                  pilot_id_hash_matches=id_hash(pids) == pm["id_sha256"],
                  pilot_is_subset=pids <= ids, exact_pilot_selection=pids == expected_pilot,
                  pilot_text_matches=len(pids)-len(mismatches), text_mismatch_ids=mismatches,
                  dev3_queries_identical=sorted((q.query_id,q.text) for q in pqueries) ==
                  sorted((q.query_id,q.text) for q in fqueries if q.split == "dev3"),
                  dev3_qrels_identical=sorted((r.query_id,r.doc_id,r.relevance) for r in prels) ==
                  sorted((r.query_id,r.doc_id,r.relevance) for r in frels if r.query_id in dev_qids),
                  malformed_rows=malformed, foreign_url_rows=foreign_url,
                  whitespace_only_text_rows=empty_text)
    if not all(checks[k] for k in ("full_id_hash_matches", "pilot_id_hash_matches", "pilot_is_subset",
                                   "exact_pilot_selection", "dev3_queries_identical", "dev3_qrels_identical")):
        raise ValueError("Corpus integrity or construction check failed")
    if mismatches or not dev_gold <= pids or not all_gold <= ids:
        raise ValueError("Corpus coverage or document content mismatch")
    print("Checking original ID selection", flush=True)
    source_audit = original_id_audit(offsets, ids, all_gold, fm["seed"])
    if source_audit.get("exact_selection_match") is False:
        raise ValueError("500k differs from the documented official ID selection")
    arrays = dict(full=np.asarray(values), pilot=np.asarray(list(pilot_features.values())),
                  full_background=np.asarray(bg_values), pilot_background=np.asarray(pbg_values))
    distribution = {}
    for name, col in (("text_chars",0), ("title_chars",1), ("newlines",2)):
        print(f"Distribution checks: {name}", flush=True)
        distribution[name] = {
            "whole": distribution_check(arrays["pilot"][:,col], arrays["full"][:,col]),
            "background": distribution_check(arrays["pilot_background"][:,col],
                                               arrays["full_background"][:,col])}
    thematic_proxies = []
    for col, (name, words) in enumerate(LEXICAL_GROUPS.items(), 3):
        shares = {name:float(array[:,col].mean()) for name,array in arrays.items()}
        p = shares["full_background"]
        n, total = len(arrays["pilot_background"]), len(arrays["full_background"])
        se = math.sqrt(p*(1-p)/n*(total-n)/(total-1))
        thematic_proxies.append(dict(group=name, keywords=sorted(words), **shares,
                                     difference=shares["pilot"]-shares["full"],
                                     background_difference=shares["pilot_background"]-p,
                                     background_srs_reference_margin95=1.96*se))
    # Lexical profile from actual FTS document frequencies, not guessed topic labels.
    with closing(BM25(full)) as fe, closing(BM25(pilot)) as pe:
        terms = [(term, count) for term,count in fe.db.execute(
            "SELECT term, doc FROM frequent WHERE doc >= 1000 ORDER BY term")]
        pe.db.execute("CREATE VIRTUAL TABLE temp.audit_vocab USING fts5vocab(main, docs, row)")
        pilot_freq = dict(pe.db.execute("SELECT term, doc FROM audit_vocab"))
    lexical = []
    for term,count in terms:
        p = pilot_freq.get(term, 0)/len(pids)
        f = count/len(ids)
        # SRS finite-population uncertainty is a diagnostic reference, not a proof.
        se = math.sqrt(f*(1-f)/len(pids)*(len(ids)-len(pids))/(len(ids)-1))
        lexical.append(dict(term=term, full_df=count, pilot_df=pilot_freq.get(term,0),
                            full_fraction=f, pilot_fraction=p, difference=p-f,
                            srs_reference_z=(p-f)/se))
    worst = sorted(lexical, key=lambda r: abs(r["difference"]), reverse=True)[:30]
    # Plot a fixed hash-selected subset, keeping the output small and reproducible.
    scatter = sorted(lexical, key=lambda r: hashlib.sha256(r["term"].encode()).digest())[:800]
    lexical_summary = dict(terms=len(lexical), full_min_df=1000,
                           mean_absolute_df_difference=mean(abs(r["difference"]) for r in lexical),
                           worst_terms=worst, scatter=scatter,
                           note="Document-frequency profile on the whole slices; influenced by forced gold. "
                           "This is a lexical proxy, not validated semantic topic annotation.")
    coverage = {name: dict(docs=len(ds), dev3_queries=len(dev_qids),
                           dev3_gold_docs=len(dev_gold & ds), dev3_coverage=len(dev_gold & ds)/len(dev_gold),
                           dev3_gold_fraction=len(dev_gold & ds)/len(ds),
                           all_labeled_docs=len(all_gold & ds), background_docs=len(ds-all_gold))
                for name,ds in (("pilot",pids),("full_500k_v1",ids))}
    orig_n = SOURCES["original_docs"]
    full_gold_share, original_gold_share = len(all_gold)/len(ids), len(all_gold)/orig_n
    background_n, original_background_n = len(ids-all_gold), orig_n-len(all_gold)
    design = dict(original_labeled_fraction=original_gold_share,
                  full_labeled_fraction=full_gold_share,
                  labeled_enrichment_full_vs_original=full_gold_share/original_gold_share,
                  max_binary_feature_bias_from_forced_gold=abs(full_gold_share-original_gold_share),
                  background_sampling_fraction=background_n/original_background_n,
                  worst_case_srs_margin95=1.96*math.sqrt(.25/background_n *
                      (original_background_n-background_n)/(original_background_n-1)),
                  assumption="SHA256(seed:doc_id) behaves as a uniform feature-independent ordering. "
                  "Fixed seed ensures reproducibility, not a mathematical randomness proof. "
                  "Margins refer to a single prespecified binary document feature, not retrieval metrics.")
    baseline_ranks = {}
    for name in ("pilot", "full"):
        run = defaultdict(list)
        for line in (REPO / f"storage/runs/{name}-bm25/run.jsonl").read_text().splitlines():
            row = json.loads(line)
            run[row["query_id"]].append(row["doc_id"])
        _,gold = load_split(full, "dev3")
        baseline_ranks[name] = {q:next((i for i,d in enumerate(run[q],1) if d in g),None)
                                for q,g in gold.items()}
    retrieval = dict(max_df=.03, queries=len(dev_qids),
                      pilot=quality_from_ranks(baseline_ranks["pilot"]),
                      full=quality_from_ranks(baseline_ranks["full"]),
                      full_minus_pilot=paired_comparison(baseline_ranks["pilot"], baseline_ranks["full"]))
    output_data = dict(schema_version=1, sources=SOURCES, seed=fm["seed"],
                       analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       platform=platform.platform(), numpy=np.__version__,
                       full_manifest=fm, pilot_manifest=pm, integrity=checks,
                       original_id_audit=source_audit, coverage=coverage,
                       sampling_design=design, distributions=distribution, lexical=lexical_summary,
                       thematic_proxies=thematic_proxies,
                       retrieval_transfer=retrieval,
                       conclusion_scope="Known-item task relevance and measured pilot-vs-500k feature checks; "
                       "no equivalence proof for retrieval difficulty or original 6.4M text distribution.",
                       feature_definitions={"text_chars":"len(text)","title_chars":"len(title)",
                                            "newlines":"text.count(newline)"},
                       background_definition="Exclude every positively labeled document in the full corpus; "
                       "test labels are used only to disclose existing corpus construction, never for tuning.")
    write_json(output, output_data)
    return output_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sweep = sub.add_parser("max-df")
    sweep.add_argument("--root", type=Path, default=REPO/"storage/pilot")
    sweep.add_argument("--log", type=Path, default=REPO/"storage/analysis/notebook_pilot/paired.jsonl")
    sweep.add_argument("--import-log", type=Path)
    sweep.add_argument("--output", type=Path, default=DATA/"max_df_pilot.json")
    sweep.add_argument("--dfs", type=float, nargs="+", default=PILOT_GRID)
    sweep.add_argument("--sample-size", type=int)
    sweep.add_argument("--baseline", type=Path)
    audit = sub.add_parser("corpus")
    audit.add_argument("--full", type=Path, default=REPO/"storage/full_500k_v1")
    audit.add_argument("--pilot", type=Path, default=REPO/"storage/pilot")
    audit.add_argument("--offsets", type=Path, default=REPO/"storage/analysis/corpus_audit/raw/trec-tot-2025-offsets.jsonl.gz")
    audit.add_argument("--skip-original-ids", action="store_true")
    audit.add_argument("--output", type=Path, default=DATA/"corpus_audit.json")
    args = parser.parse_args()
    if args.command == "max-df":
        run_max_df(args.root, args.log, args.dfs, sample_size=args.sample_size, import_log=args.import_log)
        result = summarize_runs(args.root, args.log, args.output, expected_dfs=args.dfs,
                                sample_size=args.sample_size, baseline=args.baseline)
        print(json.dumps(result["results"], indent=2), flush=True)
    else:
        result = corpus_audit(args.full, args.pilot, None if args.skip_original_ids else args.offsets, args.output)
        print(json.dumps(result["integrity"], indent=2), flush=True)


if __name__ == "__main__":
    main()
