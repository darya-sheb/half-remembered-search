"""Independent empirical validation of 500k against the original 6.4M corpus.

Offsets permit a census of compressed record sizes and HTTP Range access to
independently gzip-compressed documents. Text controls are sampled as equal-sized
blocks; uncertainty is resampled by block, preserving within-block dependence.
"""
import argparse
import gzip
import hashlib
import json
import math
import random
import re
import ssl
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from analysis_tools import (DATA, LEXICAL_GROUPS, REPO, SOURCES, fingerprint,
                            ks_population, read_json, write_json)
from tot_search.contracts import Qrel
from tot_search.data.corpus import iter_docs, iter_ids, read_rows
from tot_search.data.sampling import id_hash, select_ids

URL = "https://zenodo.org/records/15356599/files/trec-tot-2025-corpus.jsonl.gz"
SEED = 20261214
BLOCK_SIZE = 6  # 6,407,814 is exactly divisible by six.
BLOCKS = 4096
RAW = REPO / "storage/analysis/corpus_full"
FEATURES = ["text_chars", "title_chars", "newlines", *LEXICAL_GROUPS]
TLS_CONTEXT = ssl.create_default_context()
# python.org builds on macOS may lack their own CA bundle; load system roots.
if Path("/etc/ssl/cert.pem").exists():
    TLS_CONTEXT.load_verify_locations(cafile="/etc/ssl/cert.pem")
# Practical tolerances fixed before fetching/analyzing the independent texts.
TOLERANCES = dict(compressed_record_cdf=.01, text_structure_cdf_grid=.03,
                  thematic_share=.02)


def doc_features(row):
    words = set(re.findall(r"[a-z]+", row["text"][:2000].lower()))
    return [len(row["text"]), len(row["title"]), row["text"].count("\n"),
            *[int(bool(words & terms)) for terms in LEXICAL_GROUPS.values()]]


def distribution(sample, population):
    population = np.sort(population)
    sample = np.asarray(sample)
    return dict(sample_n=len(sample), population_n=len(population),
                ks_distance=ks_population(sample, population),
                sample_quantiles={str(q):float(np.quantile(sample,q)) for q in (.1,.5,.9,.95,.99)},
                population_quantiles={str(q):float(np.quantile(population,q)) for q in (.1,.5,.9,.95,.99)},
                sample_cdf=[[float(x),float(np.mean(sample <= x))]
                            for x in np.unique(np.quantile(sample,np.linspace(0,1,151)))],
                population_cdf=[[float(x),float(np.searchsorted(population,x,"right")/len(population))]
                                for x in np.unique(np.quantile(population,np.linspace(0,1,151)))])


def census(offsets, full, output):
    offsets, full = Path(offsets), Path(full)
    with offsets.open("rb") as file:
        digest = hashlib.file_digest(file,"md5").hexdigest()
    if digest != SOURCES["offsets_md5"]:
        raise ValueError("Official offsets are incomplete or have the wrong MD5")
    manifest = read_json(full/"corpus/manifest.json")
    ids = set(iter_ids(full))
    gold = {r.doc_id for r in read_rows(full/"corpus/qrels.parquet",Qrel) if r.relevance > 0}
    n = SOURCES["original_docs"]
    assert n % BLOCK_SIZE == 0
    chosen = set(random.Random(SEED).sample(range(n//BLOCK_SIZE), BLOCKS))
    sizes = np.empty(n,dtype=np.int32)
    is_gold = np.zeros(n,dtype=bool)
    selected, selected_bg, blocks, gold_found = [], [], {}, set()
    count, end = 0, 0

    def source_ids():
        nonlocal count,end
        with gzip.open(offsets,"rt",encoding="utf-8") as file:
            for i,line in enumerate(file):
                row = json.loads(line)
                doc_id = str(row["id"])
                start,stop = row["offset_start"],row["offset_end"]
                if start != end or stop <= start or i >= n:
                    raise ValueError("Offsets are discontinuous or invalid")
                sizes[i] = stop-start
                is_gold[i] = doc_id in gold
                if doc_id in gold:
                    gold_found.add(doc_id)
                if doc_id in ids:
                    selected.append(stop-start)
                    if doc_id not in gold:
                        selected_bg.append(stop-start)
                b = i//BLOCK_SIZE
                if b in chosen:
                    block = blocks.setdefault(b,dict(block=b,row_start=b*BLOCK_SIZE,
                                                     start=start,end=stop,ids=[]))
                    block["end"] = stop
                    block["ids"].append(doc_id)
                count,end = i+1,stop
                if count % 1_000_000 == 0:
                    print(f"Official ID census: {count:,}/{n:,}",flush=True)
                yield doc_id

    expected = select_ids(source_ids(),gold,manifest["docs"],manifest["seed"])
    if count != n or len(selected) != len(ids) or gold_found != gold:
        raise ValueError("Original ID coverage/count mismatch")
    if expected != ids or id_hash(expected) != manifest["id_sha256"]:
        raise ValueError("500k does not equal the documented selection from official IDs")
    result = dict(status="verified",offsets_md5=digest,original_entries=count,
                  original_compressed_bytes=end,selected_count=len(ids),gold_docs=len(gold),
                  exact_selection_match=True,missing=0,extra=0,selected_id_sha256=id_hash(expected),
                  compressed_record_bytes={"whole":distribution(selected,sizes),
                    "background":distribution(selected_bg,sizes[~is_gold])},
                  control_sampling=dict(seed=SEED,block_size=BLOCK_SIZE,blocks=BLOCKS,
                    population_blocks=n//BLOCK_SIZE,docs=BLOCKS*BLOCK_SIZE,
                    scheme="uniform blocks without replacement; independent of seed-42 corpus selection"),
                  ranges=[blocks[b] for b in sorted(blocks)])
    write_json(output,result)
    return result


def fetch_block(block, directory):
    path = directory/f"block_{block['block']:07d}.gz"

    def decode(data):
        rows = [json.loads(line) for line in gzip.decompress(data).splitlines() if line]
        if [str(r["id"]) for r in rows] != block["ids"]:
            raise ValueError("HTTP range returned unexpected document IDs")
        return rows

    if path.exists():
        return block["block"],decode(path.read_bytes())
    last = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(URL,headers={
                "Range":f"bytes={block['start']}-{block['end']-1}",
                "User-Agent":"ToT-corpus-audit/1.0"})
            with urllib.request.urlopen(req,timeout=90,context=TLS_CONTEXT) as response:
                expected = block["end"]-block["start"]
                if response.status != 206:
                    raise ValueError(f"Expected HTTP 206, received {response.status}")
                if response.headers.get("Content-Range","").split("/")[0] != f"bytes {block['start']}-{block['end']-1}":
                    raise ValueError("HTTP Content-Range mismatch")
                data = response.read(expected+1)
            if len(data) != expected:
                raise ValueError("Incomplete HTTP range")
            rows = decode(data)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
            return block["block"],rows
        except Exception as exc:
            last = exc
            time.sleep(min(2**attempt,8))
    raise RuntimeError(f"Block {block['block']} could not be fetched: {last}")


def fetch_blocks(blocks,directory):
    """Zenodo supports multipart byte ranges; batch 32 blocks per HTTP request."""
    result,missing = {},[]
    for block in blocks:
        path=directory/f"block_{block['block']:07d}.gz"
        if path.exists():
            key,rows=fetch_block(block,directory)
            result[key]=rows
        else:
            missing.append(block)
    if not missing:
        return result
    expected=sum(b["end"]-b["start"] for b in missing)
    ranges=",".join(f"{b['start']}-{b['end']-1}" for b in missing)
    error=None
    for attempt in range(4):
        try:
            req=urllib.request.Request(URL,headers={"Range":f"bytes={ranges}",
                                       "User-Agent":"ToT-corpus-audit/1.0"})
            with urllib.request.urlopen(req,timeout=90,context=TLS_CONTEXT) as response:
                if response.status!=206:
                    raise ValueError(f"Expected 206, got {response.status}")
                data=response.read(expected+32769)
            if len(data)>expected+32768:
                raise ValueError("Unexpectedly large multipart response")
            # Zenodo's range endpoint uses LF and omits the multipart Content-Type.
            # Parse its explicit boundary and verify every part's Content-Range.
            first=data.lstrip(b"\r\n").split(b"\n",1)[0].rstrip(b"\r")
            if not first.startswith(b"--"):
                raise ValueError("Missing multipart boundary")
            parts=[]
            for piece in data.split(first)[1:]:
                piece=piece.lstrip(b"\r\n")
                separator=b"\r\n\r\n" if b"\r\n\r\n" in piece[:400] else b"\n\n"
                header,sep,payload=piece.partition(separator)
                match=re.search(rb"Content-Range:\s*bytes\s+(\d+)-(\d+)/(\d+)",header,re.I)
                if not match:
                    continue
                start,end=map(int,match.group(1,2))
                size=end-start+1
                if len(payload)<size:
                    raise ValueError("Truncated multipart part")
                parts.append((start,end+1,payload[:size]))
            for block in missing:
                part=next((p for p in parts if p[0]<=block["start"] and p[1]>=block["end"]),None)
                if part is None:
                    raise ValueError("A requested range is absent")
                payload=part[2][block["start"]-part[0]:block["end"]-part[0]]
                rows=[json.loads(line) for line in gzip.decompress(payload).splitlines() if line]
                if [str(r["id"]) for r in rows]!=block["ids"]:
                    raise ValueError("Multipart document IDs mismatch")
                path=directory/f"block_{block['block']:07d}.gz"
                tmp=path.with_suffix(".tmp")
                tmp.write_bytes(payload)
                tmp.replace(path)
                result[block["block"]]=rows
            return result
        except Exception as exc:
            error=exc
            time.sleep(min(2**attempt,8))
    raise RuntimeError(f"Multipart request failed: {error}")


def compare(full, source, output, workers=20):
    full, source = Path(full),read_json(source)
    ranges = source["ranges"]
    directory = RAW/"blocks"
    directory.mkdir(parents=True,exist_ok=True)
    rows = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(fetch_blocks,ranges[i:i+32],directory) for i in range(0,len(ranges),32)]
        for future in as_completed(pending):
            rows.update(future.result())
            if len(rows) % 128 == 0 or len(rows) == len(ranges):
                print(f"Independent original texts: {len(rows)}/{len(ranges)} blocks",flush=True)
    ordered = [doc for block in sorted(rows) for doc in rows[block]]
    control_ids = {str(r["id"]) for r in ordered}
    control_hashes = {str(r["id"]):fingerprint([r["title"],r["url"],r["text"]]) for r in ordered}
    gold = {r.doc_id for r in read_rows(full/"corpus/qrels.parquet",Qrel) if r.relevance > 0}
    control = np.asarray([doc_features(r) for r in ordered])
    control_bg = np.array([str(r["id"]) not in gold for r in ordered])
    features, full_bg, matched, mismatched = [],[],0,[]
    for i,doc in enumerate(iter_docs(full),1):
        features.append(doc_features(dict(text=doc.text,title=doc.title)))
        full_bg.append(doc.doc_id not in gold)
        if doc.doc_id in control_ids:
            if fingerprint([doc.title,doc.url,doc.text]) != control_hashes[doc.doc_id]:
                mismatched.append(doc.doc_id)
            matched += 1
        if i % 100_000 == 0:
            print(f"500k text comparison: {i:,}",flush=True)
    if mismatched:
        raise ValueError(f"Local/source content mismatches: {mismatched[:10]}")
    features,full_bg = np.asarray(features),np.asarray(full_bg)
    B = len(rows)
    rng = np.random.default_rng(SEED)
    # Cluster bootstrap: resample the 4096 blocks, never treat their 6 rows as iid.
    weights = rng.multinomial(B,np.full(B,1/B),size=5000).astype(np.float32)/B
    theme = []
    for col,name in enumerate(FEATURES[3:],3):
        by_block = control[:,col].reshape(B,BLOCK_SIZE).mean(axis=1)
        draws = weights@by_block
        delta = float(features[:,col].mean()-control[:,col].mean())
        # Bonferroni family: 7 indicators x whole/background, familywise alpha=0.05.
        alpha = .05/(2*len(LEXICAL_GROUPS))
        ci = np.quantile(features[:,col].mean()-draws,[alpha/2,1-alpha/2]).tolist()
        bg_mask = control_bg.reshape(B,BLOCK_SIZE)
        numer = (control[:,col]*control_bg).reshape(B,BLOCK_SIZE).sum(axis=1)
        denom = bg_mask.sum(axis=1)
        bgdraws = (weights@numer)/(weights@denom)
        bgdelta = float(features[full_bg,col].mean()-control[control_bg,col].mean())
        bgci = np.quantile(features[full_bg,col].mean()-bgdraws,[alpha/2,1-alpha/2]).tolist()
        theme.append(dict(group=name,keywords=sorted(LEXICAL_GROUPS[name]),
            full_share=float(features[:,col].mean()),original_estimate=float(control[:,col].mean()),
            difference=delta,simultaneous_ci95=ci,
            equivalent_within_2pp=ci[0]>-.02 and ci[1]<.02,
            background_difference=bgdelta,background_simultaneous_ci95=bgci,
            background_equivalent_within_2pp=bgci[0]>-.02 and bgci[1]<.02))
    structure = {}
    for col,name in enumerate(FEATURES[:3]):
        f = np.sort(features[:,col])
        c = control[:,col]
        points = np.unique(np.quantile(f,np.linspace(0,1,201)).astype(int))
        block_cdf = (c.reshape(B,BLOCK_SIZE,1) <= points).mean(axis=1)
        cdf = block_cdf.mean(axis=0)
        fullcdf = np.searchsorted(f,points,"right")/len(f)
        bootstrap_cdf = weights@block_cdf
        # Union bound across 3 feature bands, each simultaneous across the fixed grid.
        margin = float(np.quantile(np.max(abs(bootstrap_cdf-cdf),axis=1),1-.05/3))
        observed = float(max(abs(fullcdf-cdf)))
        structure[name] = dict(full_n=len(f),original_control_n=len(c),
            empirical_ks=ks_population(c,f),grid_cdf_distance=observed,
            simultaneous_grid_margin=margin,upper_cdf_distance=observed+margin,
            equivalent_within_3pp_on_grid=observed+margin < .03,
            full_quantiles={str(q):float(np.quantile(f,q)) for q in (.1,.5,.9,.95,.99)},
            original_quantiles={str(q):float(np.quantile(c,q)) for q in (.1,.5,.9,.95,.99)},
            cdf=[[float(x),float(a),float(b)] for x,a,b in zip(points,fullcdf,cdf)])
    compact_source = {k:v for k,v in source.items() if k != "ranges"}
    result = dict(schema_version=1,source_url=URL,sources=SOURCES,
        source_census=compact_source,practical_tolerances=TOLERANCES,
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        control_docs=len(ordered),control_blocks=B,control_ids_sha256=id_hash(control_ids),
        control_data_sha256=fingerprint([control_hashes[k] for k in sorted(control_hashes)]),
        source_copy_check=dict(overlapping_documents=matched,mismatches=mismatched),
        structure=structure,thematic_proxies=theme,
        bootstrap=dict(seed=SEED,repeats=5000,unit="6 adjacent source documents",
            topic_adjustment="Bonferroni over 14 whole/background indicators, 95% familywise intervals",
            structure_adjustment="3 simultaneous bands over 201 full-quantile grid points",
            finite_population_fraction=B/(SOURCES["original_docs"]//BLOCK_SIZE)),
        conclusion_scope="Document features under stated equivalence margins; not retrieval difficulty "
                         "or equivalence of every possible semantic domain.")
    write_json(output,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["census","texts"])
    parser.add_argument("--full",type=Path,default=REPO/"storage/full_500k_v1")
    parser.add_argument("--offsets",type=Path,default=REPO/"storage/analysis/corpus_audit/raw/trec-tot-2025-offsets.jsonl.gz")
    parser.add_argument("--census",type=Path,default=RAW/"census.json")
    parser.add_argument("--output",type=Path,default=DATA/"full_corpus_validation.json")
    parser.add_argument("--workers",type=int,default=20)
    args=parser.parse_args()
    if args.phase=="census":
        result=census(args.offsets,args.full,args.census)
        print(json.dumps({k:v for k,v in result.items() if k not in ("ranges","compressed_record_bytes")},indent=2))
    else:
        result=compare(args.full,args.census,args.output,args.workers)
        print(json.dumps(dict(control_docs=result["control_docs"],copy_check=result["source_copy_check"],
             topics=[(r["group"],r["equivalent_within_2pp"]) for r in result["thematic_proxies"]],
             structure=[(k,v["upper_cdf_distance"]) for k,v in result["structure"].items()]),indent=2))


if __name__=="__main__":
    main()
