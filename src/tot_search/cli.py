import argparse
import json
from contextlib import closing
from pathlib import Path

from tot_search.contracts import Variant
from tot_search.data.download import download
from tot_search.data.sampling import pilot, prepare, validate
from tot_search.evaluation.runner import run
from tot_search.retrieval.bm25 import BM25, build


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("download").add_argument("root", type=Path)
    full = commands.add_parser("prepare")
    full.add_argument("raw", type=Path)
    full.add_argument("root", type=Path)
    full.add_argument("--seed", type=int, default=42)
    small = commands.add_parser("pilot")
    small.add_argument("full", type=Path)
    small.add_argument("root", type=Path)
    small.add_argument("--size", type=int, default=10_000)
    for name in ("validate", "build", "search", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("root", type=Path)
        if name in ("search", "evaluate"):
            command.add_argument("--max-df", type=float, default=1.0)
        if name == "search":
            command.add_argument("query")
            command.add_argument("-k", type=int, default=10)
        if name == "evaluate":
            command.add_argument("output", type=Path)
            command.add_argument("--split", choices=["dev3", "test"], default="dev3")
    args = parser.parse_args()
    root = args.root
    match args.cmd:
        case "download":
            result = download(root)
        case "prepare":
            result = prepare(args.raw, root, seed=args.seed)
        case "pilot":
            result = pilot(args.full, root, args.size)
        case "validate":
            result = validate(root)
        case "build":
            result = build(root)
        case "evaluate":
            index = json.loads((root / "database/bm25.json").read_text())
            config = dict(source="bm25", index=index, threads=1, device="cpu", cache=False, max_df=args.max_df)
            with closing(BM25(root, args.max_df)) as engine:
                result = run(root, engine.retrieve, args.output, args.split, config)
        case "search":
            with closing(BM25(root, args.max_df)) as engine:
                hits = engine.retrieve(Variant("raw", "raw", args.query), args.k)
                result = [dict(rank=h.rank, doc_id=h.doc_id, score=h.score, title=title, url=url)
                          for h in hits for title, url in [engine.page(h.doc_id)]]
    print(json.dumps(result, indent=2, ensure_ascii=False))
