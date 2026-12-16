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
    final = commands.add_parser("final", help="Build and run the selected weighted hybrid")
    actions = final.add_subparsers(dest="action", required=True)
    for action in ("build", "search", "evaluate"):
        command = actions.add_parser(action)
        command.add_argument("root", type=Path)
        command.add_argument("--artifacts", type=Path, help="PCA files (default: ROOT/vector_storage/lead)")
        if action == "build":
            command.add_argument("--encode-lead", action="store_true", help="Encode lead if rows are missing")
        elif action == "search":
            command.add_argument("query")
            command.add_argument("-k", type=int, default=10, choices=range(1, 101), metavar="1..100")
        else:
            command.add_argument("output", type=Path)
            command.add_argument("--split", choices=["dev3", "test"], default="test")
            command.add_argument("--system", choices=["bm25", "hybrid"], default="hybrid")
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
        case "final":
            from tot_search import final

            artifacts = args.artifacts or root / "vector_storage/lead"
            if args.action == "build":
                result = final.build(root, artifacts, args.encode_lead)
            elif args.action == "search":
                result = final.search(root, artifacts, args.query, args.k)
            else:
                result = final.evaluate(root, artifacts, args.output, args.split, args.system)
    print(json.dumps(result, indent=2, ensure_ascii=False))
