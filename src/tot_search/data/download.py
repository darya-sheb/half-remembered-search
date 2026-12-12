import hashlib
import json
import subprocess
from pathlib import Path
from time import perf_counter

FILES = {
    "dev3-2025-queries.jsonl": (15356599, "259c11645694a3c5230b66c7852d4d80"),
    "dev3-2025-qrel.txt": (15356599, "48ab0d24a5946861546e54064238477f"),
    "test-2025-queries.jsonl": (15869078, "374cdc9142240f8bc9e4b071c35713f8"),
    "test-2025-qrel.txt": (19371398, "cb5bae89d677a65d186e8d5e2f0aa7bc"),
    "trec-tot-2025-offsets.jsonl.gz": (15356599, "00678e3155d962bb244e034e6401b79b"),
    "trec-tot-2025-corpus.jsonl.gz": (15356599, "a2c82398aa86df6a68c8706b9b462bf2"),
}


def download(raw):
    raw = Path(raw)
    raw.mkdir(parents=True, exist_ok=True)
    times = {}
    for name, (record, digest) in FILES.items():
        path = raw / name
        tmp = raw / (name + ".part")
        if not path.exists():
            url = f"https://zenodo.org/records/{record}/files/{name}"
            start = perf_counter()
            subprocess.run(["curl", "-fL", "--retry", "4", "-C", "-", "-o", tmp, url], check=True)
            times[name] = perf_counter() - start
        source = path if path.exists() else tmp
        with source.open("rb") as file:
            if hashlib.file_digest(file, "md5").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {source}")
        if source == tmp:
            tmp.replace(path)
    if times:
        (raw / "download.json").write_text(json.dumps(times, indent=2) + "\n")
    return times
