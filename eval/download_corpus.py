"""
eval/download_corpus.py — Download and verify the public evaluation corpus from eval/corpus_manifest.json.

Usage:
    python -m eval.download_corpus
"""

import hashlib
import json
from pathlib import Path
import shutil

import requests
from loguru import logger

EVAL_DIR = Path(__file__).parent
MANIFEST_PATH = EVAL_DIR / "corpus_manifest.json"
CORPUS_DIR = EVAL_DIR / "corpus"


def download_corpus(
    manifest_path: Path = MANIFEST_PATH,
    output_dir: Path = CORPUS_DIR,
    force: bool = False,
) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for doc in manifest["documents"]:
        filename = doc["filename"]
        dest = output_dir / filename
        url = doc["url"]

        if dest.exists() and not force:
            results.append({"id": doc["id"], "filename": filename, "status": "cached", "bytes": dest.stat().st_size})
            continue

        if url.startswith("local://"):
            src_rel = url.replace("local://", "")
            src_path = EVAL_DIR.parent / src_rel
            if src_path.exists():
                shutil.copy2(src_path, dest)
                results.append({"id": doc["id"], "filename": filename, "status": "copied", "bytes": dest.stat().st_size})
            else:
                results.append({"id": doc["id"], "filename": filename, "status": "missing_local"})
            continue

        try:
            logger.info(f"Downloading {doc['id']} from {url}...")
            resp = requests.get(url, timeout=30, headers={"User-Agent": "TraceRAG-Eval/1.0"})
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            sha256 = hashlib.sha256(resp.content).hexdigest()[:12]
            results.append(
                {
                    "id": doc["id"],
                    "filename": filename,
                    "status": "downloaded",
                    "bytes": len(resp.content),
                    "sha256_prefix": sha256,
                }
            )
        except Exception as exc:
            logger.error(f"Failed to download {doc['id']}: {exc}")
            results.append({"id": doc["id"], "filename": filename, "status": "failed", "error": str(exc)})

    return {"corpus_dir": str(output_dir), "files": results}


if __name__ == "__main__":
    summary = download_corpus()
    print(json.dumps(summary, indent=2))
