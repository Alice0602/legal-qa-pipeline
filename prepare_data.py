#!/usr/bin/env python3
import argparse
import shutil
import zipfile
from pathlib import Path

FILES = [
    "audit_report.json", "context_chunks.jsonl", "duplicate_contexts.jsonl",
    "duplicate_questions.jsonl", "invalid_contexts.jsonl", "public_clean.jsonl",
    "question_conflicts.jsonl", "README.md", "train_clean.jsonl",
]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.zip) as z:
        names = set(z.namelist())
        for name in FILES:
            src = f"processed_legal_qa/{name}"
            dst = a.output / name
            if dst.exists() and not a.force:
                print(f"SKIP {dst}")
                continue
            if src not in names:
                raise FileNotFoundError(src)
            with z.open(src) as fi, dst.open("wb") as fo:
                shutil.copyfileobj(fi, fo, 16 * 1024 * 1024)
            print(f"OK   {dst}")

if __name__ == "__main__":
    main()

