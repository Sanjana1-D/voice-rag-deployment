#!/usr/bin/env python3
"""
Inspect downloaded MSMARCO-XI JSONL files and write a reproducible manifest.

Deliberately does NOT depend on `huggingface.co` or the `datasets` library —
it reads whatever JSONL files exist under data/raw/<lang>/<split>.jsonl
(written by download_dataset.py, or by make_dev_sample.py for local/sandbox
testing) and validates them against the schema in dataset_schema.py.

Per Section 3.1 of the spec, this script is how "exact schema, number of
records, language distribution ... must be inspected from the supplied
dataset before implementation is finalized" gets satisfied in practice —
run it against the real download to get real numbers; everything it prints
is measured from the files it's given, nothing is asserted from memory.

Output: data/manifests/dataset_manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dataset_schema import MSMarcoXIRecord, RecordIssue  # noqa: E402
from pydantic import ValidationError  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
MANIFEST_DIR = REPO_ROOT / "data" / "manifests"

LONG_PASSAGE_CHAR_THRESHOLD = 4000  # flagged as "unusually long" for review, not rejected


def discover_files(raw_dir: Path) -> list[tuple[str, str, Path]]:
    """Return (language, split, path) for every *.jsonl under raw_dir/<lang>/."""
    found = []
    for lang_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        for f in sorted(lang_dir.glob("*.jsonl")):
            split = f.stem
            found.append((lang_dir.name, split, f))
    return found


def passage_hash(passages: list[str]) -> str:
    joined = "\u241f".join(passages)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def inspect_file(lang: str, split: str, path: Path, seen_passage_hashes: dict[str, int]) -> dict:
    row_count = 0
    valid_count = 0
    issues: list[RecordIssue] = []
    query_types: Counter = Counter()
    passage_counts: list[int] = []
    passage_char_lengths: list[int] = []
    selected_per_query: list[int] = []
    sample_records: list[dict] = []
    query_ids_seen: set[int] = set()

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row_count += 1
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as e:
                issues.append(RecordIssue(query_id=None, line_number=line_no, issue_type="malformed", detail=f"invalid JSON: {e}"))
                continue

            try:
                record = MSMarcoXIRecord.model_validate(raw)
            except ValidationError as e:
                issues.append(
                    RecordIssue(
                        query_id=raw.get("query_id"),
                        line_number=line_no,
                        issue_type="malformed",
                        detail=str(e.errors()[0].get("msg", str(e)))[:300],
                    )
                )
                continue

            valid_count += 1
            query_types[record.query_type] += 1

            if record.query_id in query_ids_seen:
                issues.append(RecordIssue(query_id=record.query_id, line_number=line_no, issue_type="duplicate_passage", detail="duplicate query_id within file"))
            query_ids_seen.add(record.query_id)

            eng_passages = record.passages.English_passages
            passage_counts.append(len(eng_passages))
            selected_per_query.append(len(record.passages.selected_indices))

            if not eng_passages:
                issues.append(RecordIssue(query_id=record.query_id, line_number=line_no, issue_type="empty_passage", detail="zero passages for query"))

            for p in eng_passages:
                plen = len(p)
                passage_char_lengths.append(plen)
                if plen == 0:
                    issues.append(RecordIssue(query_id=record.query_id, line_number=line_no, issue_type="empty_passage", detail="empty passage string"))
                elif plen > LONG_PASSAGE_CHAR_THRESHOLD:
                    issues.append(RecordIssue(query_id=record.query_id, line_number=line_no, issue_type="unusually_long_passage", detail=f"{plen} chars"))

            phash = passage_hash(eng_passages)
            if phash in seen_passage_hashes:
                issues.append(
                    RecordIssue(
                        query_id=record.query_id,
                        line_number=line_no,
                        issue_type="duplicate_passage",
                        detail=f"identical passage set to query_id={seen_passage_hashes[phash]}",
                    )
                )
            else:
                seen_passage_hashes[phash] = record.query_id

            if len(sample_records) < 2:
                sample_records.append(
                    {
                        "query_id": record.query_id,
                        "query": record.query,
                        "query_type": record.query_type,
                        "target_lang": record.target_lang,
                        "num_passages": record.passages.num_passages,
                        "num_selected": len(record.passages.selected_indices),
                    }
                )

    def pct(data: list[int], p: float) -> float:
        if not data:
            return 0.0
        s = sorted(data)
        idx = min(len(s) - 1, int(round(p * (len(s) - 1))))
        return s[idx]

    return {
        "language": lang,
        "split": split,
        "path": str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path),
        "row_count": row_count,
        "valid_record_count": valid_count,
        "issue_count": len(issues),
        "query_type_distribution": dict(query_types),
        "passages_per_query": {
            "min": min(passage_counts) if passage_counts else 0,
            "max": max(passage_counts) if passage_counts else 0,
            "mean": round(statistics.mean(passage_counts), 2) if passage_counts else 0,
        },
        "selected_passages_per_query": {
            "min": min(selected_per_query) if selected_per_query else 0,
            "max": max(selected_per_query) if selected_per_query else 0,
            "mean": round(statistics.mean(selected_per_query), 2) if selected_per_query else 0,
            "zero_selected_count": sum(1 for x in selected_per_query if x == 0),
        },
        "passage_char_length": {
            "p50": pct(passage_char_lengths, 0.50),
            "p90": pct(passage_char_lengths, 0.90),
            "p99": pct(passage_char_lengths, 0.99),
            "max": max(passage_char_lengths) if passage_char_lengths else 0,
        },
        "issues_sample": [i.model_dump() for i in issues[:20]],
        "sample_records": sample_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=MANIFEST_DIR / "dataset_manifest.json")
    parser.add_argument("--source-note", default="real_download", choices=["real_download", "synthetic_dev_sample"],
                         help="Label the manifest so nobody mistakes a dev sample for real data.")
    args = parser.parse_args()

    files = discover_files(args.raw_dir)
    if not files:
        raise SystemExit(
            f"No JSONL files found under {args.raw_dir}. Run download_dataset.py "
            "(or, for sandbox/dev testing, make_dev_sample.py) first."
        )

    seen_passage_hashes: dict[str, int] = {}
    per_file_reports = [inspect_file(lang, split, path, seen_passage_hashes) for lang, split, path in files]

    total_rows = sum(r["row_count"] for r in per_file_reports)
    total_valid = sum(r["valid_record_count"] for r in per_file_reports)
    total_issues = sum(r["issue_count"] for r in per_file_reports)

    lang_distribution: dict[str, int] = defaultdict(int)
    for r in per_file_reports:
        lang_distribution[r["language"]] += r["row_count"]

    manifest = {
        "source_note": args.source_note,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema_reference": "https://huggingface.co/datasets/ai4bharat/MSMARCO-XI",
        "files_inspected": len(files),
        "total_rows": total_rows,
        "total_valid_records": total_valid,
        "total_issues": total_issues,
        "language_row_distribution": dict(lang_distribution),
        "relevance_label_field": "passages.is_selected (1 = judged relevant to query, 0 = not) — "
                                  "use as the positive-label source for Recall@K / MRR@K in Section 12.1",
        "per_file": per_file_reports,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[inspect] files inspected : {len(files)}")
    print(f"[inspect] total rows      : {total_rows}")
    print(f"[inspect] valid records   : {total_valid}")
    print(f"[inspect] issues found    : {total_issues}")
    print(f"[inspect] language dist.  : {dict(lang_distribution)}")
    print(f"[inspect] manifest -> {args.out}")
    if args.source_note == "synthetic_dev_sample":
        print("[inspect] NOTE: source_note=synthetic_dev_sample — these numbers describe the "
              "generated dev sample, NOT the real MSMARCO-XI dataset. Re-run against a real "
              "download before trusting any figure in this manifest for the submission.")


if __name__ == "__main__":
    main()
