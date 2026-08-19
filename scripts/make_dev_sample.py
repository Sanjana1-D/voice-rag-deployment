#!/usr/bin/env python3
"""
Generate a small SYNTHETIC sample matching the real ai4bharat/MSMARCO-XI
schema exactly (see dataset_schema.py), for developing and testing the rest
of the pipeline (chunking, indexing, retrieval, generation, guardrails)
without Hugging Face network access.

This is NOT real data. Every record is tagged
meta.model_name = "SYNTHETIC-DEV-SAMPLE-DO-NOT-USE-FOR-EVAL" and every
query_id is negative, specifically so it can never be silently mistaken
for the real dataset downstream (e.g. by a manifest diff or a benchmark
script that forgot to check source_note).

Run download_dataset.py + inspect_dataset.py against the real dataset
before finalizing any number that goes in the submission.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dataset_schema import SPLITS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"

# A handful of languages, matching real MSMARCO-XI codes, biased toward the
# ones the product doc calls out explicitly (Kannada appears in the UI mock).
DEV_LANGUAGES = {
    "kn": "kan_Knda",
    "hi": "hin_Deva",
    "ta": "tam_Taml",
    "ml": "mal_Mlym",
}

QUERY_TYPES = ["DESCRIPTION", "NUMERIC", "ENTITY", "PERSON", "LOCATION"]

TOPICS = [
    ("What is the capital of India?", "The capital of India is New Delhi."),
    ("Who wrote the Indian constitution?", "The Indian constitution was drafted by a committee chaired by B. R. Ambedkar."),
    ("What causes monsoon rains in India?", "Monsoon rains are caused by seasonal reversal of winds driven by differential heating of land and sea."),
    ("How many states does India have?", "India has 28 states and 8 union territories."),
    ("What is the national animal of India?", "The national animal of India is the Bengal tiger."),
    ("When did India gain independence?", "India gained independence from British rule on 15 August 1947."),
    ("What is UPI in banking?", "UPI (Unified Payments Interface) is a real-time payment system in India."),
    ("What river is considered most sacred in India?", "The Ganges river is considered most sacred in India."),
    ("What is the currency of India?", "The currency of India is the Indian Rupee."),
    ("Who is known as the father of the Indian nation?", "Mahatma Gandhi is known as the father of the Indian nation."),
]

TRANSLATIONS = {
    "kn": {
        "What is the capital of India?": "ಭಾರತದ ರಾಜಧಾನಿ ಯಾವುದು?",
        "The capital of India is New Delhi.": "ಭಾರತ ದೇಶದ ರಾಜಧಾನಿ ನವದೆಹಲಿ.",
    },
    "hi": {
        "What is the capital of India?": "भारत की राजधानी क्या है?",
        "The capital of India is New Delhi.": "भारत की राजधानी नई दिल्ली है।",
    },
}


def make_record(qid: int, lang_code: str, target_lang: str, rng: random.Random) -> dict:
    q_en, a_en = rng.choice(TOPICS)
    q_translated = TRANSLATIONS.get(lang_code, {}).get(q_en, f"[{lang_code}] {q_en}")
    a_translated = TRANSLATIONS.get(lang_code, {}).get(a_en, f"[{lang_code}] {a_en}")

    num_passages = rng.randint(3, 8)
    english_passages = []
    is_selected = []
    for i in range(num_passages):
        if i == 0:
            english_passages.append(a_en + " " + rng.choice(TOPICS)[1])
            is_selected.append(1)
        else:
            distractor = rng.choice(TOPICS)[1]
            english_passages.append(distractor)
            is_selected.append(0)
    translated_passages = [f"[{lang_code}] {p}" for p in english_passages]

    return {
        "source_lang": "eng_Latn",
        "target_lang": target_lang,
        "meta": {
            "model_name": "SYNTHETIC-DEV-SAMPLE-DO-NOT-USE-FOR-EVAL",
            "temperature": 0.0,
            "max_tokens": 4096,
            "top_p": 1.0,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
        },
        "query": q_translated,
        "Answer": a_translated,
        "query_id": -qid,  # negative id => structurally can't collide with a real query_id
        "query_type": rng.choice(QUERY_TYPES),
        "passages": {
            "is_selected": is_selected,
            "English_passages": english_passages,
            "Translated_passages": translated_passages,
        },
        "Eng_Query": q_en,
        "Eng_Answer": a_en,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-per-split", type=int, default=40)
    parser.add_argument("--languages", nargs="+", default=list(DEV_LANGUAGES.keys()), choices=list(DEV_LANGUAGES.keys()))
    parser.add_argument("--out-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    qid = 1
    for lang in args.languages:
        target_lang = DEV_LANGUAGES[lang]
        lang_dir = args.out_dir / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            out_file = lang_dir / f"{split}.jsonl"
            with out_file.open("w", encoding="utf-8") as f:
                for _ in range(args.rows_per_split):
                    record = make_record(qid, lang, target_lang, rng)
                    qid += 1
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[dev-sample] wrote {args.rows_per_split} synthetic rows -> {out_file}")

    readme = args.out_dir / "README_SYNTHETIC.md"
    readme.write_text(
        "# SYNTHETIC data\n\n"
        "Everything under data/raw/ was generated by scripts/make_dev_sample.py for "
        "offline pipeline development. It is NOT the real ai4bharat/MSMARCO-XI dataset. "
        "Delete this directory's contents and run scripts/download_dataset.py somewhere "
        "with Hugging Face access before computing any number for the submission.\n",
        encoding="utf-8",
    )
    print(f"[dev-sample] wrote {readme}")
    print("[dev-sample] next: python scripts/inspect_dataset.py --source-note synthetic_dev_sample")


if __name__ == "__main__":
    main()
