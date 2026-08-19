# Dataset Schema — ai4bharat/MSMARCO-XI

Source: https://huggingface.co/datasets/ai4bharat/MSMARCO-XI (dataset card,
checked 2026-08-14). This satisfies Section 3.1's requirement to inspect the
exact schema before finalizing implementation — see caveat at the bottom
about what still needs to be re-verified against the real download.

## Shape

- **Not** one multilingual table — one **config per target language**.
  Load with `load_dataset("ai4bharat/MSMARCO-XI", "<lang>", split="train")`.
- 14 language configs: `as bn gu hi kn ml mr ne or pa sa ta te ur`
  (Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Nepali,
  Odia, Punjabi, Sanskrit, Tamil, Telugu, Urdu).
- 2 splits per config: `train`, `validation`.
- Totals across all configs: **11,451,314 rows / 55.6 GB** (train ≈10.1M,
  validation ≈1.37M, per the default-config view on the card).

## Record fields (exact)

| Field | Type | Notes |
|---|---|---|
| `source_lang` | str | e.g. `"eng_Latn"` — always English source |
| `target_lang` | str | e.g. `"kan_Knda"`, `"hin_Deva"` — BCP-47-ish script tag |
| `meta` | dict | translation-model metadata: `model_name`, `temperature`, `max_tokens`, `top_p`, `frequency_penalty`, `presence_penalty` |
| `query` | str | translated query (this is the voice-query text to match against) |
| `Answer` | str | translated answer |
| `query_id` | int | unique per query |
| `query_type` | str | e.g. `DESCRIPTION`, `NUMERIC`, `ENTITY`, `PERSON`, `LOCATION` |
| `passages` | dict | see below |
| `Eng_Query` | str | original English query |
| `Eng_Answer` | str | original English answer |

`passages` is itself a dict of three parallel lists (same length):

| Field | Type | Notes |
|---|---|---|
| `is_selected` | list[int] | 1 = judged relevant to the query, 0 = not. **This is the relevance label** for Recall@K/MRR@K (Section 12.1). |
| `English_passages` | list[str] | original English candidate passages |
| `Translated_passages` | list[str] | passages translated into `target_lang` |

## Implications for our pipeline

- **Indexing corpus**: we should index `Translated_passages` (the language
  the voice query will be in) with `English_passages` kept as metadata for
  traceability/debugging, not as the retrieval text itself.
- **Relevance evaluation**: `is_selected` gives us ground truth for Recall@K
  and MRR@K without needing separate qrels — one query can have zero or one
  (typically) selected passage; the inspector reports how often
  `zero_selected_count` occurs per file, which matters for eval-set design.
- **Language distribution isn't a single column** — it's implicit in which
  config file a row came from (`target_lang` is constant within a
  language's files, modulo any Sanskrit/edge cases — verify this holds on
  the real download).
- **query_id is not necessarily unique across languages** — the same
  original MS MARCO query gets a query_id per translation. Chunk metadata
  (Section 6.5) should key on `(language, query_id)` or use passage content
  hashing, not `query_id` alone, when deduplicating across the full corpus.

## Still to verify against the real download (not knowable from the card)

These require actually running `download_dataset.py` + `inspect_dataset.py`
somewhere with Hugging Face access — do this before Phase 2 chunking
decisions are finalized on the real corpus:

- Real language-distribution row counts per config (card gives totals, not
  a clean per-language breakdown for the `default` view).
- Actual duplicate-passage rate across the corpus.
- Actual empty-field / malformed-record rate.
- Real passage length distribution (p50/p90/p99) — this directly affects
  chunk-size choices in Section 6.
- Whether `zero_selected_count` (queries with no relevant passage marked)
  is common enough to need special handling in retrieval evaluation.
