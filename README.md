# C2GES: Reproducibility Package

Reproducibility package for the paper (working title):

> **C2GES: Causal-Role-Conditioned Evidence Sentence Selection for NERC Reliability Reports**

This repository contains the supplement evidence backing the manuscript's tables, the analysis code that verifies the manuscript numbers against that evidence, the prepared (ready-to-run) stronger baselines, and the corpus manifest plus download script for the 40 public NERC source documents.

## Contents map

| Path | What it is |
|---|---|
| `supplement/bm25_k_sensitivity/` | The main in-package evidence: `summary.json` (K=3 run over seven conditions, plus the full K in {1,3,5} sensitivity grid), `metadata.json` (run provenance), and `derived_tables.{json,md}` produced by the verification script |
| `code/main.py` | Full experiment driver (all conditions, ablations, CV protocol, bootstrap statistics); requires the original dataset workspace — see `MISSING_ARTIFACTS.md` |
| `code/analyze_supplement_evidence.py` | Recomputes the derived tables from `supplement/bm25_k_sensitivity/summary.json` and cross-checks them against the manuscript's reported numbers |
| `code/prepared_baselines/` | Prepared stronger baselines (cross-encoder reranker, BGE reranker, LLM zero-shot) with a shared harness (`common.py`) and their own README |
| `code/requirements.txt` | Python dependencies |
| `corpus_manifest/` | `c2ges_nerc_report_manifest.{csv,json}` mapping every doc_id to its official public NERC URL (with checksums), and `download_c2ges_nerc_reports.py` to fetch all 40 source PDFs |
| `MISSING_ARTIFACTS.md` | Exact list of dataset-workspace artifacts pending from the original experiment machine, what each unlocks, and where to drop them |

## In-package evidence

`supplement/bm25_k_sensitivity/summary.json` is an independently seeded verification run (seed 20260626) covering:

- Seven conditions at K=3: TF-IDF query, BM25 query, SBERT query, full C2GES, and the query-only / no-role / no-graph ablations, each with mean and std for F1, precision, recall, and ROUGE-L;
- The full K in {1,3,5} sensitivity table;
- 10,000-sample paired bootstrap comparisons for all nine baseline pairings;
- Role-stratified metrics (per-role full metrics, per-role BM25/no-role comparisons, role-wise graph-gate deltas).

Running the verification script cross-checks these against the manuscript: **105 of 109 manuscript numbers are evidenced exactly** (the 4 non-matching checks are seed-level bootstrap CI endpoints, reproduced to within 0.002):

```bash
cd code
python analyze_supplement_evidence.py
```

This regenerates `supplement/bm25_k_sensitivity/derived_tables.{json,md}`.

## Fetching the 40 NERC source documents

The corpus consists of public NERC reliability, disturbance, and lessons-learned materials. The raw PDFs are not redistributed here; the manifest maps each `doc_id` to its official NERC URL. To fetch them:

```bash
cd corpus_manifest
python download_c2ges_nerc_reports.py
```

The manifest CSV/JSON records, per document, the doc_id, title, official source URL, and checksum, so a downloaded corpus can be verified against the one used in the paper.

## Prepared baselines (pending the dataset workspace)

`code/prepared_baselines/` contains three ready-to-run stronger baselines (cross-encoder, BGE reranker, LLM zero-shot; CPU is sufficient for the first two, the third needs only an OpenAI-compatible endpoint). They require the benchmark dataset workspace (`verification_pilot/agent_audit_40doc/`: 40 docs, 200 role-conditioned questions, 608 evidence sentence IDs), which is pending from the original experiment machine and will be added in a subsequent release — see `MISSING_ARTIFACTS.md` for the exact artifact list, drop-in locations, and the run order once the files land. Once present:

```bash
cd code/prepared_baselines
python run_crossencoder_baseline.py --workspace <workspace> --out-dir out/crossencoder
python run_bge_reranker.py          --workspace <workspace> --out-dir out/bge
python run_llm_zeroshot_baseline.py --model <model> --base-url <url> --api-key-env <VAR> --workspace <workspace> --out-dir out/llm_zeroshot
```

`code/main.py` (the full experiment driver) additionally needs the validated pilot scripts and config listed in `MISSING_ARTIFACTS.md` section 2.

## License

Code in this repository is released under the MIT License — see `LICENSE`. The NERC source documents referenced by the corpus manifest remain subject to NERC's own terms; they are public documents retrieved from official NERC URLs.
