# C2GES: Reproducibility Package

Reproducibility package for the paper (working title):

> **C2GES: Causal-Role-Conditioned Evidence Sentence Selection for NERC Reliability Reports**

This repository contains the complete benchmark dataset, the original Executor run artifacts backing the manuscript's tables, the supplement evidence, the analysis code that verifies the manuscript numbers against that evidence, the executed learned/LLM baseline runs, and the corpus manifest plus download script for the 40 public NERC source documents.

**As of v0.2.0, no material artifact remains missing** — the dataset workspace, the Executor artifacts, and the learned/LLM baseline runs previously listed as pending have all been added (see `MISSING_ARTIFACTS.md` for the resolution record).

## Contents map

| Path | What it is |
|---|---|
| `dataset/agent_audit_40doc/` | **The benchmark dataset**: 40 processed NERC documents (`nerc_*.json`, 2,940 sentences), 200 role-conditioned questions, 608 candidate evidence sentence IDs, plus `manifest.json`. Labels are agent-rewritten and agent-verified candidates, not human gold |
| `supplement/c2ges_role_selective_graph/` | **The original Executor run artifacts** (7 files): `summary.json`, `details.jsonl` (2,400 rows = 12 conditions x 200 questions), `cv_protocol.json` (document-level 5-fold selection record), `heldout_predictions.jsonl`, `metadata.json`, `results.json`, `diagnostic_role_masked_details.jsonl`. Independently verified against the manuscript: **108/108 checks pass**, including all Table 3 means/stds, all Table 4 CIs and p-values, the fixed-legacy condition, and the qualitative case studies |
| `supplement/bm25_k_sensitivity/` | Independently seeded verification run: `summary.json` (K=3 run over seven conditions, plus the full K in {1,3,5} sensitivity grid), `metadata.json`, and `derived_tables.{json,md}` produced by the verification script |
| `baseline_runs/` | **Executed learned/LLM baseline runs** (2026-07-20): `bge_reranker/`, `crossencoder/`, `llm_zeroshot_deepseek/`, each with `summary.json` + `details.jsonl`, plus `RESULTS_SUMMARY.md` with the full analysis |
| `pipeline/verification_pilot/scripts/` | The validated pilot scripts (`build_pilot_dataset.py`, `run_baselines.py`, `run_c2ges.py`) required by `code/main.py` |
| `pipeline/three-pack/config.yaml` | The pipeline configuration used by the validated pilot scripts |
| `code/main.py` | Full experiment driver (all conditions, ablations, CV protocol, bootstrap statistics) |
| `code/analyze_supplement_evidence.py` | Recomputes the derived tables from `supplement/bm25_k_sensitivity/summary.json` and cross-checks them against the manuscript's reported numbers |
| `code/prepared_baselines/` | The baseline harness (cross-encoder reranker, BGE reranker, LLM zero-shot) with a shared harness (`common.py`) — the same scripts that produced `baseline_runs/` |
| `code/requirements.txt` | Python dependencies |
| `corpus_manifest/` | `c2ges_nerc_report_manifest.{csv,json}` mapping every doc_id to its official public NERC URL (with checksums), and `download_c2ges_nerc_reports.py` to fetch all 40 source PDFs |
| `MISSING_ARTIFACTS.md` | Historical request list for the original-machine artifacts, now annotated as resolved |

## Learned and LLM baseline results (v0.2.0)

Three protocol-matched baselines were executed on the full benchmark (200 questions, K=3, same metrics, document-cluster bootstrap with 10,000 samples, paired per-question against the Executor run). All 200 questions returned valid predictions in every run. Evidence F1, with paired difference vs. the full C2GES reranker (negative favors C2GES):

| Method | Evidence F1 | Diff vs. C2GES full [95% CI] | p | Reading |
|---|---|---|---|---|
| BGE reranker (BAAI/bge-reranker-base) | 0.2604 | -0.0379 [-0.0739, -0.0010] | 0.0448 | C2GES ahead, borderline significant |
| Cross-encoder (ms-marco-MiniLM-L-6-v2) | 0.2787 | -0.0196 [-0.0539, +0.0140] | 0.246 | C2GES ahead in point estimate, **not statistically significant** |
| Full C2GES reranker | 0.2983 | — | — | strongest tested method in the transparent/CPU-deployable class |
| LLM zero-shot (deepseek-chat, temp. 0) | **0.5887** | +0.2905 [+0.2533, +0.3255] | <0.001 | **LLM decisively ahead — roughly 2x C2GES** |

The honest reading, as reported in the manuscript:

- **Within the transparent, deterministic, CPU-deployable reranker class**, C2GES remains the best tested option. Both neural rerankers land between BM25 (0.2273) and C2GES (0.2983) and beat the lexical/semantic query baselines significantly; no significant C2GES advantage over the cross-encoder is claimed.
- **Zero-shot LLM selection roughly doubles evidence F1** and is reported as a genuine upper reference. Cost/latency of the LLM run: 200 API calls, ~8.5 minutes wall clock, roughly US$0.2–0.3 for the full benchmark — versus zero marginal cost, offline CPU operation, and per-term auditable score decomposition for C2GES. The tradeoff (determinism, auditability, offline/CPU deployment vs. API dependence, per-call cost, no score decomposition) is quantified in the manuscript.
- **Label-provenance caveat**: the benchmark labels are LLM-agent-generated and LLM-agent-verified, so part of the LLM baseline's advantage may reflect LLM–LLM agreement rather than pure task superiority. The pre-announced human-gold subset study remains the arbiter. Conversely, the 0.59 LLM score shows that the labels are learnable and the benchmark discriminates across a 0.05–0.59 range without saturation.

See `baseline_runs/RESULTS_SUMMARY.md` for the complete analysis, per-baseline confidence intervals, and protocol notes.

## In-package evidence

`supplement/c2ges_role_selective_graph/` contains the original Executor run artifacts. An independent recomputation from `details.jsonl` verified all **108/108** manuscript-versus-artifact checks: the Table 3 rows (including the five weak baselines), the headline full-C2GES 0.2983 aggregate, all Table 4 paired CIs and p-values (including no-graph +0.0060 [0.0014, 0.0119] p=0.0254 and fixed-legacy +0.0403), the BM25 headline comparison, the Section 7 qualitative cases, and the `cv_protocol.json` fold-selection record (5 folds by `sha256(doc_id) mod 5`, 7-candidate grid, selected weights w=(0.52, 0.40, 0.08), role-gated-chain family).

`supplement/bm25_k_sensitivity/summary.json` is an independently seeded verification run (seed 20260626) covering seven conditions at K=3, the full K in {1,3,5} sensitivity table, 10,000-sample paired bootstrap comparisons for all nine baseline pairings, and role-stratified metrics. Running the verification script cross-checks these against the manuscript (105 of 109 exactly; the 4 non-matching checks are seed-level bootstrap CI endpoints, reproduced to within 0.002 and now exactly evidenced by the Executor artifact above):

```bash
cd code
python analyze_supplement_evidence.py
```

## Reproducing the baselines

The dataset is included, so the baseline harness runs directly. Arrange a workspace directory containing `verification_pilot/agent_audit_40doc` (i.e., `dataset/agent_audit_40doc` copied or symlinked to `<workspace>/verification_pilot/agent_audit_40doc`, matching the layout under `pipeline/`), then:

```bash
cd code/prepared_baselines
python run_crossencoder_baseline.py --workspace <workspace> --out-dir out/crossencoder --reference-details ../../supplement/c2ges_role_selective_graph/details.jsonl
python run_bge_reranker.py          --workspace <workspace> --out-dir out/bge          --reference-details ../../supplement/c2ges_role_selective_graph/details.jsonl
python run_llm_zeroshot_baseline.py --model <model> --base-url <url> --api-key-env <VAR> --workspace <workspace> --out-dir out/llm_zeroshot --reference-details ../../supplement/c2ges_role_selective_graph/details.jsonl
```

CPU is sufficient for the first two; the third needs only an OpenAI-compatible endpoint (the API key is read from an environment variable and never written to any output). `code/main.py` (the full experiment driver) additionally uses the validated pilot scripts and config now included under `pipeline/`.

## Fetching the 40 NERC source documents

The corpus consists of public NERC reliability, disturbance, and lessons-learned materials. The raw PDFs are not redistributed here; the manifest maps each `doc_id` to its official NERC URL. To fetch them:

```bash
cd corpus_manifest
python download_c2ges_nerc_reports.py
```

The manifest CSV/JSON records, per document, the doc_id, title, official source URL, and checksum, so a downloaded corpus can be verified against the one used in the paper.

## License

Code in this repository is released under the MIT License — see `LICENSE`. The NERC source documents referenced by the corpus manifest remain subject to NERC's own terms; they are public documents retrieved from official NERC URLs. The processed dataset under `dataset/` is derived from those public documents; its question and evidence annotations are agent-generated candidate labels provided for research reproducibility.
