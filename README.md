# Meaning-First Simplification — Code & Data Release

Code and data accompanying the AAAI-27 paper
*Validate, Diagnose, Distill: Meaning-First Evaluation of LLM Text
Simplification for Accessible Psychosocial Counselling*
by Eric Rudolph, Philipp Steigerwald and Jens Albrecht
(Technische Hochschule Nürnberg Georg Simon Ohm).

The supplement with further analyses is in
[`paper/supplement.pdf`](paper/supplement.pdf). The student adapters
are on Hugging Face under
[th-nuernberg](https://huggingface.co/th-nuernberg).

## Layout

| Path | Contents |
|---|---|
| `src/` | Pipeline library: critics (tool / rule / faithfulness gate), coverage instrument, refine loop, judges, metrics |
| `scripts/` | Numbered pipeline and evaluation scripts (validation, swap audit, loop, judge v2, distillation, human-study export/analysis) |
| `prompts/` | The German 16-rule (simple) and 24-rule (intermediate) simplification prompts — release rewording, see `prompts/README.md` |
| `app_prompts/` | Production-app variants of the same prompts |
| `cluster/` | SLURM job scripts for student training, quantisation, and pruning |
| `data/` | Calibrated critic thresholds, split definitions and seeds, the 12 expert reference translations, feature provenance |
| `data/human_ratings/` | Anonymised rater-level judgements behind the reported analyses, see below |
| `paper/` | The supplement to the paper |
| `outputs/scores/` | Aggregated human judgements per candidate, judge–human correlations, pointwise/pairwise comparison, position-bias audits |
| `outputs/safety/` | Safety-statement labels and three-way verdicts (translated splits; NATIVE-50 entries withheld, available on request) |
| `outputs/refine/` | Duel records (judge v1 three-pass majority, judge v2 meaning-first) and unrepaired student outputs underlying the reported comparisons |
| `outputs/provenance_map.json` | Benchmark item provenance |

## Setup

```
poetry install
cp .env.example .env   # add keys for an OpenAI-compatible endpoint
```

Random seed 42 governs split construction and per-item duel
presentation order. Judge calls run at temperature 0.0 under the
three-pass majority protocol described in the supplement.

## Notes on withheld material

- **Prompts.** The released prompts are a functionally equivalent
  rewording of the prompts used in the experiments: rule order,
  structure, and example formats are identical, but all rule
  formulations and worked examples are self-authored. The underlying
  norm text (DIN ISO 24495-1) is copyright-protected and cannot be
  redistributed.
- **Source corpora.** Benchmark texts derive from public research
  datasets via machine translation; redistribution follows the source
  licences. The scripts in this release allow reconstruction from the
  original datasets. NATIVE-50 stems from project-internal simulated
  counselling and is available on request under a research agreement;
  NATIVE-50-derived records (including safety entries) are therefore
  withheld here.
## Rater-level judgements

`data/human_ratings/` holds the human judgements behind the analyses
that the paper reports. Rater names are replaced by ids (`R1`, `R2`,
...), and the ids are assigned per file, so a rater cannot be followed
across files. The files contain no free-text notes, no timestamps and
no source or candidate texts. Item ids match `data/splits.json`.

| File | Contents |
|---|---|
| `study1_rankings.csv` | Judge validation: 1,465 bucket-and-rank judgements by four raters |
| `studyA_pairwise.csv` | Blind duel, the loop against the 24B first drafts |
| `studyB_pairwise.csv` | Blind duel, the loop against the rewrite control |
| `studyC_pairwise.csv` | Blind duel, the loop against Medium (the two raters reported in the paper) |
| `studyD_pairwise.csv` | Blind duel, the Ministral-3-3B student against Medium |
| `verdict_audit.csv` | Audit of 208 judge-v2 meaning verdicts by four annotators, with 8 controls |
| `extraction_audit_messages.csv` | Audit of 324 extracted core messages by three annotators, with 4 controls |
| `extraction_audit_completeness.csv` | Completeness check of the extraction on 55 texts by two annotators |

Rows with `is_control = 1` are attention controls and are not part of
the reported counts. Labels are the German labels shown to the raters
(`enthalten` = contained, `abgeschwaecht` = weakened, `fehlt` =
missing, `kernbotschaft` = core message, `nebensache` = side remark,
`nicht_im_text` = not in the text, `nichts_fehlt` = nothing missing).
