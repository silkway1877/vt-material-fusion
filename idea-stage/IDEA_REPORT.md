# IDEA_REPORT.md — idea provenance (retrospective)

## Provenance (read this first)

This report is a **retrospective reconstruction** written on 2026-12-20 from
materials that genuinely exist in the project: `research/novelty-check.md`
(dated 2026-12-15), `research/experiment-plan.md` (2026-12-15), and the final
manuscript. It was **not** produced by an automated `/idea-discovery` run at the
time, and it does not claim that the full pipeline (research-lit / idea-creator
/ research-review) was executed. Where the original notes say a phase was
pending, that status is preserved below.

## Selected direction
Question: does a visual--tactile classifier that tolerates tactile noise actually
use touch, and does the answer depend on the tactile representation and the
evaluation split?

Dataset: LMT-108 (108 known surfaces, Flash images + FSR2 friction records),
official train/test partitions, ordinal within-identity pairing.

## How the idea was reached (from the real 2026-12-15 notes)
- `novelty-check.md` surveyed candidate mechanisms: gated multimodal units
  (Arevalo et al.), adaptive visual--tactile fusion, TouchFormer, and LMT-based
  surface classification. It concluded a scalar gate is a simplification of
  existing gates and that the application alone cannot support a novelty claim.
  Phase C (independent reviewer) was explicitly left pending.
- `experiment-plan.md` fixed the comparison: fixed mean vs. learned scalar gate
  under identical splits, with unimodal and concatenation controls, accuracy
  and macro-F1 over seeds 17/42/73, plus corruption tests and a within-material
  re-pairing check. The plan deliberately avoided any unseen-material claim.
- The final manuscript kept this framing and added, after inspecting initial
  results, the split audit and representation study. These additions are labelled
  exploratory in the paper.

## Status of the original pipeline phases
| ARIS phase | Status in source notes |
|---|---|
| research-lit | Performed at background level; no standalone log retained |
| idea-creator | Not run as a separate step; direction fixed in novelty-check |
| novelty-check | Phases A/B done 2026-12-15; phase C (independent reviewer) pending |
| research-review | Not run |
| research-refine pipeline | Not run as a named step; experiment plan written manually |

## Why this is included
To make the provenance of the central question auditable: the research question,
its scope limits, and its novelty caveats all trace to dated notes that predate
the experiments. This file organizes that evidence; it does not replace the
missing phases or assert that they occurred.
