# AUTO_REVIEW.md — manuscript review trail

## Provenance (read this first)

This file records a **real manuscript review performed on 2026-12-20** by the
author's AI assistant, reading the full v4 LaTeX source (`latex_source/main.tex`)
and the accompanying result CSVs. It is **not** a reconstruction of an earlier
automized run, and it makes no claim that an external reviewer or venue has
accepted the paper.

Independence: `same-family` (the reviewer is an AI assistant, not a separate
model family and not a human). Acceptance status: `provisional`. The verdict
below is a self-assessment used to decide whether the manuscript is ready to
submit; it is explicitly not an independent novelty or acceptance decision.

Earlier workflow notes (`research/`) state that no external review had run as of
2026-12-15. This document is the review that was subsequently carried out. It
supersedes the "pending" wording only for the review step, not for the claim
audit or novelty phases, which remain limited as recorded in their own files.

## Round 1 — score 6.5/10, verdict: almost

### Summary
The paper asks whether a fused visual--tactile classifier that tolerates tactile
noise actually uses touch. It is a focused, mostly careful empirical study on
LMT-108 with a clear negative result: the learned scalar gate ignores touch even
under corruption, and the apparent value of touch depends strongly on the
tactile representation and the evaluation split. The strengths are the
well-designed substitution and partition diagnostics and unusually candid
limitations. The main weaknesses are scope of generalization, an incomplete
novelty position, and a few places where a claim outruns the evidence shown.

### Strengths
1. **Sharp, falsifiable question.** "Robust to noise" is separated from "uses
   the tactile modality" via cross-identity substitution (Sec. 5.3) and
   total-variation distance (Sec. 8.2). This is the paper's best idea and is
   executed with appropriate controls (visual substitution as positive control).
2. **Findings are consistently qualified.** The authors repeatedly state that
   sensitivity is not accuracy, that the split detector is diagnostic only, and
   that follow-ups are exploratory after inspecting earlier results. This is
   above the norm for a course paper.
3. **Real negative and mixed results are reported.** Touch-alone 17.81% (Table
   I), the gate changing 0 of 3,240 decisions under tactile substitution, and
   the raw-statistics descriptor collapsing to 0.93% on the official partition
   (Table VII) are all shown rather than hidden.
4. **Reproducibility artifacts match the text.** Every reported number traces to
   a CSV in the repository, and the README gives the exact run order.

### Weaknesses
1. **Generalization is narrow and should be foregrounded earlier.** All
   experiments are on one database of 108 *known* specimens with one friction
   channel and a frozen visual encoder. The title poses a general question
   ("When Does Touch Help?") that the evidence only answers for this setup.
   Recommend front-loading a one-sentence scope limitation in the Introduction.
2. **Novelty is under-argued.** The bounded gate `0.25 + 0.5*sigma(.)` is a
   straightforward constraint, and the related-work section cites gated
   multimodal units and adaptive fusion without stating precisely what is new
   here. A short explicit "differences from prior work" paragraph would help.
3. **Corruption severities are admittedly uncalibrated.** Blur (sigma=3, 15px)
   and tactile noise (sigma=0.5) are not comparable in severity, so the
   asymmetric-degradation comparison (Sec. 4) supports only a qualitative
   conclusion. This is disclosed but should be emphasized at the point of the
   claim, not only in the limitations.
4. **Missing material-group diagnostic for the 0.93% collapse.** Table VII
   attributes the near-zero macro-F1 to predictions concentrated in one class,
   but no per-class distribution is shown. One confusion-matrix row or a
   predicted-class histogram would substantiate this.
5. **Minor: description-vs-architecture confound is acknowledged but not
   isolated.** In Sec. 8 the MLP descriptors and the temporal CNN differ in both
   representation and architecture; the text says so, but a shared linear head
   on top of the same embedding would strengthen the attribution.

### Recommendation
Almost ready. Address items 1--3 in the manuscript (all are wording/structure
changes that need no new experiments); items 4--5 are optional robustness
additions. No experiments were run as part of this review round.

## Round 2 — not run

No second review round was executed. This document records a single real review
only. Any future round must be appended here with its own timestamp and verdict;
do not report two rounds for one review.
