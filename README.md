# When Does Touch Help? Visual-Tactile Fusion under Sensor Corruption and Dataset Shift

An LMT-108 surface identification study by Bu Jialin. The 108 test identities also occur in training. The Flash and FSR2 scans are paired by within-identity ordinal, without assuming simultaneous acquisition.

## Reproduce
Use a CUDA-enabled PyTorch environment and install the dependencies in requirements.txt. Place these two files at the project root. They are not redistributed.

- [TUM LMT database](https://zeus.lmt.ei.tum.de/downloads/texture/), 108 surfaces, version 1.1. Rename the original ZIP to LMT.zip (3345334381 bytes).
- [MobileNetV3 Small weights](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth), renamed model.pth. SHA256 prefix 047dcff4.

Run in order from this directory. Save the supplied CSVs elsewhere before running if you want to compare results.

~~~sh
python -m pip install -r requirements.txt
python manifest.py
python experiment.py dev
python experiment.py validate
python experiment.py prepare
python experiment.py test
python report.py test
python ablation.py
~~~

The main run produces test.csv and the figure. The separate exploratory rerun produces ablation.csv. The included ablation_summary.csv aggregates its three seeds by mode, drop and condition. The controls are refits, so use the controls in the same CSV. Accuracy and macro F1 are fractions. Shift rotates FSR2 observations within each identity. A drop of 0.2 means 0.1 probability of hiding each input, never both. Numerical variation across GPU runs is possible.

## Workflow
The local ARIS workflow supported planning, literature checks, experimentation, writing and claim auditing. See research/ for the planning, novelty-check and audit notes. Those notes were adapted from local ARIS skills on 2026-12-15 and record that no external review had run at that time.

A manuscript review was subsequently carried out on 2026-12-20 by the author's AI assistant reading the full v4 source; see review-stage/AUTO_REVIEW.md for the round-1 report, score and verdict, and review-stage/REVIEW_STATE.json for the execution state. This review is same-family and provisional: it is not an independent external reviewer and implies no acceptance, novelty verdict or benchmark ranking. idea-stage/IDEA_REPORT.md records the idea provenance reconstructed from the existing planning and novelty notes; it is a retrospective summary, not a contemporaneous automated run.

## Extended study
After preparing features.pt, run python stress.py then python plots.py from the project root. Keep the complete LMT.zip for the sample plot. The stress script runs 5 rules x 2 training policies x 3 seeds and writes stress.csv plus trajectory.csv. In the exploratory study the two constant controls (vision and fixed75) were run separately after the other three. The combined script resets seeds for each fit. The plots script writes the grouped summary, sample panel, training and noise curves and substitution chart. Predictions changed (flip) compare top-1 outputs against the clean input. Do not use conflicting inputs to measure identification accuracy. The original audit notes predate these follow-ups.

## Representation and partition audit (v4)

Use the complete original LMT.zip and the features.pt built with experiment.py prepare, then run in order:

~~~sh
python probe.py
python stats.py
python pooled.py
python fixed.py
python domain.py
python transfer.py
python analysis4.py
~~~

Run from the extracted project root. probe.py computes the spectrum and central mask. stats.py caches the raw descriptors. pooled.py and fixed.py reuse the mask in stats.pt. Remove stale caches before changing inputs. The encoder and conflict summaries aggregate five fits; the shared 20 derangements per fit are not independent datasets. Figure generation uses pandas and matplotlib. The binary domain probe is diagnostic only and intentionally uses both partitions with material-grouped folds. It has no role in the recognition training pipeline. These experiments were designed after inspecting earlier test outcomes. The main three-seed results, exploratory reruns and five-seed study must not be pooled.
