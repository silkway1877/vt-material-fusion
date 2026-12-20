# Novelty check — 2026-12-15
Scope: ARIS novelty-check phases A/B and preliminary synthesis. Independent reviewer phase C pending. No independent novelty verdict. Sources checked at abstract or project-page level.

Search terms: LMT 108 surface material classification friction images; visual tactile material recognition adaptive fusion missing modality; multimodal gated units.

## Evidence and limits
- [Arevalo et al., Gated Multimodal Units](https://arxiv.org/abs/1702.01992) already use multiplicative gates for multimodal fusion. A scalar gate is a simplification. Do not claim invention.
- [Adaptive visual–tactile fusion recognition](https://doi.org/10.3389/fnbot.2023.1181383) studies adaptive fusion for robotic multi-material recognition. The application alone cannot support a novelty claim.
- [Lyu et al., TouchFormer](https://arxiv.org/abs/2511.19509) addresses robustness to degraded or absent inputs in material perception. Compare motivations, avoid cross-dataset accuracy rankings.
- [Strese et al., Multimodal Feature-Based Surface Material Classification](https://doi.org/10.1109/TOH.2016.2625787) evaluates 69 surfaces. Cite for background only, not as the 108-class benchmark.
- [LMT database](https://zeus.lmt.ei.tum.de/downloads/texture/) and [cross tactile-visual mapping](https://www.sciencedirect.com/science/article/pii/S0031320325016796) inform the split. Mapping and classification are different tasks. Verify the FSR2 physical units before describing signals.

## Proposed framing
How Much Does a Scalar Gate Help? A Lightweight Visual-Tactile Study on LMT-108

Primary comparison: fixed mean versus scalar gate with identical projections. A 256-to-1 affine map adds 257 parameters. Report the full model count too. Keep single modalities and concatenation as controls. No claim of superiority before experiments.

For seeds 17, 42, 73 report paired accuracy differences and macro F1. Apply blur before feature extraction and noise to FSR2 only. Use matched perturbations across models. Measure the visual weight on clean and perturbed inputs. Weight changes alone cannot prove robustness. Include a within-material re-pairing check, because trial synchrony is unconfirmed. Limit conclusions to repeated observations of known surfaces.
