# Visual-tactile material recognition
Planning workflow adapted manually from the local ARIS skills/experiment-plan/SKILL.md on Dec 15. No external review has run.

1. Does a learned scalar gate improve known-material recognition over fixed averaging? Compare vision, FSR2, concatenation, mean and gate under identical splits. Precompute frozen ImageNet MobileNetV3-Small features. Report accuracy and macro F1 over seeds 17, 42, 73. Report negative results too.
2. Does the gate retain accuracy under visual blur and tactile noise? Compare matched corruptions with the mean baseline. Measure total active parameters including the frozen encoder and end-to-end batch-one latency after warmup.

Use official training and testing folders, 108 identities, 10 scans per identity per split. Match Flash Image_N to FSR2 movement N by ordinal within identity and split. This is class-level pairing, with no evidence of synchronization. Repeat with permuted within-class pairings as sensitivity analysis. Check duplicate content before fitting. Fit preprocessing on training only. Hold out two training scans per identity for development, freeze settings before testing. No claim of generalization to unseen materials.

Run order: archive integrity and parsing, single batch, baselines, gate, corruption tests, efficiency. Cut optional dropout before sacrificing baseline coverage. Random-input checks are excluded from results.
