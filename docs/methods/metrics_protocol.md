# Metrics Protocol

## Overall Performance
- AUC: ranking ability; prerequisite for meaningful risk scoring, not the paper contribution.
- Balanced accuracy: average sensitivity/specificity under imbalance.
- F1: precision/recall balance.
- Brier score: probability quality.

## Group Fairness
- FNR: students who truly become unsuccessful but are not flagged; education meaning: missed support.
- FPR: students who would succeed but are flagged; education meaning: false alarm and potential labelling.
- Calibration gap: whether the same risk score has similar meaning across groups.
- Group-wise AUC: ranking quality by subgroup.

## Intervention Fairness
- Support Recall: within truly unsuccessful students, proportion selected for support.
- False Alarm Burden: within successful students, proportion selected as high-risk.
- Resource Share: how top-k support resources are distributed across groups.
- Benefit-to-Burden Ratio: selected true need divided by selected false alarm.

## Evidence Thresholds
- AUC >= 0.75: usable for fairness discussion.
- Group gap 5pp: weak.
- Group gap 10pp: medium.
- Group gap 15pp: strong.
- Proxy AUC 0.55-0.60: weak; 0.60-0.70: medium; >0.70: strong.
