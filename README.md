# Credit-scoring AI compliance dossier

EU AI Act (Annex III 5(b) high-risk), BaFin/MaRisk and DORA compliance documentation for a consumer credit-scoring model, built on the UCI Statlog German Credit dataset.

The full dossier is in [DOSSIER.md](DOSSIER.md). A short resume/portfolio summary is in [portfolio-summary.md](portfolio-summary.md).

## What is covered
- High-risk classification and reasoning (AI Act Art. 6, Annex III 5(b))
- Annex IV-style technical documentation
- Data governance (Art. 10), including a proxy screen
- Model performance (gradient boosting vs logistic benchmark)
- Fairness results by sex and age with bootstrap confidence intervals
- SHAP explanations and reason codes for adverse decisions
- Human oversight design (Art. 14)
- Fundamental rights impact assessment from a bank's perspective (Art. 27)
- DORA ICT risk: third-party/cloud risk, adversarial testing, monitoring thresholds
- BaFin/MaRisk mapping

## Key results (300-applicant hold-out set)
| Check | Result |
| --- | --- |
| Test AUC (gradient boosting / logistic) | 0.796 / 0.795 |
| Disparate impact ratio, female vs male | 0.92 |
| Disparate impact ratio, under 25 vs 25+ | 0.77 (cost-optimal cut-off), 1.02 (70% approval) |
| Declines with SHAP reason codes | 187 |
| Declines flipped by claiming "no checking account" | 44% |

## Global SHAP feature influence
![Global SHAP feature influence](figures/shap_global.png)

## Repository layout
```
code/pipeline.py                       training, fairness, SHAP, robustness tests
code/operating_point_and_proxies.py    70%-approval operating point and proxy screen
data/german.csv                        UCI German Credit (1,000 rows)
results/                               metrics (JSON) and adverse reason codes (CSV)
figures/shap_global.png                global SHAP feature influence
```

## Reproduce
```bash
pip install -r requirements.txt
python code/pipeline.py data/german.csv .
python code/operating_point_and_proxies.py data/german.csv results/operating_point_and_proxies.json
```
`operating_point_and_proxies.py` imports `pipeline.py`, so run it from the repository root or put `code/` on `PYTHONPATH`. Seed 42, 70/30 stratified split.

## Status and limits
Version 0.1. The bank, its volumes and its cloud set-up are illustrative assumptions; placeholders are listed in the dossier. The dataset is small (1,000 rows), dates from the 1990s, and is in Deutsche Mark, so fairness intervals are wide.

## Data source
Hofmann, H. (1994). Statlog (German Credit Data). UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77 (CC BY 4.0).

## License
Code and documentation: Apache License 2.0 (see [LICENSE](LICENSE)). The German Credit data remain under their original CC BY 4.0 licence.
