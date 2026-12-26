# Credit-scoring AI compliance dossier: EU AI Act, BaFin/MaRisk and DORA

**One-line pitch:** Built and documented a high-risk credit-scoring model end to end, from training and fairness testing to an Annex IV technical file, a fundamental rights impact assessment and a DORA ICT-risk assessment.

## Resume bullets
- Classified a consumer credit-scoring model as high-risk under EU AI Act Annex III 5(b), showing why the Art. 6(3) derogation fails for profiling, and mapped provider and deployer duties including the Digital Omnibus timeline (2 December 2027).
- Trained gradient-boosting and logistic models on UCI German Credit (test AUC 0.80) and showed that removing protected inputs raised the age disparate impact ratio from 0.55 to 0.77 at a cost of 0.005 AUC.
- Generated SHAP adverse-action reasons for 187 declined applicants and designed GDPR Art. 22 / AI Act Art. 86-compliant decline notices.
- Found through adversarial testing that one self-declared field flips 44% of declines to approvals, and specified data verification and drift alerts as controls.
- Wrote an Annex IV technical file, an Art. 10 data-governance review with a proxy screen, an Art. 14 human-oversight design, a bank-perspective FRIA, and a DORA third-party/cloud risk and monitoring-threshold framework mapped to MaRisk AT 4.3.5.

## Skills shown
EU AI Act, DORA, MaRisk, GDPR Art. 22, model risk management, fairness metrics with bootstrap intervals, SHAP, adversarial robustness testing, Python (scikit-learn, SHAP, pandas).

## Interview talking point
"The model wasn't the hard part; the cut-off was. At the cost-optimal threshold the age ratio was 0.77, at a 70% approval threshold it was 1.02. Fairness is a property of the decision policy, not only the model, so the dossier puts the cut-off under Model Risk Committee control."

## Reproduce
`pip install scikit-learn shap pandas matplotlib scipy` then `python code/pipeline.py data/german.csv .` and `python code/operating_point_and_proxies.py data/german.csv results/operating_point_and_proxies.json` (seed 42).
