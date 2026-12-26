# Credit-scoring AI compliance dossier

Version 0.1 · 14 December 2026 · Somesh

## Contents

1. [Executive summary](#executive-summary)
2. [System description and intended purpose](#system-description-and-intended-purpose)
3. [High-risk classification and reasoning](#high-risk-classification-and-reasoning)
4. [Annex IV technical documentation](#annex-iv-technical-documentation)
5. [Data governance (Art. 10)](#data-governance-art-10)
6. [Model performance](#model-performance)
7. [Fairness results](#fairness-results)
8. [Explainability: SHAP for adverse decisions](#explainability-shap-for-adverse-decisions)
9. [Human oversight design (Art. 14)](#human-oversight-design-art-14)
10. [Fundamental rights impact assessment (Art. 27)](#fundamental-rights-impact-assessment-art-27)
11. [DORA ICT risk](#dora-ict-risk)
12. [BaFin and MaRisk mapping](#bafin-and-marisk-mapping)
13. [Assumptions, placeholders and open items](#assumptions-placeholders-and-open-items)
14. [Portfolio and resume summary](#portfolio-and-resume-summary)

## Executive summary

The system is a consumer credit-scoring model for a fictional German retail bank ("the Bank"). It is a **high-risk AI system under EU AI Act Annex III point 5(b)**, and the Bank is both its provider (built in-house) and its deployer. High-risk obligations for Annex III systems apply from **2 December 2027** after the Digital Omnibus, Regulation (EU) 2026/1744. DORA has applied since 17 January 2025 and governs the system's ICT risk today.

Key results on the UCI German Credit hold-out set (300 applicants):

| Check | Result | Verdict |
| --- | --- | --- |
| Discrimination (AUC / Gini) | 0.796 / 0.59, logistic benchmark 0.795 | Adequate for this data size; no gain over the simpler benchmark |
| Sex, disparate impact ratio (approval female ÷ male) | 0.92 at the cost-optimal cut-off, 1.03 at a 70% approval cut-off | Passes the 0.8 screen |
| Age < 25, disparate impact ratio | 0.77 at the cost-optimal cut-off, 1.02 at 70% approval | Below 0.8 at the strict cut-off; wide interval, monitor |
| Removing sex, age and foreign-worker inputs | Sex ratio 0.79 → 0.92, age ratio 0.55 → 0.77 | Unawareness helps, but proxies remain (housing, employment) |
| SHAP reasons for 187 rejections | Checking-account balance is the top reason in 52% of cases | Reasons are actionable and legally usable |
| Robustness (±5% amount, ±1 month duration) | 1.7–2.0% of decisions flip | Acceptable |
| Gaming (applicant claims "no checking account") | 44% of rejections flip to approval | **Critical: verify this input from bank data** |

The main compliance findings are: the self-declared checking-account field must be verified, the cut-off choice drives fairness more than the model does, and young applicants need a monitored fairness threshold with human review.

**Evidence status.** All numbers come from a baseline pipeline built for this dossier (code/pipeline.py). Somesh's own UCI fairness project results will replace or extend them; every placeholder is listed under *Assumptions, placeholders and open items*.

## System description and intended purpose

The model estimates each applicant's probability of default (PD) on an unsecured consumer instalment loan, and the PD drives an approve / refer / decline recommendation. A credit officer takes the final decision on every decline and every referral (see *Human oversight design*).

| Item | Description |
| --- | --- |
| Intended purpose | Creditworthiness assessment of natural persons applying for consumer instalment loans of EUR 250–20,000 at the Bank's German branches and online channel |
| Users (deployer staff) | Retail credit officers; second-line Credit Risk Control; Model Risk Management |
| Affected persons | Loan applicants (consumers), including co-applicants |
| Output | PD (0–1), recommendation band, top-3 adverse reasons (SHAP) |
| Decision logic | PD < cut-off → approve recommendation; PD ≥ cut-off → decline recommendation routed to a human; band within ±0.05 of cut-off → mandatory manual review |
| Not intended for | Pricing, collections, fraud detection, small-business lending, or any applicant outside the population the model was trained on |
| Model | Gradient-boosted trees (scikit-learn, 200 trees, depth 3); logistic regression as benchmark/challenger |
| Inputs | 17 application and bureau-style attributes; sex/marital status, age and foreign-worker status are excluded from inputs and kept only for fairness monitoring |
| Training data | UCI Statlog German Credit: 1,000 historical applicants, 30% bad |
| Deployment (assumed) | Containerised scoring service on a EU-region public cloud, called from the loan-origination system |

The Bank builds the model in-house, so it is the **provider** (Art. 16) and the **deployer** (Art. 26) of the same system. The cloud host is an ICT third-party service provider under DORA, not an AI Act provider.

## High-risk classification and reasoning

The system is high-risk, and no derogation is available. The reasoning runs in five steps.

1. **It is an AI system (Art. 3(1)).** A gradient-boosted model infers a PD from inputs and generates a recommendation that influences a real-world decision with a degree of autonomy.
2. **It is not a prohibited practice (Art. 5).** It is not social scoring under Art. 5(1)(c): it uses financial data in the context where that data was collected, and its effect on applicants is proportionate to credit risk. It uses no biometric, emotion or manipulative techniques.
3. **It falls under Annex III point 5(b).** That point covers AI systems "intended to be used to evaluate the creditworthiness of natural persons or establish their credit score", with an exception only for systems used to detect financial fraud. The intended purpose is exactly creditworthiness assessment of consumers.
4. **The Art. 6(3) derogation does not apply.** Art. 6(3) lets an Annex III system escape high-risk status if it performs only a narrow procedural or preparatory task. Its last subparagraph states that an Annex III system that performs **profiling of natural persons** is always high-risk. Scoring applicants' economic situation and reliability is profiling under GDPR Art. 4(4), so the derogation is closed.
5. **The Bank holds both roles.** As provider it must meet Arts. 9–17 (risk management, data governance, technical documentation, logging, transparency, human oversight, accuracy and robustness, quality management), run a conformity assessment under Annex VI (internal control), sign an EU declaration of conformity, register in the EU database (Art. 49) and run post-market monitoring (Art. 72). As deployer it must meet Art. 26 and, as a bank deploying a 5(b) system, carry out a **fundamental rights impact assessment** before first use (Art. 27(1)).

**Timing.** Under the Digital Omnibus (Regulation (EU) 2026/1744, in force 27 July 2026) Annex III obligations apply from 2 December 2027. A system already on the market before then is caught only if its design changes significantly afterwards. The Bank should not rely on that grandfathering: model retraining is routine, and BaFin's model-risk and DORA expectations apply now.

**Related law that applies in parallel**

| Instrument | What it requires of this system |
| --- | --- |
| GDPR Art. 22 + CJEU *SCHUFA* (C-634/21, 2023) | A score that plays a determining role in the credit decision is an automated decision; the Bank needs a legal basis, human intervention on request and meaningful information about the logic |
| CJEU *Dun & Bradstreet Austria* (C-203/22, 2025) | The explanation must let the applicant understand which personal data were used and how they led to the outcome; trade secrets do not justify refusing it outright |
| Consumer Credit Directive (EU) 2023/2225, Art. 18 | From 20 November 2026: creditworthiness assessment on relevant, accurate data; right to human review and to an explanation of an automated assessment; no use of special-category data |
| German AGG and EU Charter Art. 21 | No less favourable treatment by sex, ethnic origin, age or other protected grounds without justification |
| AI Act Art. 86 | Right to an explanation of an individual decision taken on the basis of the high-risk system's output |

## Annex IV technical documentation

The table follows the nine points of Annex IV and says where each is answered in this dossier or in the code. Items marked *placeholder* need the Bank's real production details.

| Annex IV point | Content for this system | Where |
| --- | --- | --- |
| 1. General description | Intended purpose, provider, version (v0.1, 2026-12-14), hardware/software (Python 3.13, scikit-learn 1.10, SHAP 0.54), how it interacts with the loan-origination system, user instructions | *System description*; instructions for use = *placeholder* |
| 2(a–b). Development methods and design choices | Gradient boosting chosen for non-linear effects; logistic regression kept as an interpretable benchmark; cost-sensitive cut-off using the UCI cost matrix (false approval costs 5, false rejection costs 1) | *Model performance* |
| 2(c). System architecture | Scoring API → PD → band → reason codes → officer workbench; audit log of inputs, model version, PD, reasons, officer action | *DORA ICT risk* |
| 2(d). Data requirements and datasheets | Provenance, labelling, cleaning, representativeness, bias examination | *Data governance (Art. 10)* |
| 2(e). Human oversight measures | Mandatory review of declines and borderline cases, override with reason, stop authority | *Human oversight design* |
| 2(f). Pre-determined changes | Quarterly recalibration within ±0.02 PD at fixed features is pre-approved; any feature or algorithm change is a new version and re-runs the full validation | *placeholder*: change policy to be signed off by Model Risk Committee |
| 2(g). Validation and testing | 5-fold CV on 700 training rows, 300-row hold-out, bootstrap intervals for fairness metrics, robustness and poisoning tests | *Model performance*, *Fairness results*, *DORA ICT risk* |
| 2(h). Cybersecurity measures | Input validation, rate limiting, model artefact signing, access control | *DORA ICT risk* |
| 3. Monitoring, functioning and control | Known limits: small sample, 1990s data, 300-row test set gives wide fairness intervals; expected accuracy by subgroup | *Fairness results*, *Assumptions* |
| 4. Appropriateness of performance metrics | AUC/Gini for ranking, Brier for calibration, expected cost for business impact, approval-rate ratio and equal opportunity for fairness | *Model performance* |
| 5. Risk management system (Art. 9) | Risk register spanning credit, fairness, explainability, ICT and fundamental rights risks, with owners and thresholds | *FRIA*, *DORA ICT risk* |
| 6. Lifecycle changes | Version log in model registry | *placeholder* |
| 7. Harmonised standards applied | Quality management aligned with EN 18286 once cited; ISO/IEC 42001 and ISO/IEC 23894 as reference | *placeholder*: confirm which standards the Bank adopts |
| 8. EU declaration of conformity | Drafted after internal-control conformity assessment (Annex VI) | *placeholder* |
| 9. Post-market monitoring plan (Art. 72) | Monthly PSI, AUC, approval-rate ratios, override rate, complaints; thresholds and actions | *DORA ICT risk: monitoring thresholds* |

**Record-keeping (Art. 12).** Every scoring event logs: request ID, timestamp, model version and hash, input vector, PD, band, top-3 SHAP reasons, cut-off in force, officer ID, final decision and override reason. Logs are kept for at least six months under Art. 19 and, in practice, for the credit file's retention period under German commercial and tax law.

## Data governance (Art. 10)

The training data are complete and clean but old, small and unrepresentative of a 2026 applicant population; this is the largest open risk in the dossier. Each Art. 10(2) requirement is addressed below.

| Art. 10 requirement | Finding for UCI German Credit | Control |
| --- | --- | --- |
| (a) Design choices | Binary target: 1 = bad payer (UCI class 2) | Target definition signed off by Credit Risk; in production use 90 days past due within 12 months |
| (b) Collection and origin | Prof. Hofmann, Univ. Hamburg; donated to UCI in 1994; copy used here is a mirror of `german.data`, SHA-256 `ec12a88b…bfec017` | Production: lineage from core banking and credit bureau, with data contracts |
| (c) Preparation | No missing values, no duplicates in 1,000 rows; categorical codes one-hot encoded; amounts in Deutsche Mark | Automated data-quality checks before every training run |
| (d) Assumptions | Past repayment behaviour of approved applicants predicts that of future applicants | Reject inference not possible: rejected applicants are absent (selection bias) |
| (e) Availability and suitability | 1,000 rows, 300 bad; 149 applicants under 25; only 37 non-foreign workers | Too small for reliable subgroup estimates; production needs ≥ tens of thousands of loans |
| (f) Bias examination | Bad rate: female 35.2% vs male 27.7%; under-25 40.9% vs 25+ 28.1%; differences partly reflect historical lending, not only risk | Fairness tests on every release (see *Fairness results*) |
| (g) Bias mitigation | Protected attributes removed from inputs; proxy screen run; cut-off reviewed for disparate impact | Proxy and fairness thresholds in monitoring |
| (h) Data gaps | No income, no current debt, no bureau score; sex is only inferable from a combined marital-status code | Add verified income and account data in production |

**Protected attributes.** Sex and marital status come from one field (`personal_status_sex`), so sex is derived: codes A92 and A95 = female. The `foreign_worker` field is coded A201 = yes for 96% of rows, which many researchers consider a coding error; results by this attribute are reported but not relied on. Age is used only to form the under-25 / 25+ audit groups.

**Proxy screen.** Cramér's V between each protected attribute and each input shows which inputs can carry protected information after removal:

| Protected attribute | Strongest proxies (Cramér's V) |
| --- | --- |
| Sex | Housing 0.23, length of employment 0.22, loan purpose 0.15 |
| Age under 25 | Housing 0.31, length of employment 0.21, credit history 0.18 |
| Foreign worker | Loan duration 0.17, loan purpose 0.17, property 0.14 |

No proxy exceeds 0.35, so none is removed, but housing and employment length are flagged for review in the reason codes (they appear in adverse reasons and correlate with age).

**Special-category data (Art. 10(5)).** Sex is not a GDPR special category, but ethnic origin is, and nationality can act as a proxy for it. Art. 10(5) allows processing special-category data strictly for bias detection, with pseudonymisation, access limits and deletion once bias is corrected. The Bank keeps protected attributes in a separate, access-controlled monitoring store, never in the scoring path.

## Model performance

The gradient-boosted model ranks applicants as well as the logistic benchmark (AUC 0.796 vs 0.795) but not better, which under MaRisk model-risk principles is an argument for the simpler model. Both were trained on the same 700 rows and tested on the same 300.

| Model | CV AUC (train) | Test AUC | Gini | Brier | Cut-off (PD) | Approval rate | Bad rate among approved | Good payers rejected | Expected cost per applicant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gradient boosting, production inputs | 0.763 | 0.796 | 0.59 | 0.160 | 0.13 | 37.7% | 11.5% | 52.4% | 0.58 |
| Logistic regression, production inputs | 0.763 | 0.795 | 0.59 | 0.160 | 0.20 | 42.3% | 10.2% | 45.7% | 0.54 |
| Gradient boosting, all inputs incl. sex, age, foreign | – | 0.801 | 0.60 | 0.159 | 0.10 | 33.7% | 6.9% | 55.2% | 0.50 |
| Gradient boosting, production inputs, 70% approval | – | 0.796 | 0.59 | 0.160 | 0.39 | 70.0% | 15.7% | 15.7% | 0.66 |

**Cut-off.** The cost-optimal cut-off was tuned on out-of-fold training predictions against the UCI cost matrix, where approving a bad payer costs five times as much as rejecting a good one. That ratio pushes the cut-off down to PD 0.13 and rejects more than half of good payers, which no bank would accept commercially. The 70% approval row shows a realistic risk-appetite operating point. The Bank's real cut-off is a business decision set by the Credit Risk Committee; the dossier reports both because fairness depends heavily on it.

**Cost of fairness.** Dropping sex, age and foreign-worker inputs costs 0.005 AUC and 0.08 expected cost per applicant. That is the measurable price of unawareness on this data.

**Stability.** Population stability index (PSI) of scores between training and test is 0.07 for the production model, below the 0.10 "no action" line used in monitoring.

## Fairness results

The production model shows no material sex disparity, a moderate age disparity at the strict cut-off, and none at a 70% approval cut-off. All intervals are wide because the test set holds only 101 women and 59 applicants under 25.

**Metrics used.** Approval is the favourable outcome.

- *Disparate impact ratio* = approval rate of the protected group ÷ approval rate of the reference group. Below 0.80 (the "four-fifths" screen) triggers investigation.
- *Demographic parity difference* = the same two rates subtracted.
- *Equal opportunity difference* = share of genuinely good payers approved, protected minus reference. It asks whether creditworthy people are treated alike.
- *Equalized odds difference* = the larger gap of good-payer approval rate and bad-payer approval rate.

**Production model (gradient boosting, without protected inputs), test set, 95% bootstrap intervals (1,000 resamples)**

| Group (protected vs reference) | Cut-off | Approval rates | Disparate impact ratio | Equal opportunity difference | Equalized odds difference |
| --- | --- | --- | --- | --- | --- |
| Female (101) vs male (199) | PD 0.13 (cost-optimal) | 35.6% vs 38.7% | 0.92 \[0.65, 1.26\] | −0.01 \[−0.16, 0.14\] | 0.01 |
| Under 25 (59) vs 25+ (241) | PD 0.13 (cost-optimal) | 30.5% vs 39.4% | 0.77 \[0.46, 1.15\] | −0.11 \[−0.29, 0.10\] | 0.11 |
| Female vs male | PD 0.39 (70% approval) | 71.3% vs 69.3% | 1.03 | +0.03 | 0.10 |
| Under 25 vs 25+ | PD 0.39 (70% approval) | 71.2% vs 69.7% | 1.02 | +0.07 | 0.19 |
| Foreign (291) vs non-foreign (9) | PD 0.13 | 36.8% vs 66.7% | 0.55 \[0.36, 1.13\] | −0.39 | 0.39 |

**Effect of removing protected inputs** (gradient boosting, cost-optimal cut-off)

| Group | With sex, age, foreign as inputs | Without (production) |
| --- | --- | --- |
| Sex: disparate impact ratio | 0.79 | 0.92 |
| Age under 25: disparate impact ratio | 0.55 \[0.27, 0.90\] | 0.77 \[0.46, 1.15\] |
| Age under 25: good payers approved | 29.0% vs 47.5% | 38.7% vs 49.2% |

**Interpretation**

- Removing protected inputs moved the age ratio from a statistically clear failure (interval wholly below 1) to an inconclusive result. Some disparity remains through proxies such as housing and employment length.
- At 70% approval the under-25 group has a higher equalized odds gap (0.19), driven by approving more bad payers in that group (their observed bad rate is 47.5%). That is a credit-loss risk to the Bank, not a disadvantage to applicants.
- Calibration holds for women (mean predicted PD 0.30 vs observed 0.35) and men (0.28 vs 0.28). Young applicants are under-predicted (0.31 vs 0.48), so the model is if anything lenient to them.
- The foreign-worker comparison rests on 9 reference applicants and a suspect coding; it is not interpretable and is excluded from conclusions.
- The logistic benchmark gives similar sex results (ratio 0.91) and a slightly better age result (0.81).

**Fairness thresholds for release and monitoring:** disparate impact ratio ≥ 0.80 and |equal opportunity difference| ≤ 0.10 for sex and age bands, measured on at least 500 decisions per group. A breach triggers root-cause analysis and review by the Model Risk Committee, not automatic retraining.

**Placeholder:** Somesh's earlier UCI fairness project results go here for comparison (metrics, mitigation methods tried, e.g. reweighing or threshold adjustment).

## Explainability: SHAP for adverse decisions

Every decline comes with its three strongest SHAP reasons, translated into plain language for the applicant and shown with values for the credit officer. On the test set the model recommended declining 187 of 300 applicants, and the checking-account balance was the leading reason in 98 of them (52%).

**Method.** TreeSHAP (SHAP 0.54) decomposes each applicant's log-odds of default into a base value (−1.26, i.e. PD 0.22) plus one contribution per input. One-hot columns are summed back to the original attribute. For a declined applicant, the adverse reasons are the three attributes with the largest positive contributions (pushing towards default). The full table for all 187 declines is in `results/adverse_reason_codes.csv`.

**Global influence (mean |SHAP|, log-odds)**

| Attribute | Mean \|SHAP\| |
| --- | --- |
| Checking account balance | 0.73 |
| Loan duration | 0.41 |
| Loan amount | 0.31 |
| Savings balance | 0.28 |
| Credit history | 0.25 |
| Other instalment plans | 0.22 |
| Length of employment | 0.21 |

**Leading reason across the 187 declines**

| Leading adverse reason | Declines | Share |
| --- | --- | --- |
| Checking account balance | 98 | 52% |
| Other instalment plans | 27 | 14% |
| Loan amount | 20 | 11% |
| Loan duration | 18 | 10% |
| Loan purpose, housing, employment, credit history | 24 | 13% |

**Worked examples (test-set applicants)**

| Applicant | PD | Reason 1 | Reason 2 | Reason 3 | Notice wording (draft) |
| --- | --- | --- | --- | --- | --- |
| #11 | 0.93 | Loan duration 48 months (+0.96) | Checking account overdrawn (+0.90) | Renting (+0.56) | "The requested term is long, your current account is overdrawn, and you do not own your home." |
| #329 (borderline) | 0.131 | Checking balance 0–200 DM (+0.48) | Loan amount 1,068 DM (+0.26) | Collateral: car or other (+0.17) | Routed to manual review: within 0.05 of cut-off |
| #296 (borderline) | 0.133 | Employed < 1 year (+0.62) | Loan amount 4,675 DM (+0.51) | Renting (+0.36) | Routed to manual review |

**Controls on the explanations**

- *Reason-code governance.* Housing and employment length correlate with age (see *Data governance*). They are allowed as reasons because they carry repayment information, but a monthly check compares how often they appear for under-25 and 25+ declines.
- *Actionability.* Notices add one line on what would change the outcome, such as a shorter term or a lower amount. A counterfactual is only offered if the model confirms it would flip the decision.
- *Fidelity.* SHAP values sum exactly to the model output for tree models; the explanation is checked against the logged PD on every decision.
- *Limits.* SHAP explains the model, not the world: it is not causal, and correlated inputs share credit unevenly. The officer guide says so.

**Legal fit.** The reason list meets the information duties in GDPR Art. 15(1)(h) as read in *Dun & Bradstreet Austria*, the explanation right in AI Act Art. 86, and the explanation right in CCD Art. 18.

## Human oversight design (Art. 14)

No applicant is declined by the model alone: every decline recommendation and every borderline score goes to a trained credit officer who can override it, and a named owner can stop the system. This design also satisfies GDPR Art. 22(3) and CCD Art. 18 human-review rights.

**Decision routing**

| Model output | Route | Who decides | Service level |
| --- | --- | --- | --- |
| PD < cut-off − 0.05 | Approve recommendation, 10% random sample re-checked | Officer confirms; sample checked by second officer | Same day |
| Cut-off ± 0.05 (borderline) | Mandatory manual review with full file | Credit officer | 2 working days |
| PD ≥ cut-off + 0.05 | Decline recommendation with top-3 reasons | Credit officer must confirm or override | 2 working days |
| Applicant contests a decision | Independent re-review, applicant can add information | Senior officer not involved in first decision | 10 working days |
| Input outside training range or failed data check | No score; manual underwriting | Credit officer | 5 working days |

**Art. 14(4) capabilities and how each is built in**

| Art. 14(4) | Design measure |
| --- | --- |
| (a) Understand capabilities and limits | Officer training: what PD means, known weak spots (young applicants, thin files, data from the 1990s), SHAP limits; annual refresher (also AI literacy under Art. 4) |
| (b) Awareness of automation bias | Workbench shows the reasons before the recommendation; officers record their own view first on 10% of borderline cases ("blind review"); override rates per officer are reviewed monthly |
| (c) Interpret the output | PD, band, top-3 reasons with values, and the nearest counterfactual on one screen |
| (d) Decide not to use or override | One-click override with mandatory reason code (e.g. "verified income not in model", "data error"); overrides feed model monitoring |
| (e) Intervene or stop | Model owner (Head of Retail Credit Risk) and second-line Credit Risk Control can switch the system to "manual underwriting only" within one hour; tested twice a year |

**Oversight metrics**

- Override rate per month: expected 5–15%. Under 2% suggests rubber-stamping; over 25% suggests the model no longer fits.
- Share of overrides that later default, compared with model-approved loans.
- Override direction by sex and age band, to catch human bias being added back.

**Deployer duties (Art. 26).** The Bank assigns oversight to staff with competence and authority, keeps logs for at least six months, informs applicants that a high-risk AI system is used in their assessment (Art. 26(11)), and informs staff representatives before go-live (Art. 26(7)).

## Fundamental rights impact assessment (Art. 27)

The Bank assesses the residual risk to applicants' fundamental rights as **medium**, acceptable with the controls below; the highest residual risk is indirect age discrimination through proxies. The assessment follows the six elements of Art. 27(1) and its result is notified to BaFin as market surveillance authority (Art. 27(3)).

**(a) Process.** The system scores consumer instalment-loan applications in branch and online channels and recommends approve, review or decline; officers decide (see *Human oversight design*).

**(b) Period and frequency.** Continuous use from go-live; an assumed 40,000 applications a year (*placeholder*). Reviewed annually and on every new model version.

**(c) Affected persons.** Consumer applicants and co-applicants in Germany. Groups at heightened risk: applicants under 25, applicants with short employment, renters, recent migrants with thin credit files, single parents (fewer savings, more instalment plans), and people with disabilities whose income or employment pattern differs from the training population.

**(d) Risks of harm, (e) oversight and (f) mitigation**

| Right (EU Charter) | Risk | Evidence | Likelihood / severity | Mitigation | Residual |
| --- | --- | --- | --- | --- | --- |
| Non-discrimination (Art. 21), equality between women and men (Art. 23) | Women approved less often through proxies | Disparate impact ratio 0.92 (sex) | Low / high | Protected inputs removed; ratio ≥ 0.80 threshold monitored monthly | Low |
| Non-discrimination: age (Art. 21) | Under-25s declined more; housing and employment length act as proxies | Ratio 0.77 at strict cut-off, interval \[0.46, 1.15\] | Medium / high | Borderline review, cut-off reviewed for impact, proxy reason-code check, AGG justification documented (repayment risk is a legitimate aim) | Medium |
| Non-discrimination: ethnic origin, nationality | Nationality or migration status proxied by thin credit history | Foreign-worker data unusable in UCI set | Unknown / high | Ethnic origin never collected; bias test via Art. 10(5) on pseudonymised data in production | Medium, pending data |
| Data protection (Art. 8) | Excessive or inaccurate data; opaque profiling | 17 inputs, all credit-relevant | Low / medium | DPIA (GDPR Art. 35) linked to this FRIA; data minimisation review; accuracy checks on inputs | Low |
| Effective remedy (Art. 47) | Applicant cannot understand or contest a decline | SHAP reasons available for 100% of declines | Low / high | Reason notice, right to human re-review, complaints route to Bank ombudsman and BaFin | Low |
| Human dignity, consumer protection (Arts. 1, 38) | Over-lending to young applicants the model under-predicts, causing over-indebtedness | Under-25 PD 0.31 predicted vs 0.48 observed | Medium / medium | Affordability check outside the model; recalibration by age band if confirmed in production data | Medium |
| Social security and assistance (Art. 34) | Exclusion from basic credit | Approval rate 38% at strict cut-off | Low / medium | Cut-off set by risk appetite, not cost matrix; referral to advice services | Low |

**Governance and complaints.** The FRIA owner is the Head of Retail Credit Risk, reviewed by Compliance, the Data Protection Officer and the AGG equal-treatment officer. Complaints are logged with model version and reason codes; any complaint alleging discrimination triggers a case review within 10 working days and is counted in monitoring.

**Bank's perspective.** The assessment also protects the Bank: discrimination claims under AGG § 21 shift the burden of proof once indications are shown, so documented fairness tests are a defence as well as an obligation.

## DORA ICT risk

The scoring service supports lending, an important function of the Bank, so it sits inside the DORA ICT risk-management framework (Regulation (EU) 2022/2554, Arts. 5–16), with full contractual safeguards for its cloud provider. BaFin's December 2025 guidance on ICT risks from AI in financial firms places AI systems in the same framework, across their lifecycle.

**ICT asset and function mapping (Art. 8)**

| Asset | Classification | Owner |
| --- | --- | --- |
| Scoring API and model artefact | Supports an important function (consumer lending) | Head of Retail Credit Risk |
| Training data store and feature pipeline | Confidential; contains personal data | Data Engineering |
| Protected-attribute monitoring store | Strictly confidential; Art. 10(5) data | Compliance |
| Model registry and audit log | Integrity-critical (evidence for AI Act Art. 12 and GDPR) | Model Risk Management |

### Third-party and cloud risk (Arts. 28–30)

| Risk | Control |
| --- | --- |
| Cloud provider outage stops lending | Scoring is stateless; fallback to manual underwriting within 1 hour; recovery time objective 4 hours, recovery point objective 15 minutes |
| Concentration on one hyperscaler (Art. 29) | Container image and model artefact portable; documented exit plan to a second provider or on-premise, tested yearly (Art. 28(8)) |
| Weak contract terms | Art. 30(2)–(3) clauses: service levels, data location in the EU, audit and access rights for the Bank and BaFin, incident notification, subcontracting chain, exit assistance |
| Hidden AI dependencies | Open-source libraries (scikit-learn, SHAP) pinned and scanned; no external AI API in the scoring path; any future vendor model would make the vendor an AI Act provider and a DORA third party at once |
| Register of information | Cloud contract and library suppliers entered in the Art. 28(3) register reported to BaFin |
| Supplier is designated critical (CTPP) | Track EU oversight findings under Art. 31 and fold them into the Bank's own risk assessment |

### Adversarial and resilience testing (Arts. 24–25)

Tests run on the production model, test set of 300. Results:

| Test | Threat it represents | Result | Assessment |
| --- | --- | --- | --- |
| Loan amount ±5% (random) | Input noise, rounding | 1.7% of decisions flip; mean PD change 0.013 | Pass (limit 3%) |
| Duration ±1 month | Input noise | 2.0% flip | Pass |
| Time at address +1 year | Self-reported field manipulation | 2.7% flip | Pass, but borderline |
| Declined applicants claim "checking balance ≥ 200 DM" | Applicant gaming | 5.9% of declines flip to approve | Monitor |
| Declined applicants claim "no checking account" | Applicant gaming | **43.9% of declines flip to approve** | **Fail: field must be verified from account data or bureau, not self-declared** |
| 5% random label flips in training | Data poisoning | AUC 0.792 (−0.004) | Pass |
| 10% random label flips in training | Data poisoning | AUC 0.794 (−0.002) | Pass; targeted poisoning still to test |

The "no checking account" result reflects a quirk of the 1990s data, where applicants without an account had the lowest default rate. In production it is an open door: a single unverified answer approves almost half of declined applicants.

Still to do before go-live: targeted poisoning (flipping labels for one subgroup), model-extraction tests through the API (rate limits, no raw PD in the customer channel), membership-inference tests on training data, and including the scoring service in the Bank's threat-led penetration test scope if the Bank is required to run TLPT (Art. 26).

### Monitoring thresholds (Art. 10 DORA; AI Act Art. 72)

| Metric | Frequency | Green | Amber (investigate) | Red (escalate, consider fallback) |
| --- | --- | --- | --- | --- |
| Score PSI vs development sample | Monthly | < 0.10 (now 0.07) | 0.10–0.25 | > 0.25 |
| Input PSI per feature | Monthly | < 0.10 | 0.10–0.25 | > 0.25 |
| AUC on matured loans | Quarterly | ≥ 0.75 | 0.70–0.75 | < 0.70 |
| Observed ÷ predicted default rate | Quarterly | 0.8–1.2 | 0.7–0.8 or 1.2–1.3 | outside 0.7–1.3 |
| Disparate impact ratio (sex, age bands) | Monthly | ≥ 0.90 | 0.80–0.90 | < 0.80 |
| Equal opportunity difference | Quarterly | ≤ 0.05 | 0.05–0.10 | > 0.10 |
| Officer override rate | Monthly | 5–15% | 2–5% or 15–25% | < 2% or > 25% |
| Share of "no checking account" answers | Weekly | Within ±2 pp of baseline | +2–5 pp | > +5 pp (likely gaming) |
| API availability | Continuous | ≥ 99.5% | 99.0–99.5% | < 99.0% |
| p99 latency | Continuous | < 300 ms | 300–800 ms | > 800 ms |
| Failed input validation | Daily | < 0.5% | 0.5–2% | > 2% |

**Incidents (Arts. 17–19).** An outage, a data breach in the training store, or confirmed manipulation of scores is an ICT-related incident; it is classified against DORA criteria and, if major, reported to BaFin within the DORA deadlines. A serious incident under AI Act Art. 73 (for example, systematic discrimination) runs through the same incident process with a separate notification.

## BaFin and MaRisk mapping

BaFin supervises this system twice: as the Bank's prudential supervisor under KWG and MaRisk, and, since the German AI market-surveillance act (KI-MIG) of July 2026, as the AI Act market surveillance authority for the financial sector. The table maps the supervisory expectations to the controls in this dossier.

| Source | Expectation | How this dossier meets it |
| --- | --- | --- |
| KWG § 25a; MaRisk AT 4.3.5 (use of models) | Models are adequate, validated, documented and understood; ML models must be explainable enough that inputs can be linked to outputs | Benchmark comparison, CV and hold-out validation, SHAP global and local explanations |
| MaRisk BTO 1.2 (credit process) | Credit decisions follow defined processes with separation of front office and risk control; credit risk is assessed before granting | Model is a decision aid; officers decide; second-line Credit Risk Control owns validation and the stop switch |
| MaRisk AT 7.2 / DORA (IT) | IT systems meet integrity, availability, confidentiality and authenticity needs; BAIT has not applied to DORA entities since 17 January 2025 and expires entirely on 31 December 2026 | *DORA ICT risk* section |
| BaFin principles on algorithms in decision-making (2021) | Clear accountability, data strategy, explainability, avoiding bias, human involvement, validation | Named owners, Art. 10 data governance, fairness thresholds, human oversight design |
| BaFin guidance on ICT risks of AI (December 2025) | AI systems in the AI inventory and ICT risk framework; lifecycle controls; monitoring for drift, bias and adversarial manipulation; logging | Asset mapping, adversarial tests, monitoring thresholds, audit log |
| EBA Guidelines on loan origination and monitoring (EBA/GL/2020/06), section 4.3.4 | Banks understand automated models, manage bias, keep human judgement and the ability to challenge the model | Override process, reason codes, fairness tests |
| § 505a BGB / CCD Art. 18 | Proper creditworthiness assessment before a consumer loan; human review and explanation on request | Affordability check outside the model; review and explanation routes |
| 9th MaRisk amendment (2026) | Extends model requirements explicitly to AI, including explainability; transition ends 1 January 2027 for additional requirements | Same controls; *placeholder*: confirm final text and article numbers against the BaFin circular |

**Model risk recommendation.** Because the gradient-boosted model does not outperform the logistic benchmark, a model-risk reviewer would likely ask the Bank to deploy the logistic scorecard, keep gradient boosting as a challenger, and revisit when production data are larger. This dossier keeps gradient boosting as the documented system to demonstrate SHAP on a non-linear model; the same documentation applies to the scorecard.

## Assumptions, placeholders and open items

The Bank, its volumes, its cloud set-up and its cut-off policy are assumptions made to give the dossier a realistic frame. Model, fairness, SHAP and robustness numbers are computed, and reproducible from `code/pipeline.py` and `code/operating_point_and_proxies.py` (seed 42).

- [ ] Replace or extend baseline results with Somesh's own UCI fairness project (metrics, mitigation methods, notebooks)
- [ ] Confirm the dataset: German Credit is assumed; if the earlier project used Default of Credit Card Clients (Taiwan, 30,000 rows), re-run the pipeline on it
- [ ] Set the production cut-off from a stated risk appetite instead of the UCI cost matrix
- [ ] Write instructions for use (Annex IV point 1) and the change-control policy (point 2(f))
- [ ] Confirm harmonised standards adopted (EN 18286, ISO/IEC 42001) and draft the EU declaration of conformity
- [ ] Run targeted poisoning, model-extraction and membership-inference tests
- [ ] Verify the 9th MaRisk amendment text and article numbers against the BaFin circular
- [ ] Add a counterfactual generator so decline notices say what would change the outcome

**Known limits of the evidence.** 1,000 rows from the 1990s in Deutsche Mark; 300-row test set, so fairness intervals span ±0.3; sex derived from a combined marital-status code; foreign-worker field likely mis-coded; no rejected applicants in the data, so selection bias cannot be corrected.

**Sources** (opened 14 December 2026)

- [Hogan Lovells: EU legislators agree to delay for high-risk AI rules](https://www.hlc.com/en/publications/eu-legislators-agree-to-delay-for-highrisk-ai-rules)
- [Fontvera: AI Act Digital Omnibus is law, high-risk deferred to 2 December 2027](https://fontvera.eu/intelligence/ai-act-omnibus-delay-failed)
- [banking.vision: KI-Regulierung 2027, was auf Banken zukommt](https://banking.vision/ki-regulierung-bilanz-2026-ausblick-2027) (KI-MIG, 9th MaRisk amendment, CCD II date)
- [KPMG: Ein Blick auf die neue BaFin-Orientierungshilfe zu künstlicher Intelligenz](https://kpmg.com/de/de/themen/digital-transformation/kuenstliche-intelligenz/ein-blick-auf-die-neue-bafin-orientierungshilfe-zu-kuenstlicher-intelligenz.html)
- [Deutsche Bundesbank: BAIT / DORA supervisory requirements for IT](https://www.bundesbank.de/en/tasks/banking-supervision/individual-aspects/risk-management/bait)
- Legal texts cited by number (AI Act 2024/1689, DORA 2022/2554, CCD 2023/2225, GDPR, CJEU C-634/21 and C-203/22, EBA/GL/2020/06) are from the official texts and were not re-opened for this draft.

## Portfolio and resume summary

**Project title:** Credit-scoring AI compliance dossier: EU AI Act, BaFin/MaRisk and DORA

**One-line pitch:** Built and documented a high-risk credit-scoring model end to end, from training and fairness testing to an Annex IV technical file, a fundamental rights impact assessment and a DORA ICT-risk assessment.

**Resume bullets**

- Classified a consumer credit-scoring model as high-risk under EU AI Act Annex III 5(b), showing why the Art. 6(3) derogation fails for profiling, and mapped provider and deployer duties including the Digital Omnibus timeline (2 December 2027).
- Trained gradient-boosting and logistic models on UCI German Credit (test AUC 0.80) and showed that removing protected inputs raised the age disparate impact ratio from 0.55 to 0.77 at a cost of 0.005 AUC.
- Generated SHAP adverse-action reasons for 187 declined applicants and designed GDPR Art. 22 / AI Act Art. 86-compliant decline notices.
- Found through adversarial testing that one self-declared field flips 44% of declines to approvals, and specified data verification and drift alerts as controls.
- Wrote an Annex IV technical file, an Art. 10 data-governance review with a proxy screen, an Art. 14 human-oversight design, a bank-perspective FRIA, and a DORA third-party/cloud risk and monitoring-threshold framework mapped to MaRisk AT 4.3.5.

**Skills shown:** EU AI Act, DORA, MaRisk, GDPR Art. 22, model risk management, fairness metrics with bootstrap intervals, SHAP, adversarial robustness testing, Python (scikit-learn, SHAP, pandas).

**Interview talking point:** "The model wasn't the hard part; the cut-off was. At the cost-optimal threshold the age ratio was 0.77, at a 70% approval threshold it was 1.02. Fairness is a property of the decision policy, not only the model, so the dossier puts the cut-off under Model Risk Committee control."
