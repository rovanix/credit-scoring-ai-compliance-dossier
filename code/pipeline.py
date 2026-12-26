"""Credit-scoring compliance dossier: baseline pipeline.

Dataset: UCI Statlog (German Credit Data), 1,000 applicants, 20 attributes.
Outputs: results/*.json, results/*.csv, figures/*.png

Run:  python pipeline.py <path-to-german.csv> <output-dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
COST_FALSE_APPROVE = 5  # UCI cost matrix: approving a bad payer
COST_FALSE_REJECT = 1   # rejecting a good payer

COLS = [
    "checking_status", "duration_months", "credit_history", "purpose", "credit_amount",
    "savings", "employment_since", "installment_rate", "personal_status_sex", "other_debtors",
    "residence_since", "property", "age", "other_installment_plans", "housing",
    "existing_credits", "job", "people_liable", "telephone", "foreign_worker", "target",
]
NUMERIC = ["duration_months", "credit_amount", "installment_rate", "residence_since",
           "age", "existing_credits", "people_liable"]

# Attributes excluded from the production model (protected or direct proxies)
EXCLUDED = ["personal_status_sex", "foreign_worker", "age"]

READABLE = {
    "checking_status": "Checking account balance",
    "duration_months": "Loan duration",
    "credit_history": "Credit history",
    "purpose": "Loan purpose",
    "credit_amount": "Loan amount",
    "savings": "Savings balance",
    "employment_since": "Length of employment",
    "installment_rate": "Instalment as % of income",
    "other_debtors": "Co-applicant / guarantor",
    "residence_since": "Time at current address",
    "property": "Collateral / property",
    "other_installment_plans": "Other instalment plans",
    "housing": "Housing status",
    "existing_credits": "Number of existing credits",
    "job": "Job category",
    "people_liable": "Number of dependants",
    "telephone": "Registered telephone",
    "age": "Age",
}


def load(path):
    df = pd.read_csv(path, header=None, names=COLS)
    df["default"] = (df["target"] == 2).astype(int)  # 1 = bad credit risk
    df["sex"] = np.where(df["personal_status_sex"].isin(["A92", "A95"]), "female", "male")
    df["age_group"] = np.where(df["age"] < 25, "<25", "25+")
    df["foreign"] = np.where(df["foreign_worker"] == "A201", "foreign", "domestic")
    return df


def build_model(kind, features):
    cat = [c for c in features if c not in NUMERIC]
    num = [c for c in features if c in NUMERIC]
    if kind == "logreg":
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
            ("num", StandardScaler(), num)])
        clf = LogisticRegression(max_iter=2000, C=0.5)
    else:
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
            ("num", "passthrough", num)])
        clf = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                         subsample=0.8, random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def expected_cost(y, reject):
    fa = ((reject == 0) & (y == 1)).sum()
    fr = ((reject == 1) & (y == 0)).sum()
    return (COST_FALSE_APPROVE * fa + COST_FALSE_REJECT * fr) / len(y)


def tune_threshold(y, p):
    grid = np.round(np.arange(0.05, 0.80, 0.01), 2)
    costs = [expected_cost(y, (p >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmin(costs))])


def perf(y, p, t):
    reject = (p >= t).astype(int)
    tp = ((reject == 1) & (y == 1)).sum(); tn = ((reject == 0) & (y == 0)).sum()
    fp = ((reject == 1) & (y == 0)).sum(); fn = ((reject == 0) & (y == 1)).sum()
    auc = roc_auc_score(y, p)
    return {
        "auc": round(auc, 3), "gini": round(2 * auc - 1, 3),
        "brier": round(brier_score_loss(y, p), 3),
        "threshold_pd": t,
        "approval_rate": round(1 - reject.mean(), 3),
        "bad_rate_among_approved": round(fn / max(fn + tn, 1), 3),
        "recall_bad": round(tp / max(tp + fn, 1), 3),
        "good_customers_rejected": round(fp / max(fp + tn, 1), 3),
        "expected_cost_per_applicant": round(expected_cost(y, reject), 3),
        "confusion": {"reject_bad": int(tp), "approve_good": int(tn),
                      "reject_good": int(fp), "approve_bad": int(fn)},
    }


def group_metrics(y, p, t, groups):
    approve = (p < t).astype(int)
    good = y == 0
    out = {}
    for g in sorted(pd.unique(groups)):
        m = groups == g
        out[g] = {
            "n": int(m.sum()),
            "observed_bad_rate": round(y[m].mean(), 3),
            "mean_predicted_pd": round(p[m].mean(), 3),
            "approval_rate": round(approve[m].mean(), 3),
            # equal opportunity: share of genuinely good payers who are approved
            "tpr_good_approved": round(approve[m & good].mean(), 3) if (m & good).sum() else None,
            # bad payers wrongly approved
            "fpr_bad_approved": round(approve[m & ~good].mean(), 3) if (m & ~good).sum() else None,
        }
    return out


def fairness_summary(y, p, t, groups, privileged, n_boot=1000):
    approve = (p < t).astype(int)
    good = y == 0
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(y))

    def stats(ix):
        g = groups[ix]; a = approve[ix]; gd = good[ix]
        priv = g == privileged; unpriv = ~priv
        ar_p, ar_u = a[priv].mean(), a[unpriv].mean()
        tpr_p = a[priv & gd].mean() if (priv & gd).any() else np.nan
        tpr_u = a[unpriv & gd].mean() if (unpriv & gd).any() else np.nan
        fpr_p = a[priv & ~gd].mean() if (priv & ~gd).any() else np.nan
        fpr_u = a[unpriv & ~gd].mean() if (unpriv & ~gd).any() else np.nan
        return np.array([ar_u - ar_p, ar_u / ar_p if ar_p else np.nan,
                         tpr_u - tpr_p, max(abs(tpr_u - tpr_p), abs(fpr_u - fpr_p))])

    point = stats(idx)
    boots = np.array([stats(rng.choice(idx, len(idx), replace=True)) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(boots, 2.5, axis=0), np.nanpercentile(boots, 97.5, axis=0)
    names = ["demographic_parity_diff", "disparate_impact_ratio",
             "equal_opportunity_diff", "equalized_odds_diff"]
    return {n: {"value": round(float(v), 3), "ci95": [round(float(a), 3), round(float(b), 3)]}
            for n, v, a, b in zip(names, point, lo, hi)}


def psi(expected, actual, bins=10):
    qs = np.quantile(expected, np.linspace(0, 1, bins + 1)); qs[0], qs[-1] = -np.inf, np.inf
    e = np.histogram(expected, qs)[0] / len(expected)
    a = np.histogram(actual, qs)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def main(data_path, out_dir):
    out = Path(out_dir); (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    df = load(data_path)
    all_features = [c for c in COLS if c not in ("target",)]
    prod_features = [c for c in all_features if c not in EXCLUDED]

    train, test = train_test_split(df, test_size=0.3, stratify=df["default"], random_state=SEED)
    ytr, yte = train["default"].values, test["default"].values
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # ---------- data profile ----------
    profile = {
        "rows": len(df), "attributes": 20, "missing_values": int(df[COLS].isna().sum().sum()),
        "duplicates": int(df[COLS].duplicated().sum()),
        "bad_rate": round(df["default"].mean(), 3),
        "train_rows": len(train), "test_rows": len(test),
        "groups": {
            g: {k: {"n": int((df[g] == k).sum()), "bad_rate": round(df.loc[df[g] == k, "default"].mean(), 3)}
                for k in sorted(df[g].unique())}
            for g in ["sex", "age_group", "foreign"]},
    }

    # ---------- models ----------
    variants = {
        "gbm_production": ("gbm", prod_features),
        "logreg_benchmark": ("logreg", prod_features),
        "gbm_all_features": ("gbm", all_features),
    }
    results, fitted, test_scores = {}, {}, {}
    for name, (kind, feats) in variants.items():
        model = build_model(kind, feats)
        oof = cross_val_predict(model, train[feats], ytr, cv=cv, method="predict_proba")[:, 1]
        t = tune_threshold(ytr, oof)
        model.fit(train[feats], ytr)
        p = model.predict_proba(test[feats])[:, 1]
        fitted[name] = (model, feats); test_scores[name] = p
        results[name] = {
            "features": feats, "cv_auc": round(roc_auc_score(ytr, oof), 3),
            "test": perf(yte, p, t),
            "train_test_score_psi": round(psi(model.predict_proba(train[feats])[:, 1], p), 3),
        }
        fair = {}
        for attr, priv in [("sex", "male"), ("age_group", "25+"), ("foreign", "domestic")]:
            groups = test[attr].values
            fair[attr] = {"by_group": group_metrics(yte, p, t, groups),
                          "summary": fairness_summary(yte, p, t, groups, priv)}
        results[name]["fairness"] = fair

    # ---------- SHAP on production model ----------
    model, feats = fitted["gbm_production"]
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    Xte = pre.transform(test[feats])
    enc_names = pre.get_feature_names_out()
    orig = [n.split("__", 1)[1] for n in enc_names]
    orig = [next(f for f in feats if o == f or o.startswith(f + "_")) for o in orig]
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(Xte)  # log-odds of default
    sv_feat = pd.DataFrame(sv, columns=orig).T.groupby(level=0).sum().T  # aggregate one-hot back
    sv_feat.index = test.index

    global_imp = sv_feat.abs().mean().sort_values(ascending=False)
    t = results["gbm_production"]["test"]["threshold_pd"]
    p = test_scores["gbm_production"]
    rejected = test.index[p >= t]

    reason_rows = []
    for i in rejected:
        row = sv_feat.loc[i].sort_values(ascending=False)
        top = row[row > 0].head(3)
        for rank, (f, v) in enumerate(top.items(), 1):
            reason_rows.append({"applicant": int(i), "rank": rank, "feature": f,
                                "reason": READABLE.get(f, f), "value": str(test.loc[i, f]),
                                "shap_log_odds": round(float(v), 3)})
    reasons = pd.DataFrame(reason_rows)
    reasons.to_csv(out / "results" / "adverse_reason_codes.csv", index=False)
    top1 = reasons[reasons["rank"] == 1]["reason"].value_counts()
    any3 = reasons["reason"].value_counts()

    # three worked examples
    examples = []
    for i in list(rejected[np.argsort(-p[np.isin(test.index, rejected)])][:1]) + list(
            rejected[np.argsort(np.abs(p[np.isin(test.index, rejected)] - t))][:2]):
        r = reasons[reasons["applicant"] == int(i)]
        examples.append({"applicant": int(i), "pd": round(float(p[test.index.get_loc(i)]), 3),
                         "reasons": r[["reason", "value", "shap_log_odds"]].to_dict("records")})

    results["shap"] = {
        "base_value_log_odds": round(float(np.ravel(explainer.expected_value)[0]), 3),
        "global_mean_abs_shap": {READABLE.get(k, k): round(float(v), 3) for k, v in global_imp.items()},
        "n_rejected_test": int(len(rejected)),
        "top1_reason_frequency": {k: int(v) for k, v in top1.items()},
        "top3_reason_frequency": {k: int(v) for k, v in any3.items()},
        "examples": examples,
    }

    # figures
    plt.figure(figsize=(7, 5))
    gi = global_imp.head(12)[::-1]
    plt.barh([READABLE.get(k, k) for k in gi.index], gi.values, color="#4C6EF5")
    plt.xlabel("Mean |SHAP| (log-odds of default)"); plt.title("Global feature influence: production model")
    plt.tight_layout(); plt.savefig(out / "figures" / "shap_global.png", dpi=150); plt.close()

    # ---------- robustness / adversarial tests (DORA) ----------
    base_dec = (p >= t).astype(int)
    rob = {}
    rng = np.random.default_rng(SEED)
    for name, fn in {
        "credit_amount_+/-5pct": lambda d: d.assign(credit_amount=(d["credit_amount"] * rng.uniform(0.95, 1.05, len(d))).round()),
        "duration_+/-1_month": lambda d: d.assign(duration_months=(d["duration_months"] + rng.choice([-1, 1], len(d))).clip(4)),
        "residence_since_+1": lambda d: d.assign(residence_since=(d["residence_since"] + 1).clip(upper=4)),
    }.items():
        pp = model.predict_proba(fn(test[feats].copy()))[:, 1]
        rob[name] = {"decision_flip_rate": round(float(((pp >= t).astype(int) != base_dec).mean()), 3),
                     "mean_abs_pd_change": round(float(np.abs(pp - p).mean()), 4)}
    # gaming: rejected applicant claims best checking-account status (A14 = no checking account)
    gamed = test.loc[rejected, feats].copy()
    for status in ["A13", "A14"]:
        g2 = gamed.assign(checking_status=status)
        pp = model.predict_proba(g2)[:, 1]
        rob[f"gaming_checking_status_to_{status}"] = {
            "share_of_rejected_flipped_to_approve": round(float((pp < t).mean()), 3)}
    # poisoning: flip labels of 5% / 10% of training rows
    for frac in [0.05, 0.10]:
        ytr_p = ytr.copy()
        flip = rng.choice(len(ytr), int(frac * len(ytr)), replace=False)
        ytr_p[flip] = 1 - ytr_p[flip]
        m2 = build_model("gbm", feats).fit(train[feats], ytr_p)
        pp = m2.predict_proba(test[feats])[:, 1]
        rob[f"label_flip_poisoning_{int(frac*100)}pct"] = {
            "test_auc": round(roc_auc_score(yte, pp), 3),
            "auc_drop": round(results["gbm_production"]["test"]["auc"] - roc_auc_score(yte, pp), 3)}
    results["robustness"] = rob
    results["data_profile"] = profile

    with open(out / "results" / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(json.dumps({k: v for k, v in results.items() if k != "gbm_all_features"}, indent=1, default=str)[:20000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
