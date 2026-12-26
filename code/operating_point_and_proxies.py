import sys, json, numpy as np, pandas as pd
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import pipeline as P
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split
df = P.load(sys.argv[1]); out = sys.argv[2]
feats = [c for c in P.COLS if c not in P.EXCLUDED + ['target']]
tr, te = train_test_split(df, test_size=0.3, stratify=df['default'], random_state=P.SEED)
res = {}
for kind in ['gbm', 'logreg']:
    m = P.build_model(kind, feats).fit(tr[feats], tr['default'])
    p = m.predict_proba(te[feats])[:, 1]; y = te['default'].values
    t = float(np.round(np.quantile(p, 0.70), 3))  # approve ~70% (matches 70% good base rate)
    r = {'test': P.perf(y, p, t)}
    for attr, priv in [('sex','male'),('age_group','25+')]:
        r[attr] = {'by_group': P.group_metrics(y, p, t, te[attr].values),
                   'summary': P.fairness_summary(y, p, t, te[attr].values, priv)}
    res[kind+'_approve70'] = r
# proxy screen: Cramer's V between protected attributes and features
def cv(a, b):
    if b.name in P.NUMERIC: b = pd.qcut(b, 4, duplicates='drop')
    ct = pd.crosstab(a, b); chi2 = chi2_contingency(ct)[0]; n = ct.values.sum()
    return chi2 / (n * (min(ct.shape) - 1))
prox = {}
for attr in ['sex','age_group','foreign']:
    prox[attr] = dict(sorted({f: round(float(np.sqrt(cv(df[attr], df[f]))),3) for f in feats}.items(), key=lambda x:-x[1])[:4])
res['proxy_cramers_v_top4'] = prox
json.dump(res, open(out, 'w'), indent=1)
for k,v in res.items():
    if k.startswith('proxy'): print(k, v); continue
    print(k, v['test'])
    for a in ['sex','age_group']: print('  ', a, {g:(d['approval_rate'],d['tpr_good_approved']) for g,d in v[a]['by_group'].items()}, {s:x['value'] for s,x in v[a]['summary'].items()})
