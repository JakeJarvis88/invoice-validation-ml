import numpy as np, pandas as pd, json
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, precision_recall_curve)
from sklearn.inspection import permutation_importance

rng = np.random.default_rng(42)
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data")

# ---------- 1. Synthetic invoice-line data ----------
rows = []
contracts = 4; staff_per = 50; months = 24
cats = {"PM":86.0,"MA1":59.0,"MA3":75.0,"MA3TS":80.0,"AC2":56.0,"AC3":59.5,"AC3TS":63.0,"SME":110.0}
catlist = list(cats)
for c in range(contracts):
    for s in range(staff_per):
        cat = rng.choice(catlist, p=[.06,.12,.30,.16,.12,.12,.07,.05])
        base_rate = cats[cat]*rng.uniform(.97,1.03)
        sub = rng.random() < .15
        typical = rng.uniform(.85, 1.0)
        exp_analyst = rng.integers(2, 60)
        prev_flag = 0
        funding = rng.uniform(80_000, 260_000)
        for m in range(months):
            month_of_year = (m + 10) % 12 + 1          # starts in October
            transition = int(m in (11, 12))             # option-year transition
            fy_end = int(month_of_year == 9)
            workdays = rng.choice([20,21,22,23])
            std = workdays*8
            hours = max(0, rng.normal(std*typical, 8))
            hours = round(hours/2)*2
            hist = std*typical
            rate = base_rate*(1.03 if m >= 12 else 1.0)   # escalated rate in OY
            contract_rate = rate
            clin_match = 1; holiday = 0; days_pop = -rng.integers(30, 330)
            err = 0
            # ---- legitimate oddities (look suspicious but are fine) ----
            if rng.random() < .03: clin_match = 0               # approved cross-CLIN exception
            if rng.random() < .04: holiday = 8                    # approved holiday work
            if rng.random() < .05: hours = min(std+16, hours+rng.integers(8,24))  # approved surge
            # ---- injected errors ----
            r = rng.random()
            p = .07 + .05*transition + .03*fy_end + (.03 if exp_analyst < 12 else 0) + .02*prev_flag
            if r < p:
                etype = rng.choice(["clin","rate","hours","holiday","funding","pop","hidden"],
                                   p=[.18,.20,.18,.10,.14,.08,.12])
                err = 1
                if etype == "clin": clin_match = 0
                elif etype == "rate": rate *= rng.choice([1/1.03, 1.03, 1.10, 0.90]) if m >= 12 else rng.choice([1.03, 1.01, 0.97])
                elif etype == "hours": hours += rng.choice([8, 16, 24, 40])
                elif etype == "holiday": holiday = 8
                elif etype == "funding": funding = hours*rate*rng.uniform(.4, .95)
                elif etype == "pop": days_pop = rng.integers(1, 20)
                # 'hidden' = error not visible in these features (e.g., wrong person's timesheet)
            amount = hours*rate
            remaining = max(funding, 1.0)
            pct_used = amount/remaining
            rows.append(dict(contract=f"C{c+1}", labor_cat=cat, month_index=m,
                hours_billed=hours, standard_hours=std, hours_ratio=hours/std,
                hours_vs_6mo_avg=(hours-hist)/hist, rate_variance_pct=(rate-contract_rate)/contract_rate*100,
                clin_labor_match=clin_match, holiday_hours_billed=holiday,
                pct_remaining_funding_used=pct_used, days_past_pop_end=days_pop,
                is_subcontractor=int(sub), transition_month=transition, fy_end_month=fy_end,
                analyst_experience_months=exp_analyst, line_amount=amount,
                prior_month_flagged=prev_flag, true_error=err))
            prev_flag = err
            funding = max(funding - amount, 0) + (rng.uniform(60_000,150_000) if rng.random()<.12 else 0)

df = pd.DataFrame(rows)
# QC labels with noise: some errors missed, a few false alarms
lab = df.true_error.copy()
miss = (lab==1) & (rng.random(len(df)) < .04)
fa = (lab==0) & (rng.random(len(df)) < .005)
lab[miss] = 0; lab[fa] = 1
df["qc_flagged"] = lab
df.drop(columns=["true_error"]).to_csv(f"{OUT}/synthetic_invoice_lines.csv", index=False)

features = ["hours_billed","hours_ratio","hours_vs_6mo_avg","rate_variance_pct","clin_labor_match",
    "holiday_hours_billed","pct_remaining_funding_used","days_past_pop_end","is_subcontractor",
    "transition_month","fy_end_month","analyst_experience_months","line_amount","prior_month_flagged"]
X = df[features]; y = df.qc_flagged
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=42)

models = {
 "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
 "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, class_weight="balanced", random_state=42),
 "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced_subsample", random_state=42, n_jobs=-1),
 "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=3, class_weight="balanced", probability=True, random_state=42)),
}
skf = StratifiedKFold(5, shuffle=True, random_state=42)
res = {}; curves = {}; fitted = {}
for name, mdl in models.items():
    cvf1 = cross_val_score(mdl, Xtr, ytr, cv=skf, scoring="f1")
    mdl.fit(Xtr, ytr); fitted[name]=mdl
    proba = mdl.predict_proba(Xte)[:,1]; pred = (proba>=.5).astype(int)
    res[name] = dict(accuracy=accuracy_score(yte,pred), precision=precision_score(yte,pred),
        recall=recall_score(yte,pred), f1=f1_score(yte,pred), roc_auc=roc_auc_score(yte,proba),
        pr_auc=average_precision_score(yte,proba), cv_f1_mean=cvf1.mean(), cv_f1_std=cvf1.std(),
        cm=confusion_matrix(yte,pred).tolist())
    p,r,_ = precision_recall_curve(yte, proba); curves[name]=(r.tolist(),p.tolist())

# Isolation Forest (unsupervised baseline)
iso = make_pipeline(StandardScaler(), IsolationForest(n_estimators=400, contamination=float(ytr.mean()), random_state=42))
iso.fit(Xtr)
score = -iso.decision_function(Xte); pred = (iso.predict(Xte)==-1).astype(int)
res["Isolation Forest (unsupervised)"] = dict(accuracy=accuracy_score(yte,pred), precision=precision_score(yte,pred),
    recall=recall_score(yte,pred), f1=f1_score(yte,pred), roc_auc=roc_auc_score(yte,score),
    pr_auc=average_precision_score(yte,score), cv_f1_mean=None, cv_f1_std=None, cm=confusion_matrix(yte,pred).tolist())
p,r,_ = precision_recall_curve(yte, score); curves["Isolation Forest (unsupervised)"]=(r.tolist(),p.tolist())

# Threshold tuning for Random Forest via CV on training data (max F2 -> favors recall)
rf = models["Random Forest"]
cvp = cross_val_predict(RandomForestClassifier(**rf.get_params()), Xtr, ytr, cv=skf, method="predict_proba")[:,1]
best=None
for t in np.arange(.15,.61,.05):
    pr = precision_score(ytr,cvp>=t); rc = recall_score(ytr,cvp>=t)
    f2 = 5*pr*rc/(4*pr+rc) if pr+rc else 0
    if best is None or f2>best[1]: best=(round(t,2),f2)
t=best[0]; proba = rf.predict_proba(Xte)[:,1]; pred=(proba>=t).astype(int)
res["Random Forest (tuned threshold)"] = dict(threshold=t, accuracy=accuracy_score(yte,pred), precision=precision_score(yte,pred),
    recall=recall_score(yte,pred), f1=f1_score(yte,pred), roc_auc=roc_auc_score(yte,proba), pr_auc=average_precision_score(yte,proba),
    cm=confusion_matrix(yte,pred).tolist())

pi = permutation_importance(rf, Xte, yte, scoring="average_precision", n_repeats=20, random_state=42, n_jobs=-1)
imp = sorted(zip(features, pi.importances_mean, pi.importances_std), key=lambda z:-z[1])
lr = models["Logistic Regression"][-1]
coefs = dict(zip(features, lr.coef_[0]))

summary = dict(n_rows=len(df), positive_rate=float(y.mean()), n_train=len(Xtr), n_test=len(Xte),
    test_positives=int(yte.sum()), hidden_error_share=float(((df.true_error==1)&(df.clin_labor_match==1)).mean()),
    results=res, importance=[(f,float(m),float(s)) for f,m,s in imp], lr_coefs={k:float(v) for k,v in coefs.items()})
json.dump(summary, open(os.path.join(ROOT, "results", "results.json"),"w"), indent=1, default=float)
json.dump(curves, open(os.path.join(ROOT, "results", "curves.json"),"w"))
print(json.dumps({k:{m:(round(v,3) if isinstance(v,float) else v) for m,v in d.items()} for k,d in res.items()}, indent=1))
print("rows",len(df),"pos rate",round(y.mean(),3),"test pos",int(yte.sum()))
for f,m,s in imp: print(f, round(m,4), round(s,4))
