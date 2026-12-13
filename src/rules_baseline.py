"""Compare the Random Forest against a simple rules checklist, and check
how sensitive the Random Forest is to the number of trees.

Run from the repo root:  python src/rules_baseline.py
Writes results/rules_baseline.json
"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

FEATURES = ["hours_billed", "hours_ratio", "hours_vs_6mo_avg", "rate_variance_pct", "clin_labor_match",
            "holiday_hours_billed", "pct_remaining_funding_used", "days_past_pop_end", "is_subcontractor",
            "transition_month", "fy_end_month", "analyst_experience_months", "line_amount", "prior_month_flagged"]

df = pd.read_csv("data/synthetic_invoice_lines.csv")
X, y = df[FEATURES], df.qc_flagged
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=42)


def checklist(d, hours_spike=None):
    """Flag a line if it fails any of the checks an analyst would write as rules."""
    flag = ((d.rate_variance_pct.abs() > 0.01)        # billed rate != contract rate
            | (d.clin_labor_match == 0)               # labor category not on this CLIN
            | (d.pct_remaining_funding_used > 1)      # line exceeds remaining funding
            | (d.days_past_pop_end > 0)               # billed after period of performance
            | (d.holiday_hours_billed > 0))           # holiday hours billed
    if hours_spike is not None:
        flag |= d.hours_vs_6mo_avg > hours_spike      # hours well above person's 6-month average
    return flag.astype(int).values


rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced_subsample",
                            random_state=42, n_jobs=-1).fit(Xtr, ytr)
proba = rf.predict_proba(Xte)[:, 1]
order = np.argsort(-proba)
yv = yte.values


def rf_top(k):
    return int(yv[order[:k]].sum())


def overlap(rule_flags, k):
    """How many errors each method catches that the other misses, at the same workload."""
    rf_flags = np.zeros(len(yv), int); rf_flags[order[:k]] = 1
    err = yv == 1
    return {"both": int((err & (rf_flags == 1) & (rule_flags == 1)).sum()),
            "rf_only": int((err & (rf_flags == 1) & (rule_flags == 0)).sum()),
            "rules_only": int((err & (rf_flags == 0) & (rule_flags == 1)).sum()),
            "neither": int((err & (rf_flags == 0) & (rule_flags == 0)).sum())}


out = {"test_lines": int(len(yte)), "test_errors": int(yv.sum()), "comparisons": []}
for name, spike in [("Rules checklist (5 checks)", None), ("Rules checklist + hours >10% over 6-mo avg", 0.10)]:
    f = checklist(Xte, spike)
    k, caught = int(f.sum()), int(((f == 1) & (yv == 1)).sum())
    out["comparisons"].append({"method": name, "lines_flagged": k, "errors_caught": caught,
                               "precision": round(caught / k, 3),
                               "rf_errors_caught_reviewing_same_number_of_lines": rf_top(k),
                               "rf_precision_same_number_of_lines": round(rf_top(k) / k, 3),
                               "error_overlap_same_workload": overlap(f, k)})
f = (proba >= 0.25).astype(int)
out["random_forest_threshold_0.25"] = {"lines_flagged": int(f.sum()), "errors_caught": int(((f == 1) & (yv == 1)).sum()),
                                       "error_rate_flagged": round(float(yv[f == 1].mean()), 3),
                                       "error_rate_not_flagged": round(float(yv[f == 0].mean()), 3)}

cv = StratifiedKFold(5, shuffle=True, random_state=42)
out["tree_count_cv_pr_auc"] = {}
for n in [100, 200, 400, 800]:
    m = RandomForestClassifier(n_estimators=n, min_samples_leaf=3, class_weight="balanced_subsample",
                               random_state=42, n_jobs=-1)
    s = cross_val_score(m, Xtr, ytr, cv=cv, scoring="average_precision")
    out["tree_count_cv_pr_auc"][n] = round(float(s.mean()), 3)

json.dump(out, open("results/rules_baseline.json", "w"), indent=2)
print(json.dumps(out, indent=2))
