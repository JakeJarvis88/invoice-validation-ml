import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, json
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score
df=pd.read_csv(os.path.join(ROOT,'data','synthetic_invoice_lines.csv'))
features = ["hours_billed","hours_ratio","hours_vs_6mo_avg","rate_variance_pct","clin_labor_match",
    "holiday_hours_billed","pct_remaining_funding_used","days_past_pop_end","is_subcontractor",
    "transition_month","fy_end_month","analyst_experience_months","line_amount","prior_month_flagged"]
X=df[features]; y=df.qc_flagged
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=42)
skf=StratifiedKFold(5,shuffle=True,random_state=42)
rf=RandomForestClassifier(n_estimators=400,min_samples_leaf=3,class_weight="balanced_subsample",random_state=42,n_jobs=-1)
cvp=cross_val_predict(rf,Xtr,ytr,cv=skf,method="predict_proba")[:,1]
rows=[]
for t in np.round(np.arange(.10,.61,.05),2):
    p=precision_score(ytr,cvp>=t,zero_division=0); r=recall_score(ytr,cvp>=t)
    f2=5*p*r/(4*p+r) if p+r else 0
    rows.append(dict(threshold=float(t),precision=p,recall=r,f2=f2,pct_flagged=float((cvp>=t).mean())))
print(pd.DataFrame(rows).round(3).to_string(index=False))
json.dump(rows,open(os.path.join(ROOT,'results','threshold_sweep_cv.json'),'w'),indent=1)

# ---- chart ----
import json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows=json.load(open(os.path.join(ROOT,'results','threshold_sweep_cv.json')))
S=["#2a78d6","#eb6834","#1baf7a"]; SURF="#fcfcfb"; T1="#0b0b0b"; T2="#52514e"; GRID="#e4e3df"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.edgecolor":GRID,"axes.labelcolor":T2,
 "xtick.color":T2,"ytick.color":T2,"figure.facecolor":SURF,"axes.facecolor":SURF,"axes.titlecolor":T1,
 "axes.titlesize":14,"axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False})
t=[r["threshold"] for r in rows]
fig,ax=plt.subplots(figsize=(9.5,5.6))
for (k,lab),c in zip([("recall","Recall (errors caught)"),("precision","Precision (flags that are real errors)"),("pct_flagged","Share of lines flagged for review")],S):
    ax.plot(t,[r[k] for r in rows],color=c,lw=2,marker="o",ms=5,label=lab)
sel=[r for r in rows if abs(r["threshold"]-0.25)<1e-9][0]
ax.axvline(0.25,color=T2,ls="--",lw=1)
ax.annotate(f"Chosen: 0.25 (highest F2 = {sel['f2']:.2f})\nrecall {sel['recall']:.0%}, {sel['pct_flagged']:.0%} of lines flagged",
            (0.25,0.93),(0.29,0.93),va="center",color=T1,fontsize=10)
ax.annotate("Default 0.5:\nrecall only 44%",(0.5,0.439),(0.525,0.19),color=T1,fontsize=9.5,arrowprops=dict(arrowstyle="-",color=T2,lw=1))
ax.set_xlim(0.08,0.62); ax.set_ylim(0,1); ax.set_xlabel("Decision threshold (probability needed to flag a line)")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.grid(True,color=GRID,lw=.8); ax.set_axisbelow(True)
ax.set_title("Lowering the threshold to 0.25 catches far more errors for modest extra review",loc="left",fontsize=12.5)
ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(0.6,0.15),labelcolor=T1,fontsize=9.5)
fig.text(.01,.01,"Random Forest, 5-fold cross-validation on the 3,600 training lines (threshold chosen before touching the test set).",color=T2,fontsize=8.5)
fig.tight_layout(rect=(0,.03,1,1))
fig.savefig(os.path.join(ROOT,'figures','5_threshold_tradeoff.png'),dpi=200)
