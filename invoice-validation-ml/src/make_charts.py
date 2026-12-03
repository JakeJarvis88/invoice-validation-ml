import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT=os.path.join(ROOT,"figures")
d=json.load(open(os.path.join(ROOT,"results","results.json"))); cur=json.load(open(os.path.join(ROOT,"results","curves.json")))
S=["#2a78d6","#eb6834","#1baf7a","#eda100","#e87ba4"]
SURF="#fcfcfb"; T1="#0b0b0b"; T2="#52514e"; GRID="#e4e3df"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.edgecolor":GRID,"axes.labelcolor":T2,
 "xtick.color":T2,"ytick.color":T2,"figure.facecolor":SURF,"axes.facecolor":SURF,"axes.titlecolor":T1,
 "axes.titlesize":14,"axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False})
R=d["results"]
names=["Logistic Regression","Decision Tree","Random Forest","SVM (RBF)","Isolation Forest (unsupervised)"]
short=["Logistic\nRegression","Decision\nTree","Random\nForest","SVM\n(RBF)","Isolation Forest\n(unsupervised)"]

# 1 metrics comparison
mets=[("precision","Precision"),("recall","Recall"),("f1","F1"),("pr_auc","PR-AUC")]
fig,ax=plt.subplots(figsize=(11,5.6)); x=np.arange(len(names)); w=.19
for i,(k,lab) in enumerate(mets):
    vals=[R[n][k] for n in names]
    b=ax.bar(x+(i-1.5)*w, vals, w, color=S[i], label=lab, edgecolor=SURF, linewidth=2)
for j,n in enumerate(names):
    if n=="Random Forest": ax.annotate("Best F1 and PR-AUC", (j, max(R[n][k] for k,_ in mets)+.04), ha="center", color=T1, fontsize=10)
ax.set_xticks(x, short); ax.set_ylim(0,1); ax.set_ylabel("Score (test set, 0.5 threshold)")
ax.yaxis.grid(True,color=GRID,linewidth=.8); ax.set_axisbelow(True)
ax.set_title("Model comparison: flagging invoice-line errors", loc="left")
ax.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0,1.0), labelcolor=T1)
fig.text(.01,.01,"Synthetic dataset: 4,800 invoice lines, 8.4% flagged by QC. Test set = 1,200 lines (100 errors).",color=T2,fontsize=9)
fig.tight_layout(rect=(0,.03,1,1)); fig.savefig(f"{OUT}/1_model_comparison.png",dpi=200); plt.close()

# 2 PR curves
fig,ax=plt.subplots(figsize=(8.5,6))
for i,n in enumerate(names):
    r,p=cur[n]; ax.plot(r,p,color=S[i],linewidth=2,label=f"{n.replace(' (unsupervised)','')} (PR-AUC {R[n]['pr_auc']:.2f})")
ax.axhline(d["positive_rate"],color=T2,linestyle="--",linewidth=1); ax.text(.01,d["positive_rate"]-.045,"Random guessing (8.4%)",ha="left",color=T2,fontsize=9)
t=R["Random Forest (tuned threshold)"]; ax.plot(t["recall"],t["precision"],"o",ms=9,color=S[2],mec=SURF,mew=2)
ax.annotate(f"Selected operating point\nthreshold {t['threshold']}: recall {t['recall']:.2f}, precision {t['precision']:.2f}",
            (t["recall"],t["precision"]),(t["recall"]-.42,t["precision"]+.25),color=T1,fontsize=9.5,
            arrowprops=dict(arrowstyle="-",color=T2,lw=1))
ax.set_xlim(0,1); ax.set_ylim(0,1.02); ax.set_xlabel("Recall (share of real errors caught)"); ax.set_ylabel("Precision (share of flags that are real errors)")
ax.grid(True,color=GRID,linewidth=.8); ax.set_axisbelow(True)
ax.set_title("Precision-recall curves (test set)",loc="left"); ax.legend(frameon=False,fontsize=9.5,loc="upper right",labelcolor=T1)
fig.tight_layout(); fig.savefig(f"{OUT}/2_precision_recall_curves.png",dpi=200); plt.close()

# 3 confusion matrix
cm=np.array(t["cm"]); fig,ax=plt.subplots(figsize=(6.4,5.4))
ax.imshow(np.log1p(cm),cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b",["#e8f1fb","#2a78d6","#0d3b73"]))
lab=[["Correctly passed","False alarm\n(extra review)"],["Missed error","Caught error"]]
for i in range(2):
    for j in range(2):
        c="white" if np.log1p(cm[i,j])>4 else T1
        ax.text(j,i,f"{cm[i,j]:,}\n{lab[i][j]}",ha="center",va="center",color=c,fontsize=11)
ax.set_xticks([0,1],["Predicted OK","Predicted error"]); ax.set_yticks([0,1],["Actual OK","Actual error"])
for s in ax.spines.values(): s.set_visible(False)
ax.set_title(f"Final model: Random Forest, threshold {t['threshold']}",loc="left",fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUT}/3_confusion_matrix_final_model.png",dpi=200); plt.close()

# 4 feature importance
imp=[x for x in d["importance"]][:10][::-1]
pretty={"rate_variance_pct":"Billed rate vs. contract rate (%)","days_past_pop_end":"Days past period of performance",
 "clin_labor_match":"CLIN matches labor category","pct_remaining_funding_used":"% of remaining funding used",
 "hours_vs_6mo_avg":"Hours vs. 6-month average","hours_ratio":"Hours vs. standard month","holiday_hours_billed":"Holiday hours billed",
 "line_amount":"Line amount ($)","analyst_experience_months":"Analyst experience (months)","hours_billed":"Hours billed"}
fig,ax=plt.subplots(figsize=(9,5.6))
ax.barh([pretty.get(f,f) for f,_,_ in imp],[m for _,m,_ in imp],color=S[0],edgecolor=SURF,linewidth=2,height=.7)
for k,(f,m,s) in enumerate(imp): ax.text(m+.002,k,f"{m:.3f}",va="center",color=T2,fontsize=9)
ax.xaxis.grid(True,color=GRID,linewidth=.8); ax.set_axisbelow(True)
ax.set_xlabel("Drop in PR-AUC when the feature is shuffled")
ax.set_title("What drives the Random Forest's flags (top 10)",loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/4_feature_importance.png",dpi=200); plt.close()
print("ok")
