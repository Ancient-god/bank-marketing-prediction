"""Run end-to-end training; test set is reserved until selection is frozen."""
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import PrecisionRecallDisplay, ConfusionMatrixDisplay
from model import ROOT, FEATURES, candidates, load_data, temporal_split, make_pipeline, metrics, threshold_for_f1
def main():
    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    X,y = load_data()
    (xt,yt),(xv,yv),(xs,ys) = temporal_split(X,y)
    models, validation = {}, {}
    for name, estimator in candidates().items():
        pipe = make_pipeline(estimator).fit(xt,yt)
        models[name] = pipe
        p = pipe.predict_proba(xv)[:,1]
        t = .5 if name.startswith("Dummy") else threshold_for_f1(yv,p)
        validation[name] = metrics(yv,p,t)
        print(name, "validation AP", round(validation[name]["average_precision"],4))
    selectable = [n for n in models if not n.startswith("Dummy")]
    name = max(selectable,key=lambda n: validation[n]["average_precision"])
    pipe = models[name]
    threshold = validation[name]["threshold"]
    # No threshold adjustment or feature selection from final holdout.
    score = pipe.predict_proba(xs)[:,1]
    results = metrics(ys,score,threshold)
    base_score = models["Dummy (prior)"].predict_proba(xs)[:,1]
    baseline = metrics(ys,base_score,.5)
    perm = permutation_importance(pipe,xv,yv,scoring="average_precision",n_repeats=5,random_state=42,n_jobs=1)
    importance = sorted([{"feature":f,"mean":float(m),"std":float(s)} for f,m,s in zip(FEATURES,perm.importances_mean,perm.importances_std)],key=lambda r:r["mean"],reverse=True)
    splits = {k:{"rows":len(v),"positive_rate":float(v.mean())} for k,v in [("train",yt),("validation",yv),("test",ys)]}
    report = {"selected_model":name,"rows":len(y),"features":FEATURES,"split":splits,
        "validation":validation,"test":results,"test_baseline":baseline,
        "validation_permutation_importance":importance,"data_source":"UCI Bank Marketing, bank-full.csv",
        "model_selection":"Highest validation average precision; validation F1 threshold (0.01–0.99)."}
    (out/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    joblib.dump({"model":pipe,"threshold":threshold},out/"model.joblib")
    fig,ax=plt.subplots(figsize=(6,4))
    PrecisionRecallDisplay.from_predictions(ys,score,name=name,ax=ax)
    ax.axhline(ys.mean(),color="gray",ls="--",label="Positive prevalence")
    ax.legend(); ax.set_title("Held-out precision–recall"); fig.tight_layout(); fig.savefig(out/"precision_recall.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4))
    ConfusionMatrixDisplay(np.asarray(results["confusion_matrix"]),display_labels=["No","Yes"]).plot(ax=ax,cmap="Blues",colorbar=False)
    ax.set_title("Held-out confusion matrix"); fig.tight_layout(); fig.savefig(out/"confusion_matrix.png",dpi=150); plt.close(fig)
    frame=pd.DataFrame(importance).sort_values("mean")
    fig,ax=plt.subplots(figsize=(7,4))
    ax.barh(frame.feature,frame["mean"],xerr=frame["std"],color="#087F8C")
    ax.set_xlabel("Decrease in validation average precision"); ax.set_title("Permutation importance (validation)")
    fig.tight_layout(); fig.savefig(out/"feature_importance.png",dpi=150); plt.close(fig)
    print(json.dumps({"selected":name,"test":results,"baseline":baseline},indent=2))
if __name__=="__main__":
    main()
