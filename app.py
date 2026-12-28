"""Local-only educational dashboard; run after python train.py."""
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from model import ROOT, FEATURES
st.set_page_config(page_title="Campaign Intelligence | ML Lab",page_icon="📈",layout="wide")
st.title("Campaign Intelligence")
st.caption("Bank marketing | Temporal evaluation | Explainable classification")
st.info("Educational retrospective on anonymized historical data. Not a credit, eligibility or live marketing decision system.")
out=ROOT/"artifacts"
if not (out/"metrics.json").exists() or not (out/"model.joblib").exists():
    st.warning("Run python download_data.py and python train.py first.")
    st.stop()
@st.cache_resource
def load_model():
    return joblib.load(out/"model.joblib")
report=json.loads((out/"metrics.json").read_text(encoding="utf-8"))
bundle=load_model()
t=report["test"]
c1,c2,c3,c4=st.columns(4)
c1.metric("Selected",report["selected_model"])
c2.metric("Holdout AP",f"{t['average_precision']:.3f}")
c3.metric("Holdout ROC-AUC",f"{t['roc_auc']:.3f}")
c4.metric("Holdout F1",f"{t['f1']:.3f}")
overview,evaluation,explain,demo=st.tabs(["Data & methodology","Evaluation","Feature importance","Scenario lab"])
with overview:
    st.subheader("Time-ordered split")
    st.dataframe(pd.DataFrame(report["split"]).T,width="stretch")
    st.bar_chart(pd.DataFrame(report["split"]).T["positive_rate"])
    st.markdown("The source orders records by date. We train on the first 70%, select model and threshold on the next 15%, and evaluate once on the last 15%. Positive rates may drift over time.")
    st.markdown("**Leakage guard:** call duration, contact type and current-campaign count are excluded. Demographics are also omitted; remaining features are not guaranteed fair. Check data availability at scoring time.")
with evaluation:
    st.subheader("Validation model comparison")
    df=pd.DataFrame(report["validation"]).T.drop(columns=["confusion_matrix"])
    st.dataframe(df,width="stretch")
    st.bar_chart(df["average_precision"])
    st.subheader("Final holdout")
    st.dataframe(pd.DataFrame({"Selected model":t,"Majority baseline":report["test_baseline"]}).drop(index="confusion_matrix"),width="stretch")
    l,r=st.columns(2); l.image(str(out/"precision_recall.png")); r.image(str(out/"confusion_matrix.png"))
with explain:
    st.image(str(out/"feature_importance.png"))
    st.markdown("Permutation importance measures loss of validation AP when a feature is shuffled. It is global, not causal; correlated features can share importance.")
with demo:
    st.subheader("Single fictional pre-call scenario")
    st.caption("Use illustrative values, never real customer information.")
    a,b,c=st.columns(3)
    balance=a.number_input("Account balance (EUR)",-10000,100000,1000)
    pdays=a.number_input("Days since previous campaign (-1 = none)",-1,900,-1)
    previous=a.number_input("Previous contacts",0,100,0)
    day=b.number_input("Planned day of month",1,31,15)
    month=b.selectbox("Planned month",["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"],index=4)
    poutcome=b.selectbox("Previous campaign outcome",["unknown","failure","other","success"])
    default=c.selectbox("Credit default",["no","yes"]); housing=c.selectbox("Housing loan",["no","yes"]); loan=c.selectbox("Personal loan",["no","yes"])
    row=pd.DataFrame([dict(balance=balance,pdays=pdays,previous=previous,day=day,default=default,housing=housing,loan=loan,poutcome=poutcome,month=month)])[FEATURES]
    value=float(bundle["model"].predict_proba(row)[0,1])
    threshold=st.slider("Illustrative decision threshold",0.01,0.99,float(bundle["threshold"]),.01)
    st.metric("Estimated subscription score",f"{value:.1%}")
    st.progress(value)
    st.write("Positive scenario" if value>=threshold else "Negative scenario")
    st.caption("Probability estimates are not guaranteed calibrated; this slider does not change the saved evaluation.")
