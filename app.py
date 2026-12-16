"""Streamlit entry point for the internship demonstration."""
import pandas as pd
import streamlit as st
from model import CASES, estimate, run_model

st.set_page_config(page_title="Credit Risk Assessment", page_icon="📊", layout="wide")
st.title("Credit Risk Assessment")
st.caption("CODTECH DATA SCIENCE INTERNSHIP  ·  TASK 02")
st.info("Educational demonstration only. Do not use for lending decisions. Use the fictional examples or hypothetical numbers, not anyone's financial records.")

@st.cache_resource
def startup():
    return run_model()

model, metrics, matrix = startup()
demo, evaluation = st.tabs(["Try an example", "See held-out evaluation"])
with demo:
    st.subheader("Explore a hypothetical credit-card account")
    selected = st.selectbox("Example", list(CASES))
    limit, status, bill, payment = CASES[selected]
    left, right = st.columns(2)
    with left:
        limit = st.number_input("Credit limit (NT$)", min_value=0, value=limit, step=1000, key=selected + "limit")
        status = st.selectbox("Recorded repayment status", list(range(-2, 10)), index=status + 2,
                              key=selected + "status", help="Positive values represent months of delay. −2, −1 and 0 are non-positive source codes; −1 means paid duly.")
    with right:
        bill = st.number_input("Latest statement amount (NT$)", value=bill, step=100, key=selected + "bill",
                               help="Negative values can represent account credits.")
        payment = st.number_input("Latest payment amount (NT$)", min_value=0, value=payment, step=100,
                                  key=selected + "payment")
    score = estimate(model, [limit, status, bill, payment])
    st.metric("Model-estimated default score", f"{score:.1%}")
    st.caption("The score is not a calibrated prediction for a real person and is not a lending recommendation.")
with evaluation:
    st.subheader("How much does the model learn?")
    st.write("The model is trained on 24,000 historical examples and evaluated on a separate stratified set of 6,000. The baseline always predicts no default. Class metrics use the 0.50 threshold.")
    st.dataframe(pd.DataFrame(metrics).T.round(3))
    st.subheader("Confusion matrix at threshold 0.50")
    st.dataframe(pd.DataFrame(matrix, index=["Actual no default", "Actual default"],
                              columns=["Predicted no default", "Predicted default"]))
    st.markdown("[Dataset: UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) · Historical Taiwanese data; not representative of today's populations.")
