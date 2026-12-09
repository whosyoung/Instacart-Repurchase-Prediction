
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "demo_data"
TEST = ROOT / "demo_data"
RESULTS = ROOT / "results"

methods = ["frequency", "recency", "logistic_regression", "lightgbm"]

st.set_page_config(page_title="Instacart Recommendation", layout="wide")
st.title("Instacart Repurchase Prediction")
st.write("Personalized Top-K Recommendations")

@st.cache_data
def load_data():
    metrics = pd.read_csv(RESULTS / "evaluation_metrics.csv")
    runtime = pd.read_csv(RESULTS / "runtime_summary.csv")
    products = pd.read_parquet(
        DATA / "product_metadata.parquet",
        columns=["product_id", "product_name"]
    )
    return metrics, runtime, products

metrics, runtime, products = load_data()
users = pd.read_parquet(DATA / "features_test.parquet")
users = sorted(users["user_id"].unique().tolist())

tab1, tab2 = st.tabs(["Model Comparison", "User Demo"])

with tab1:
    st.header("Model Performance")

    k = st.selectbox("Top K", [5, 10, 20], index=1)
    st.dataframe(metrics[metrics["k"] == k], hide_index=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Precision@K")
        st.line_chart(metrics.pivot(
            index="k", columns="method", values="precision"
        ))

    with col2:
        st.subheader("Recall@K")
        st.line_chart(metrics.pivot(
            index="k", columns="method", values="recall"
        ))

    st.subheader("Test Runtime")
    st.bar_chart(runtime.set_index("method")["total"])
    st.caption("Runtime includes prediction and export, not training.")

with tab2:
    st.header("Personalized Recommendation Demo")

    with st.form("user_demo"):
        uid = st.selectbox("User ID", users,
                   index=users.index(134817) if 134817 in users else 0)
        method = st.selectbox("Recommendation Method", methods, index=3)
        k = st.selectbox("Number of Recommendations", [5, 10, 20], index=1)
        show = st.form_submit_button("Show Recommendations")

    if show:
        filt = [("user_id", "==", int(uid))]

        past = pd.read_parquet(
            DATA / "features_test.parquet",
            columns=["product_id", "up_purchase_count"],
            filters=filt
        )

        rec = pd.read_parquet(
            TEST / f"{method}_topk.parquet",
            filters=filt + [("k", "==", k)]
        )

        actual = pd.read_parquet(
            DATA / "target_order_items_test.parquet",
            filters=filt
        )

        if rec.empty:
            st.warning("User not found in the test set.")
        else:
            st.metric("Correct Recommendations", f"{rec['label'].sum()} / {k}")

            st.subheader("Purchase History")
            past = past.nlargest(10, "up_purchase_count")
            st.dataframe(past.merge(products, on="product_id")[
                ["product_name", "up_purchase_count"]
            ], hide_index=True)

            st.subheader(f"Top {k} Recommendations")
            rec = rec.merge(products, on="product_id").sort_values("rank")
            st.dataframe(rec[["rank", "product_name", "label"]],
                         hide_index=True)

            st.subheader("Actual Next Order")
            st.dataframe(actual.merge(products, on="product_id")[
                ["product_name", "is_in_candidates"]
            ], hide_index=True)
