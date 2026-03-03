"""
app.py
------
Streamlit UI for the Housing Automated Valuation Model.

Uses the best regularised model saved by train.py (Optuna-tuned tree ensembles
with explicit regularisation: max_depth, min_samples_leaf, max_features,
ccp_alpha, reg_alpha/reg_lambda, gamma etc.) for predictions.

Run locally:
    streamlit run src/app.py
"""

import os
import sys

import streamlit as st

# Ensure src/ siblings (predict, preprocess) are importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import optimize_listing

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Housing AVM",
    page_icon="🏠",
    layout="centered",
)

st.title("🏠 Housing Price Estimator")
st.markdown(
    "Fill in the property specs below and click **Estimate Price** "
    "to get a predicted market value and confidence range."
)
st.divider()

# ── Input form ────────────────────────────────────────────────────────────────
with st.form("property_form"):
    st.subheader("Property Details")

    col1, col2 = st.columns(2)

    with col1:
        area = st.number_input(
            "Area (sq ft)", min_value=100, max_value=50_000,
            value=4_500, step=100,
        )
        bedrooms = st.number_input(
            "Bedrooms", min_value=1, max_value=20, value=3, step=1
        )
        bathrooms = st.number_input(
            "Bathrooms", min_value=1, max_value=20, value=2, step=1
        )
        stories = st.number_input(
            "Stories", min_value=1, max_value=10, value=2, step=1
        )
        parking = st.number_input(
            "Parking spaces", min_value=0, max_value=10, value=1, step=1
        )

    with col2:
        YES_NO = ["Yes", "No"]
        mainroad        = st.selectbox("Main road access",    YES_NO, index=0)
        guestroom       = st.selectbox("Guest room",          YES_NO, index=1)
        basement        = st.selectbox("Basement",            YES_NO, index=0)
        hotwaterheating = st.selectbox("Hot water heating",   YES_NO, index=1)
        airconditioning = st.selectbox("Air conditioning",    YES_NO, index=0)
        prefarea        = st.selectbox("Preferred area",      YES_NO, index=1)

    furnishingstatus = st.selectbox(
        "Furnishing status",
        ["furnished", "semi-furnished", "unfurnished"],
        index=1,
    )

    submitted = st.form_submit_button("Estimate Price", use_container_width=True)

# ── Prediction ────────────────────────────────────────────────────────────────
def yn(val: str) -> str:
    return "true" if val == "Yes" else "false"


if submitted:
    property_dict = {
        "area":             area,
        "bedrooms":         bedrooms,
        "bathrooms":        bathrooms,
        "stories":          stories,
        "mainroad":         yn(mainroad),
        "guestroom":        yn(guestroom),
        "basement":         yn(basement),
        "hotwaterheating":  yn(hotwaterheating),
        "airconditioning":  yn(airconditioning),
        "parking":          parking,
        "prefarea":         yn(prefarea),
        "furnishingstatus": furnishingstatus,
    }

    with st.spinner("Running model…"):
        try:
            result = optimize_listing(property_dict)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

    predicted = result["predicted_price"]
    low       = result["price_band"]["low"]
    high      = result["price_band"]["high"]
    impacts   = result.get("feature_impacts", {})

    st.divider()
    st.subheader("Results")

    # ── Main price ────────────────────────────────────────────────────────────
    st.metric(
        label="Predicted Price",
        value=f"€ {predicted:,.0f}",
    )

    # ── Price band ────────────────────────────────────────────────────────────
    band_col1, band_col2 = st.columns(2)
    band_col1.metric("Confidence Low (10th pct)",  f"€ {low:,.0f}")
    band_col2.metric("Confidence High (90th pct)", f"€ {high:,.0f}")

    # ── Visual spectrum bar ───────────────────────────────────────────────────
    st.markdown("**Price Spectrum**")

    span = high - low if high != low else 1
    marker_pct = max(0.0, min(1.0, (predicted - low) / span)) * 100

    st.markdown(
        f"""
        <div style="position:relative; height:22px; background:linear-gradient(
            to right, #d0e8ff, #1a6fc4); border-radius:8px; margin:6px 0 16px;">
          <div style="position:absolute; left:{marker_pct:.1f}%;
               transform:translateX(-50%); top:-6px;
               font-size:22px; line-height:1;">▼</div>
        </div>
        <div style="display:flex; justify-content:space-between;
             font-size:0.82rem; color:#555; margin-bottom:12px;">
          <span>Low: € {low:,.0f}</span>
          <span>High: € {high:,.0f}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Top feature impacts ───────────────────────────────────────────────────
    if impacts:
        st.markdown("**Top Feature Impacts (SHAP)**")

        # Filter out None, sort by absolute value, take top 10
        valid = {k: v for k, v in impacts.items() if v is not None}
        top = sorted(valid.items(), key=lambda x: abs(x[1]), reverse=True)[:10]

        import pandas as pd
        df_impacts = pd.DataFrame(top, columns=["Feature", "Impact (€)"])
        df_impacts["Impact (€)"] = df_impacts["Impact (€)"].apply(
            lambda v: f"+€ {v:,.0f}" if v >= 0 else f"-€ {abs(v):,.0f}"
        )
        st.dataframe(df_impacts, use_container_width=True, hide_index=True)
