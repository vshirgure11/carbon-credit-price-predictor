import json
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.config import (
    COUNTRY_MULT, DATA_PATH, METRICS_PATH, MODEL_PATH, PROJECT_TYPES, STANDARD_MULT,
)

st.set_page_config(page_title="Carbon Credit Price Predictor", page_icon="🌱", layout="wide")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #ffffff; color: #1a1a1a; }
[data-testid="stSidebar"] { background: #1a4731; }
[data-testid="stSidebar"] * { color: white !important; }
[data-testid="stSidebar"] .stSelectbox > div > div { background: #2d6a4f; border: 1px solid #52b788; }
.stTabs [data-baseweb="tab"] { color: #1a1a1a !important; font-weight: 500; }
.stTabs [data-baseweb="tab"][aria-selected="true"] { color: #1a4731 !important; border-bottom: 2px solid #1a4731; }
p, h1, h2, h3, h4, label, div { color: #1a1a1a; }
.header-box {
    background: linear-gradient(135deg, #1a4731 0%, #2d6a4f 100%);
    padding: 2rem; border-radius: 12px; margin-bottom: 1.5rem;
}
.badge {
    background: rgba(255,255,255,0.15); border: 1px solid rgba(255,255,255,0.3);
    padding: 0.3rem 0.8rem; border-radius: 20px; font-size: 0.8rem;
    display: inline-block; margin: 0.2rem; color: white !important;
}
.badge span { color: #74c69d !important; font-weight: bold; }
.metric-card {
    background: white; border-radius: 10px; padding: 1.2rem;
    border-left: 4px solid #2d6a4f;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08); margin-bottom: 1rem;
}
.metric-card h3 { color: #666 !important; font-size: 0.7rem; text-transform: uppercase;
    letter-spacing: 1px; margin: 0 0 0.3rem 0; }
.metric-card h2 { color: #1a4731 !important; font-size: 1.6rem; font-weight: bold; margin: 0; }
.metric-card p { color: #888 !important; font-size: 0.72rem; margin: 0.2rem 0 0 0; }
.section-label {
    font-size: 0.65rem; text-transform: uppercase; letter-spacing: 2px;
    font-weight: bold; margin: 1rem 0 0.4rem 0; color: #74c69d !important;
}
.ref-box {
    background: rgba(255,255,255,0.1); border-radius: 8px;
    padding: 0.8rem; margin-top: 0.5rem;
}
.ref-box p { margin: 0.2rem 0; font-size: 0.8rem; color: #a8d5b5 !important; }
.ref-box span { color: white !important; font-weight: bold; }
.section-title {
    font-size: 0.75rem; text-transform: uppercase; letter-spacing: 2px;
    font-weight: bold; color: #2d6a4f !important; margin: 1rem 0 0.5rem 0;
    border-bottom: 2px solid #2d6a4f; padding-bottom: 0.3rem;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_data
def load_metrics():
    with open(METRICS_PATH) as f:
        return json.load(f)

model, data, metrics = load_model(), load_data(), load_metrics()

# ── HEADER ───────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="header-box">
    <div style="font-size:0.7rem;color:#74c69d;letter-spacing:2px;margin-bottom:0.5rem;">
        🌱 CARBON MARKETS · ML PRICE ENGINE
    </div>
    <h1 style="margin:0 0 0.5rem 0;font-size:2rem;color:white !important;">
        Carbon Credit Price Predictor</h1>
    <p style="color:#a8d5b5;margin:0 0 1rem 0;font-size:0.85rem;">
        Machine-learning model trained on a synthetic dataset reflecting real market dynamics.
        Prices are <em>illustrative</em> — not market quotes or financial advice.
    </p>
    <div>
        <span class="badge">Projects: <span>11 types</span></span>
        <span class="badge">Countries: <span>19</span></span>
        <span class="badge">Market median: <span>${data['price_usd_per_t'].median():.2f} / tCO₂</span></span>
        <span class="badge">Price range: <span>${data['price_usd_per_t'].min():.2f} – ${data['price_usd_per_t'].max():,.0f}</span></span>
        <span class="badge">Model: <span>Hist Gradient Boosting</span></span>
        <span class="badge">R²: <span>{metrics['results'][metrics['best_model']]['R2']:.3f}</span></span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌿 Project Configuration")
    st.caption("Fill all fields, then press Predict.")
    st.markdown('<div class="section-label">📋 Project Fundamentals</div>', unsafe_allow_html=True)
    project_type = st.selectbox("Project Type", sorted(PROJECT_TYPES))
    country = st.selectbox("Host Country", sorted(COUNTRY_MULT))
    standard = st.selectbox("Carbon Standard / Registry", sorted(STANDARD_MULT))
    st.markdown('<div class="section-label">💳 Credit Details</div>', unsafe_allow_html=True)
    vintage_year = st.slider("Vintage Year", 2012, 2025, 2022)
    volume = st.number_input("Volume (Tonnes CO₂)", min_value=1_000,
                             max_value=10_000_000, value=100_000, step=10_000)
    st.markdown('<div class="section-label">✅ Quality Signals</div>', unsafe_allow_html=True)
    ccp_label = st.checkbox("Has CCP (Core Carbon Principles) label")
    cobenefit = st.slider("Co-benefit Score (1 = Minimal · 5 = Exceptional)", 1, 5, 3)

    type_med = data[data["project_type"] == project_type]["price_usd_per_t"].median()
    country_med = data[data["country"] == country]["price_usd_per_t"].median()
    standard_med = data[data["standard"] == standard]["price_usd_per_t"].median()
    st.markdown('<div class="section-label">📊 Reference Medians</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="ref-box">
        <p>This project type: <span>${type_med:.2f}</span></p>
        <p>This country: <span>${country_med:.2f}</span></p>
        <p>This standard: <span>${standard_med:.2f}</span></p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    predict = st.button("🎯 Predict Price", type="primary", use_container_width=True)
    st.caption("Synthetic data · Illustrative prices only")

X_new = pd.DataFrame([{
    "project_type": project_type, "country": country, "standard": standard,
    "vintage_year": vintage_year, "volume_tonnes": volume,
    "ccp_label": int(ccp_label), "cobenefit_score": cobenefit,
}])

# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Prediction", "📊 Market Context",
    "🗺️ Country Map", "🔍 Explorer", "⚙️ Model Details"
])

# ── TAB 1: PREDICTION ─────────────────────────────────────────────────────────
with tab1:
    if predict:
        price = float(model.predict(X_new)[0])
        lo, hi = price * metrics["ratio_p10"], price * metrics["ratio_p90"]

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""<div class="metric-card">
                <h3>💰 Predicted Price</h3>
                <h2>${price:,.2f} / tCO₂</h2>
                <p>Point estimate</p></div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="metric-card">
                <h3>📊 Likely Range (80%)</h3>
                <h2>${lo:,.2f} – ${hi:,.2f}</h2>
                <p>Confidence band</p></div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""<div class="metric-card">
                <h3>💼 Estimated Deal Value</h3>
                <h2>${price * volume:,.0f}</h2>
                <p>Price × Volume</p></div>""", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div class="section-title">HOW YOUR PREDICTION COMPARES</div>',
                    unsafe_allow_html=True)
        med = data.groupby("project_type")["price_usd_per_t"].median().sort_values().reset_index()
        colors = ["#1a4731" if p == project_type else "#95d5b2" for p in med["project_type"]]
        fig = go.Figure(go.Bar(
            x=med["price_usd_per_t"], y=med["project_type"], orientation="h",
            marker_color=colors,
            text=[f"${v:.1f}" for v in med["price_usd_per_t"]], textposition="outside"
        ))
        fig.add_vline(x=price, line_dash="dash", line_color="red",
                      annotation_text=f"Your: ${price:.2f}")
        fig.update_layout(xaxis_type="log", height=380,
                          xaxis_title="USD per tCO₂ (log scale)", yaxis_title="",
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#1a1a1a"))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.markdown("""
        <div style="text-align:center;padding:3rem;">
            <div style="font-size:3rem;">🌱</div>
            <h3 style="color:#1a1a1a !important;">Configure your project in the sidebar</h3>
            <p style="color:#666;">Select all details then click <b>🎯 Predict Price</b></p>
        </div>""", unsafe_allow_html=True)
        st.markdown('<div class="section-title">MARKET SNAPSHOT — MEDIAN BY PROJECT TYPE</div>',
                    unsafe_allow_html=True)
        med = data.groupby("project_type")["price_usd_per_t"].median().sort_values().reset_index()
        fig = px.bar(med, x="price_usd_per_t", y="project_type", orientation="h",
                     log_x=True, color="price_usd_per_t", color_continuous_scale="Greens",
                     labels={"price_usd_per_t": "USD per tCO₂ (log)", "project_type": ""},
                     text=[f"${v:.1f}" for v in med["price_usd_per_t"]])
        fig.update_traces(textposition="outside")
        fig.update_layout(coloraxis_showscale=False, height=380,
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#1a1a1a"))
        st.plotly_chart(fig, use_container_width=True)

# ── TAB 2: MARKET CONTEXT ─────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-title">MEDIAN PRICE BY STANDARD</div>',
                unsafe_allow_html=True)
    std_med = data.groupby("standard")["price_usd_per_t"].median().sort_values().reset_index()
    fig2 = px.bar(std_med, x="standard", y="price_usd_per_t",
                  color="price_usd_per_t", color_continuous_scale="Greens",
                  labels={"price_usd_per_t": "USD per tCO₂", "standard": ""},
                  text=[f"${v:.2f}" for v in std_med["price_usd_per_t"]])
    fig2.update_traces(textposition="outside")
    fig2.update_layout(coloraxis_showscale=False,
                       plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                       font=dict(color="#1a1a1a"))
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="section-title">PRICE TREND BY VINTAGE YEAR</div>',
                unsafe_allow_html=True)
    sub = data[data["project_type"] == project_type]
    trend = sub.groupby("vintage_year")["price_usd_per_t"].median().reset_index()
    fig3 = px.line(trend, x="vintage_year", y="price_usd_per_t", markers=True,
                   title=f"{project_type}", color_discrete_sequence=["#2d6a4f"])
    fig3.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                       font=dict(color="#1a1a1a"))
    st.plotly_chart(fig3, use_container_width=True)

# ── TAB 3: COUNTRY MAP ────────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-title">MEDIAN PRICE BY COUNTRY (CHOROPLETH)</div>',
                unsafe_allow_html=True)
    country_data = data.groupby("country")["price_usd_per_t"].median().reset_index()
    country_data.columns = ["country", "median_price"]
    COUNTRY_ISO = {
        "Brazil": "BRA", "Indonesia": "IDN", "India": "IND", "Kenya": "KEN",
        "Peru": "PER", "Colombia": "COL", "Vietnam": "VNM", "China": "CHN",
        "Turkey": "TUR", "USA": "USA", "Cambodia": "KHM", "Zimbabwe": "ZWE",
        "Uganda": "UGA", "Mexico": "MEX", "Tanzania": "TZA", "Ghana": "GHA",
        "Philippines": "PHL", "Bangladesh": "BGD", "Iceland": "ISL",
    }
    country_data["iso"] = country_data["country"].map(COUNTRY_ISO)
    fig_map = px.choropleth(
        country_data, locations="iso", color="median_price",
        hover_name="country",
        hover_data={"median_price": ":.2f", "iso": False},
        color_continuous_scale="Greens",
        labels={"median_price": "USD / tCO₂"},
    )
    fig_map.update_layout(
        geo=dict(showframe=False, showcoastlines=True, projection_type="natural earth"),
        coloraxis_colorbar=dict(title="USD/tCO₂"),
        margin=dict(l=0, r=0, t=0, b=0), height=400,
        paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#1a1a1a")
    )
    st.plotly_chart(fig_map, use_container_width=True)

    st.markdown('<div class="section-title">COUNTRY MEDIAN PRICE RANKING</div>',
                unsafe_allow_html=True)
    cty = data.groupby("country")["price_usd_per_t"].median().sort_values(
        ascending=False).reset_index()
    fig_cty = px.bar(cty, x="country", y="price_usd_per_t",
                     color="price_usd_per_t", color_continuous_scale="Greens",
                     text=[f"${v:.2f}" for v in cty["price_usd_per_t"]],
                     labels={"price_usd_per_t": "USD per tCO₂", "country": ""})
    fig_cty.update_traces(textposition="outside")
    fig_cty.update_layout(coloraxis_showscale=False,
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#1a1a1a"))
    st.plotly_chart(fig_cty, use_container_width=True)

    with st.expander("🗂️ Country raw data table"):
        st.dataframe(cty.rename(columns={"country": "Country",
                                         "price_usd_per_t": "Median Price (USD/tCO₂)"}),
                     use_container_width=True)

# ── TAB 4: EXPLORER ───────────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-title">INTERACTIVE DATA EXPLORER</div>',
                unsafe_allow_html=True)
    st.caption("Filter and explore the synthetic training dataset.")
    col1, col2 = st.columns(2)
    with col1:
        types_f = st.multiselect("Project type", sorted(data["project_type"].unique()),
                                 default=sorted(data["project_type"].unique())[:3])
    with col2:
        countries_f = st.multiselect("Country", sorted(data["country"].unique()),
                                     default=sorted(data["country"].unique())[:3])

    price_range = st.slider("Price range (USD)",
                            float(data["price_usd_per_t"].min()),
                            float(data["price_usd_per_t"].max()),
                            (float(data["price_usd_per_t"].min()),
                             float(data["price_usd_per_t"].max())))

    filtered = data[
        (data["project_type"].isin(types_f if types_f else data["project_type"].unique())) &
        (data["country"].isin(countries_f if countries_f else data["country"].unique())) &
        (data["price_usd_per_t"] >= price_range[0]) &
        (data["price_usd_per_t"] <= price_range[1])
    ]
    st.success(f"Showing **{len(filtered):,}** of **{len(data):,}** records after filters.")
    log_scale = st.checkbox("Log scale (price axis)", value=True)

    col1, col2 = st.columns(2)
    with col1:
        fig5 = px.histogram(filtered, x="price_usd_per_t", color="project_type",
                            nbins=60, log_y=log_scale, title="Price Distribution",
                            color_discrete_sequence=px.colors.sequential.Greens_r,
                            labels={"price_usd_per_t": "Price (USD/tCO₂)"})
        fig5.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                           font=dict(color="#1a1a1a"))
        st.plotly_chart(fig5, use_container_width=True)
    with col2:
        fig6 = px.scatter(filtered, x="cobenefit_score", y="price_usd_per_t",
                          color="project_type", log_y=log_scale, opacity=0.6,
                          title="Co-benefit Score vs Price",
                          color_discrete_sequence=px.colors.sequential.Greens_r)
        fig6.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                           font=dict(color="#1a1a1a"))
        st.plotly_chart(fig6, use_container_width=True)

# ── TAB 5: MODEL DETAILS ─────────────────────────────────────────────────────
with tab5:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">MODEL COMPARISON — ALL CANDIDATES</div>',
                    unsafe_allow_html=True)
        models = list(metrics["results"].keys())
        mapes = [metrics["results"][m]["MAPE_%"] for m in models]
        r2s = [metrics["results"][m]["R2"] for m in models]
        fig7 = go.Figure()
        fig7.add_trace(go.Bar(name="MAPE%", x=models, y=mapes,
                              marker_color=["#f4a261", "#f4a261", "#2d6a4f"],
                              text=[f"{v:.3f}" for v in mapes], textposition="outside"))
        fig7.add_trace(go.Bar(name="R²", x=models, y=r2s,
                              marker_color=["#95d5b2", "#95d5b2", "#52b788"],
                              text=[f"{v:.3f}" for v in r2s], textposition="outside"))
        fig7.update_layout(barmode="group", height=350,
                           plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                           font=dict(color="#1a1a1a"))
        st.plotly_chart(fig7, use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">WINNER: HIST GRADIENT BOOSTING</div>',
                    unsafe_allow_html=True)
        best = metrics["results"][metrics["best_model"]]
        m1, m2 = st.columns(2)
        m1.metric("R² Score", f"{best['R2']:.4f}", "Variance explained")
        m2.metric("MAPE", f"{best['MAPE_%']:.2f}%", "Mean absolute % error")
        m3, m4 = st.columns(2)
        m3.metric("MAE", f"${best['MAE']:.4f}", "Mean absolute error")
        m4.metric("RMSE", f"${best['RMSE']:.4f}", "Root mean sq. error")
        st.markdown("---")
        st.markdown("**All Models — Full Metrics**")
        st.dataframe(pd.DataFrame(metrics["results"]).T.round(3))

    st.markdown("---")
    st.info("""
    **Notes:**
    - Target trained as log(price) — handles extreme right-skew.
    - Data is 100% synthetic — illustrative prices, not real market quotes.
    - High R² expected because model recovers the data generation rules.
    - Not financial advice.
    """)
