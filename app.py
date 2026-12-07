import base64
from io import BytesIO
import qrcode
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

st.set_page_config(
    page_title="Indian E-Commerce Revenue & RTO Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

def make_qr_base64(url: str) -> str:
    qr = qrcode.QRCode(version=1, box_size=5, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0F172A", back_color="#FFFFFF")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

REPO_URL = "https://github.com/srishav1000-cyber/Indian-ecommerce-rto-pyspark"
QR_B64 = make_qr_base64(REPO_URL)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background-color: #F1F5F9;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        color: #F8FAFC;
    }
    section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] .stMarkdown p, section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {
        color: #F8FAFC !important;
    }
    .hero-banner {
        background: linear-gradient(120deg, #0F172A 0%, #1E3A8A 55%, #0F766E 100%);
        padding: 20px 26px;
        border-radius: 14px;
        color: #FFFFFF;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.25);
        margin-bottom: 20px;
    }
    .kpi-card {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
        border: 1px solid #E2E8F0;
        border-top: 4px solid var(--accent);
    }
    .kpi-title {
        font-size: 11.5px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
        margin-bottom: 6px;
    }
    .kpi-val {
        font-size: 26px;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 12px;
        font-weight: 500;
        color: #475569;
        margin-top: 6px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_and_clean(path="data/Amazon Sale Report.csv"):
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    state_map = {
        "DELHI": "Delhi", "NEW DELHI": "Delhi",
        "ORISSA": "Odisha", "ODISHA": "Odisha",
        "PONDICHERRY": "Puducherry", "PUDUCHERRY": "Puducherry",
        "JAMMU & KASHMIR": "Jammu & Kashmir", "JAMMU AND KASHMIR": "Jammu & Kashmir",
        "AR": "Arunachal Pradesh", "NL": "Nagaland",
        "PB": "Punjab", "PUNJAB/MOHALI/ZIRAKPUR": "Punjab",
        "RJ": "Rajasthan", "RAJSTHAN": "Rajasthan", "RAJSHTHAN": "Rajasthan",
        "CHATTISGARH": "Chhattisgarh", "UTTARANCHAL": "Uttarakhand",
        "TAMILNADU": "Tamil Nadu", "WESTBENGAL": "West Bengal",
        "APO": "Armed Forces / APO"
    }
    raw_st = df["ship-state"].fillna("Unknown").str.strip().str.upper()
    df["clean_state"] = raw_st.replace(state_map).str.title()

    df["order_date"] = pd.to_datetime(df["Date"], format="mixed", errors="coerce")
    df["month_num"] = df["order_date"].dt.month.fillna(4).astype(int)
    df["day_of_week"] = df["order_date"].dt.dayofweek.fillna(2).astype(int)
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    df["has_promotion_num"] = df["promotion-ids"].notna().astype(int)
    df["has_promotion"] = np.where(df["has_promotion_num"] == 1, "With Promotion", "No Promotion")
    df["promo_count"] = np.where(df["promotion-ids"].isna(), 0, df["promotion-ids"].astype(str).str.count(",") + 1)

    df["is_b2b_num"] = df["B2B"].astype(int)
    df["segment"] = np.where(df["is_b2b_num"] == 1, "B2B", "B2C")
    df["amount_clean"] = df["Amount"].fillna(0.0)

    rto_statuses = {
        "Cancelled", "Shipped - Returned to Seller", "Shipped - Returning to Seller",
        "Shipped - Rejected by Buyer", "Shipped - Lost in Transit", "Shipped - Damaged"
    }
    df["is_cancelled"] = df["Status"].isin(rto_statuses).astype(int)
    return df

@st.cache_resource
def train_live_gbt_model(df):
    cat_cols = ["Fulfilment", "Sales Channel", "ship-service-level", "Category", "Size", "clean_state"]
    num_cols = ["Qty", "month_num", "day_of_week", "is_weekend", "has_promotion_num", "promo_count", "is_b2b_num"]

    X = df[cat_cols + num_cols].copy()
    y = df["is_cancelled"].values

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
            ("num", "passthrough", num_cols)
        ]
    )
    clf = Pipeline([
        ("prep", preprocessor),
        ("gbt", GradientBoostingClassifier(n_estimators=60, max_depth=5, learning_rate=0.1, random_state=42))
    ])
    clf.fit(X, y)
    return clf

df = load_and_clean()
live_model = train_live_gbt_model(df)

st.sidebar.markdown("### ⚙️ Interactive Slicers")
st.sidebar.caption("Filter the 1,28,975 real Indian e-commerce orders dynamically:")

selected_fulfil = st.sidebar.multiselect(
    "Fulfilment Channel", options=sorted(df["Fulfilment"].unique()), default=sorted(df["Fulfilment"].unique())
)
selected_promo = st.sidebar.multiselect(
    "Promotion Status", options=["With Promotion", "No Promotion"], default=["With Promotion", "No Promotion"]
)
selected_cats = st.sidebar.multiselect(
    "Apparel Category", options=sorted(df["Category"].unique()), default=sorted(df["Category"].unique())
)
top_n_states = st.sidebar.slider("Top N States Displayed", min_value=5, max_value=20, value=10)

st.sidebar.markdown("---")
st.sidebar.markdown("**Architecture Stack**")
st.sidebar.caption("• Engine: Apache PySpark & Spark SQL\n• Caching: 1.86x Catalyst Speedup\n• MLlib Best: GBT (0.9302 ROC-AUC)")

fdf = df[
    (df["Fulfilment"].isin(selected_fulfil)) &
    (df["has_promotion"].isin(selected_promo)) &
    (df["Category"].isin(selected_cats))
]

st.markdown(f"""
<div class="hero-banner">
    <div style="display:flex; justify-content:space-between; align-items:center; gap:16px;">
        <div>
            <h1 style="margin:0; font-size:25px; font-weight:800; letter-spacing:-0.02em;">
                Indian E-Commerce Revenue & Order Cancellation (RTO) Intelligence
            </h1>
            <p style="margin:6px 0 10px 0; color:#E2E8F0; font-size:14px;">
                Distributed Apache PySpark Pipeline, Spark SQL Leakage Diagnostics & Live GBT Pre-Dispatch Risk Scorer
            </p>
            <span style="background:rgba(255,255,255,0.14); padding:6px 12px; border-radius:6px; font-size:12px; font-weight:600;">
                Rishav Singh (25PG00076) • DAT507 Big Data Systems • Chanakya University
            </span>
        </div>
        <div style="background:#FFFFFF; padding:8px; border-radius:10px; text-align:center; min-width:96px;">
            <img src="data:image/png;base64,{QR_B64}" width="80" height="80" style="display:block; margin:0 auto;" />
            <div style="color:#0F172A; font-size:9.5px; font-weight:700; margin-top:4px;">GitHub Repo</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

total_orders = len(fdf)
realized_rev = fdf.loc[fdf["is_cancelled"] == 0, "amount_clean"].sum()
leaked_rev = fdf.loc[fdf["is_cancelled"] == 1, "amount_clean"].sum()
cancel_rate = (fdf["is_cancelled"].mean() * 100) if total_orders > 0 else 0.0
aov = fdf.loc[(fdf["is_cancelled"] == 0) & (fdf["amount_clean"] > 0), "amount_clean"].mean()
aov_str = f"₹{aov:,.2f}" if pd.notna(aov) else "₹0.00"

k1, k2, k3, k4, k5 = st.columns(5)
cards = [
    (k1, "#1D4ED8", "Filtered Orders", f"{total_orders:,}", f"{int(fdf['Qty'].sum()):,} Total Units Sold"),
    (k2, "#059669", "Realized Revenue", f"₹{realized_rev/1e7:.2f} Cr", f"Fulfilled AOV: {aov_str}"),
    (k3, "#DC2626", "RTO / Cancel Leakage", f"₹{leaked_rev/1e5:.2f} L", f"{int(fdf['is_cancelled'].sum()):,} Cancelled / Returned"),
    (k4, "#D97706", "Cancellation / RTO Rate", f"{cancel_rate:.2f}%", "Overall Baseline: 15.85%"),
    (k5, "#4338CA", "PySpark GBT ROC-AUC", "0.9302", "94.00% Acc | 98.92% Precision")
]
for col, accent, title, val, sub in cards:
    col.markdown(f"""
    <div class="kpi-card" style="--accent:{accent};">
        <div class="kpi-title">{title}</div>
        <div class="kpi-val">{val}</div>
        <div class="kpi-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "📊 Executive Revenue & RTO Diagnostics",
    "🤖 PySpark MLlib Benchmarks & Explainability",
    "🛡️ Live ML Pre-Dispatch RTO Risk Simulator"
])

with tab1:
    col_l, col_r = st.columns([1.35, 1])

    with col_l:
        st_agg = fdf.groupby("clean_state").agg(
            orders=("Order ID", "count"),
            rev_lakhs=("amount_clean", lambda s: s[fdf.loc[s.index, "is_cancelled"] == 0].sum() / 1e5),
            rto_rate=("is_cancelled", lambda s: s.mean() * 100)
        ).reset_index().sort_values("rev_lakhs", ascending=False).head(top_n_states)

        fig_st = go.Figure()
        fig_st.add_trace(go.Bar(
            x=st_agg["clean_state"], y=st_agg["rev_lakhs"],
            name="Realized Revenue (₹ Lakhs)", marker_color="#1E40AF",
            hovertemplate="<b>%{x}</b><br>Revenue: ₹%{y:.2f}L<extra></extra>"
        ))
        fig_st.add_trace(go.Scatter(
            x=st_agg["clean_state"], y=st_agg["rto_rate"],
            name="RTO / Cancel Rate (%)", yaxis="y2", mode="lines+markers",
            line=dict(color="#DC2626", width=2.8), marker=dict(size=8, color="#DC2626"),
            hovertemplate="<b>%{x}</b><br>RTO Rate: %{y:.2f}%<extra></extra>"
        ))
        fig_st.update_layout(
            title=dict(text=f"Top {top_n_states} States: Realized Revenue (₹L) vs. Cancellation Rate (%)", font=dict(size=15)),
            plot_bgcolor="white", paper_bgcolor="white",
            yaxis=dict(title="Revenue (₹ Lakhs)", gridcolor="#F1F5F9"),
            yaxis2=dict(title="RTO Rate (%)", overlaying="y", side="right", range=[0, 28]),
            legend=dict(orientation="h", y=1.12), height=415, margin=dict(t=65, b=30, l=45, r=45)
        )
        st.plotly_chart(fig_st, width="stretch")

    with col_r:
        promo_agg = fdf.groupby(["segment", "has_promotion"]).agg(
            rto_rate=("is_cancelled", lambda s: s.mean() * 100),
            orders=("Order ID", "count")
        ).reset_index()

        fig_pr = px.bar(
            promo_agg, x="segment", y="rto_rate", color="has_promotion", barmode="group",
            text=promo_agg["rto_rate"].round(2).astype(str) + "%",
            color_discrete_map={"With Promotion": "#16A34A", "No Promotion": "#DC2626"},
            title="Promotion Usage Impact Across B2C & B2B Segments",
            labels={"rto_rate": "Cancellation / RTO Rate (%)", "segment": "Customer Segment"}
        )
        fig_pr.update_traces(textposition="outside", textfont=dict(size=12, weight="bold"))
        fig_pr.update_layout(
            plot_bgcolor="white", paper_bgcolor="white",
            yaxis=dict(range=[0, 45], gridcolor="#F1F5F9"),
            legend_title_text="", height=415, margin=dict(t=65, b=30)
        )
        st.plotly_chart(fig_pr, width="stretch")

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        cat_agg = fdf.groupby("Category").agg(
            rev_lakhs=("amount_clean", lambda s: s[fdf.loc[s.index, "is_cancelled"] == 0].sum() / 1e5),
            rto_rate=("is_cancelled", lambda s: s.mean() * 100)
        ).reset_index().sort_values("rev_lakhs", ascending=False)
        fig_cat = px.bar(
            cat_agg, x="Category", y="rev_lakhs", color="rto_rate",
            color_continuous_scale="Tealgrn", title="Realized Revenue (₹ Lakhs) & RTO % by Apparel Category",
            labels={"rev_lakhs": "Revenue (₹ Lakhs)", "rto_rate": "RTO %"}
        )
        fig_cat.update_layout(plot_bgcolor="white", paper_bgcolor="white", height=370)
        st.plotly_chart(fig_cat, width="stretch")

    with col_b2:
        trend_agg = fdf.dropna(subset=["order_date"]).groupby("order_date").agg(
            total=("Order ID", "count"),
            cancelled=("is_cancelled", "sum")
        ).reset_index()
        fig_tr = go.Figure()
        fig_tr.add_trace(go.Scatter(x=trend_agg["order_date"], y=trend_agg["total"], name="Total Orders", line=dict(color="#1E3A8A", width=2.2)))
        fig_tr.add_trace(go.Scatter(x=trend_agg["order_date"], y=trend_agg["cancelled"], name="Cancelled / RTO", fill="tozeroy", fillcolor="rgba(220,38,38,0.18)", line=dict(color="#DC2626", width=2)))
        fig_tr.update_layout(
            title="Daily Order Volume vs. Cancellation / RTO Trajectory",
            plot_bgcolor="white", paper_bgcolor="white",
            yaxis=dict(gridcolor="#F1F5F9"), legend=dict(orientation="h", y=1.12), height=370
        )
        st.plotly_chart(fig_tr, width="stretch")

with tab2:
    m1, m2 = st.columns([1.05, 1])
    with m1:
        st.subheader("Distributed PySpark MLlib Test Evaluation (n = 25,868)")
        ml_df = pd.DataFrame({
            "Classifier (Spark MLlib)": ["Logistic Regression", "Random Forest (60 trees)", "Gradient-Boosted Trees (Best)"],
            "Accuracy (%)": [93.90, 93.97, 94.00],
            "Precision (%)": [94.25, 94.32, 94.32],
            "Recall (%)": [93.90, 93.97, 94.00],
            "F1-Score (%)": [93.30, 93.38, 93.43],
            "ROC-AUC": [0.9247, 0.9274, 0.9302]
        })
        st.dataframe(ml_df, width="stretch", hide_index=True)

        c_b1, c_b2 = st.columns(2)
        c_b1.success("**Spark Catalyst Caching:** Cut aggregation latency from **2.127s → 1.144s** (**1.86x speedup**).")
        c_b2.info("**Business ROI:** Pre-dispatch GBT screening recovers **₹52.15 Lakhs** of Q2 RTO leakage.")

    with m2:
        fi_df = pd.DataFrame({
            "Feature": ["Qty (Order Quantity)", "promo_count", "has_promotion", "Category: Set", "Category: Kurta", "day_of_week", "Shipping: Expedited"],
            "Importance (%)": [70.5, 12.5, 5.6, 0.9, 0.8, 0.6, 0.5]
        }).sort_values("Importance (%)", ascending=True)
        fig_fi = px.bar(
            fi_df, x="Importance (%)", y="Feature", orientation="h",
            text=fi_df["Importance (%)"].astype(str) + "%",
            title="Top Leak-Free Predictive Drivers (PySpark GBT Importance)",
            color_discrete_sequence=["#2563EB"]
        )
        fig_fi.update_traces(textposition="outside")
        fig_fi.update_layout(plot_bgcolor="white", paper_bgcolor="white", xaxis=dict(range=[0, 82]), height=370)
        st.plotly_chart(fig_fi, width="stretch")

with tab3:
    st.subheader("Live ML Pre-Dispatch Order Cancellation / RTO Risk Scorer")
    st.caption("Powered by a live Gradient-Boosted Trees classifier trained on all 128,975 orders using leak-free pre-dispatch features.")

    s1, s2, s3, s4 = st.columns(4)
    sim_qty = s1.number_input("Order Quantity (Qty)", min_value=0, max_value=15, value=1)
    sim_promo = s2.selectbox("Promotion Code Applied?", ["Yes (1 Promo)", "Yes (Multiple Promos)", "No Promotion"])
    sim_fulfil = s3.selectbox("Fulfilment & Shipping", ["Amazon (Expedited)", "Merchant (Standard)"])
    sim_state = s4.selectbox("Destination State", ["Maharashtra", "Karnataka", "Kerala", "Andhra Pradesh", "Uttar Pradesh", "Delhi", "Tamil Nadu", "West Bengal"])

    s5, s6, s7, s8 = st.columns(4)
    sim_cat = s5.selectbox("Apparel Category", ["Set", "kurta", "Western Dress", "Top", "Ethnic Dress", "Blouse", "Saree"])
    sim_size = s6.selectbox("Apparel Size", ["M", "L", "XL", "XXL", "S", "XS", "3XL", "Free"])
    sim_b2b = s7.selectbox("Order Segment", ["B2C Retail", "B2B Wholesale"])
    sim_day = s8.selectbox("Order Day", ["Weekday (Mon–Fri)", "Weekend (Sat–Sun)"])

    fulfil_val = "Amazon" if "Amazon" in sim_fulfil else "Merchant"
    ship_val = "Expedited" if "Expedited" in sim_fulfil else "Standard"
    has_p = 0 if sim_promo == "No Promotion" else 1
    p_cnt = 0 if sim_promo == "No Promotion" else (1 if "1 Promo" in sim_promo else 3)
    b2b_val = 1 if "B2B" in sim_b2b else 0
    dow_val = 5 if "Weekend" in sim_day else 2
    wknd_val = 1 if "Weekend" in sim_day else 0

    input_row = pd.DataFrame([{
        "Fulfilment": fulfil_val,
        "Sales Channel": "Amazon.in",
        "ship-service-level": ship_val,
        "Category": sim_cat,
        "Size": sim_size,
        "clean_state": sim_state,
        "Qty": sim_qty,
        "month_num": 5,
        "day_of_week": dow_val,
        "is_weekend": wknd_val,
        "has_promotion_num": has_p,
        "promo_count": p_cnt,
        "is_b2b_num": b2b_val
    }])

    risk = float(live_model.predict_proba(input_row)[0][1])

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    g_col, d_col = st.columns([1.1, 1.4])

    with g_col:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk * 100,
            number={"suffix": "%", "font": {"size": 36, "weight": "bold"}},
            title={"text": "Live GBT Model RTO Probability", "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#DC2626" if risk >= 0.50 else ("#D97706" if risk >= 0.25 else "#16A34A")},
                "steps": [
                    {"range": [0, 25], "color": "#DCFCE7"},
                    {"range": [25, 50], "color": "#FEF3C7"},
                    {"range": [50, 100], "color": "#FEE2E2"}
                ],
                "threshold": {"line": {"color": "#0F172A", "width": 3}, "thickness": 0.8, "value": 50}
            }
        ))
        fig_gauge.update_layout(height=270, margin=dict(t=45, b=10, l=25, r=25), paper_bgcolor="white")
        st.plotly_chart(fig_gauge, width="stretch")

    with d_col:
        st.markdown("#### Automated Warehouse Dispatch Recommendation")
        if risk >= 0.50:
            st.error(f"**🚨 HIGH RTO RISK ({risk*100:.1f}%) — HOLD WAREHOUSE DISPATCH**\n\n"
                     f"• **Action:** Trigger automated WhatsApp/IVR order verification before courier handoff.\n"
                     f"• **Payment Rule:** Offer ₹30 instant UPI discount to convert Cash-on-Delivery (COD) to prepaid.\n"
                     f"• **Financial Impact:** Saves ~₹663 AOV + two-way reverse logistics cost.")
        elif risk >= 0.25:
            st.warning(f"**⚠️ MODERATE RTO RISK ({risk*100:.1f}%) — SEND SMS CONFIRMATION**\n\n"
                       f"• **Action:** Auto-dispatch with automated SMS address/delivery slot confirmation.\n"
                       f"• **Driver Note:** Non-promoted Merchant Standard orders carry elevated regional RTO exposure.")
        else:
            st.success(f"**✅ LOW RTO RISK ({risk*100:.1f}%) — AUTO-APPROVE IMMEDIATE DISPATCH**\n\n"
                       f"• **Action:** Release order directly to courier manifestation without friction.\n"
                       f"• **Confidence:** Aligned with GBT classifier's 98.92% precision threshold.")
