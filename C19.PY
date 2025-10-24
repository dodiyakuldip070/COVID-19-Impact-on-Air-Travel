# app.py (Trends tab removed)
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# -----------------------
# Page config
# -----------------------
st.set_page_config(
    page_title="COVID-19 Impact on Air Travel",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------
# Title card (big, bold, uppercase)
# -----------------------
st.markdown(
    """
    <div style="background-color:#0E1117;padding:22px;border-radius:10px;margin-bottom:18px;">
        <h1 style="color:white;font-size:34px;font-weight:700;letter-spacing:1.5px;margin:0;">
            COVID-19 IMPACT ON AIR TRAVEL
        </h1>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------
# Sidebar / left navigation
# -----------------------
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["📂 Upload Data", "🧠 Analysis", "📊 Summary"])

st.sidebar.markdown("---")
st.sidebar.header("Upload CSVs")
uploaded_covid = st.sidebar.file_uploader("Upload COVID CSV (owid-style)", type=["csv"])
uploaded_flights = st.sidebar.file_uploader("Upload Flights CSV (bts-style)", type=["csv"])

# -----------------------
# Helpers: load & cache
# -----------------------
@st.cache_data(show_spinner=False)
def load_csv(file):
    if file is None:
        return None
    try:
        df = pd.read_csv(file)
        for c in df.columns:
            if "date" in c.lower():
                try:
                    df[c] = pd.to_datetime(df[c], errors="coerce")
                except Exception:
                    pass
        return df
    except Exception as e:
        st.sidebar.error(f"Failed to read CSV: {e}")
        return None

covid_df = load_csv(uploaded_covid)
flights_df = load_csv(uploaded_flights)

# -----------------------
# Utility: infer date column name
# -----------------------
def infer_date_col(df):
    if df is None: return None
    for c in df.columns:
        if "date" in c.lower():
            return c
    for c in df.columns:
        if c.lower() in ["day","datetime","time"]:
            return c
    return None

cov_date_col = infer_date_col(covid_df)
flt_date_col = infer_date_col(flights_df)

# -----------------------
# Merge / prepare dataset for analysis
# -----------------------
@st.cache_data(show_spinner=False)
def prepare_merged(covid_df, flights_df, cov_date_col, flt_date_col):
    if covid_df is None or flights_df is None or cov_date_col is None or flt_date_col is None:
        return None

    cov = covid_df.copy()
    cov[cov_date_col] = pd.to_datetime(cov[cov_date_col], errors="coerce")
    if "new_cases" in cov.columns:
        cov_small = cov[["location", cov_date_col, "new_cases"]].rename(columns={cov_date_col: "date"})
    else:
        nums = cov.select_dtypes(include=[np.number]).columns.tolist()
        cov_small = cov[["location", cov_date_col, nums[-1]]].rename(columns={cov_date_col: "date", nums[-1]: "new_cases"})

    flt = flights_df.copy()
    flt[flt_date_col] = pd.to_datetime(flt[flt_date_col], errors="coerce")
    flights_col = None
    passengers_col = None
    for c in flt.columns:
        if c.lower() in ["flights","flight_count","num_flights"]: flights_col = c
        if c.lower() in ["passengers","passenger","pax","enplanements"]: passengers_col = c
    if flights_col is None:
        nums = flt.select_dtypes(include=[np.number]).columns.tolist()
        if len(nums) >= 1: flights_col = nums[0]
    if passengers_col is None:
        nums = flt.select_dtypes(include=[np.number]).columns.tolist()
        if len(nums) >= 2: passengers_col = nums[1] if nums[0] == flights_col else nums[1]

    route_cols = []
    for c in ["origin_airport","orig","origin","source","dest_airport","dest","destination","target"]:
        if c in flt.columns and c not in route_cols:
            route_cols.append(c)

    flt_small = flt[[flt_date_col, flights_col] + ([passengers_col] if passengers_col else []) + route_cols].rename(
        columns={flt_date_col: "date", flights_col: "flights", passengers_col: "passengers"} if passengers_col else {flt_date_col: "date", flights_col: "flights"}
    )

    flt_month = flt_small.set_index("date").resample("MS").sum(min_count=1).reset_index()
    cov_month = cov_small.set_index("date").resample("MS").sum(min_count=1).reset_index()
    merged_month = pd.merge(cov_month, flt_month, on="date", how="outer").sort_values("date").fillna(0)
    merged_month["cum_flights"] = merged_month["flights"].cumsum()
    merged_month["cum_cases"] = merged_month["new_cases"].cumsum()
    cov_daily = cov_small.sort_values(["location", "date"]).copy()

    return {
        "cov_daily": cov_daily,
        "flt_daily": flt_small.sort_values("date").copy(),
        "merged_month": merged_month
    }

prepared = None
try:
    prepared = prepare_merged(covid_df, flights_df, cov_date_col, flt_date_col) if (covid_df is not None and flights_df is not None) else None
except Exception as e:
    st.sidebar.error(f"Data preparation error: {e}")

# -----------------------
# PAGE: Upload Data
# -----------------------
if page == "📂 Upload Data":
    st.subheader("Upload Data")
    st.write("Upload your `covid_data.csv` (OWID style) and `flights_data.csv` (BTS style).")
    st.write("Below are previews (first 200 rows shown).")

    if covid_df is not None:
        st.write("### COVID Data (preview)")
        st.dataframe(covid_df.head(200), use_container_width=True)
    else:
        st.info("No COVID data uploaded yet. Use the sample file or upload your own.")

    if flights_df is not None:
        st.write("### Flights Data (preview)")
        st.dataframe(flights_df.head(200), use_container_width=True)
    else:
        st.info("No Flights data uploaded yet. Use the sample file or upload your own.")

# -----------------------
# PAGE: Analysis (four charts)
# -----------------------
elif page == "🧠 Analysis":
    st.subheader("Analysis — 4 charts (from uploaded sample data)")

    if prepared is None:
        st.warning("Please upload both CSV files to run analysis.")
    else:
        cov_daily = prepared["cov_daily"]
        flt_daily = prepared["flt_daily"]
        merged_month = prepared["merged_month"]

        st.sidebar.markdown("### Analysis controls")
        countries = cov_daily["location"].unique().tolist()
        selected_countries = st.sidebar.multiselect("Select country (line chart)", countries, default=countries[:1])
        smoothing = st.sidebar.selectbox("Smoothing window (days)", [1,3,7,14], index=2)
        top_n = st.sidebar.slider("Top N routes (bar chart)", min_value=5, max_value=30, value=10)

        # Chart 1: Line chart
        st.markdown("#### 1) Line chart — Daily COVID cases")
        if len(selected_countries) == 0:
            st.info("Select at least one country in the sidebar.")
        else:
            fig_line = go.Figure()
            for country in selected_countries:
                dfc = cov_daily[cov_daily["location"] == country].copy()
                dfc = dfc.set_index("date").resample("D").sum().fillna(0).reset_index()
                if smoothing > 1:
                    dfc["smoothed"] = dfc["new_cases"].rolling(window=smoothing, min_periods=1).mean()
                    y = "smoothed"
                else:
                    y = "new_cases"
                fig_line.add_trace(go.Scatter(x=dfc["date"], y=dfc[y], mode="lines", name=country))
            fig_line.update_layout(height=420, xaxis_title="Date", yaxis_title="Daily cases")
            st.plotly_chart(fig_line, use_container_width=True)

        # Chart 2: Bar chart
        st.markdown("#### 2) Bar chart — Monthly total flights")
        fig_bar_month = px.bar(merged_month, x="date", y="flights", title="Monthly Total Flights")
        fig_bar_month.update_layout(height=350)
        st.plotly_chart(fig_bar_month, use_container_width=True)

        # Chart 3: Heatmap
        st.markdown("#### 3) Heatmap — Correlation")
        corr_df = merged_month[["flights","passengers","new_cases"]] if "passengers" in merged_month.columns else merged_month[["flights","new_cases"]]
        corr = corr_df.corr()
        fig_heat = px.imshow(corr, text_auto=True, aspect="auto", title="Correlation matrix", zmin=-1, zmax=1)
        fig_heat.update_layout(height=420)
        st.plotly_chart(fig_heat, use_container_width=True)

        # Chart 4: Area chart
        st.markdown("#### 4) Area chart — Cumulative Flights vs Cumulative COVID Cases")
        fig_area = go.Figure()
        fig_area.add_trace(go.Scatter(x=merged_month["date"], y=merged_month["cum_flights"], name="Cumulative Flights", fill="tozeroy", mode="none"))
        fig_area.add_trace(go.Scatter(x=merged_month["date"], y=merged_month["cum_cases"], name="Cumulative COVID cases", fill="tozeroy", mode="none", yaxis="y2"))
        fig_area.update_layout(
            title="Cumulative Flights vs Cumulative COVID Cases",
            xaxis_title="Date",
            yaxis=dict(title="Cumulative Flights"),
            yaxis2=dict(title="Cumulative Cases", overlaying="y", side="right"),
            height=520
        )
        st.plotly_chart(fig_area, use_container_width=True)

# -----------------------
# PAGE: Summary
# -----------------------
elif page == "📊 Summary":
    st.subheader("Summary Metrics (Pre, During, Post pandemic)")
    if prepared is None:
        st.warning("Please upload both CSV files to view summary.")
    else:
        m = prepared["merged_month"]
        pre_end = pd.to_datetime("2020-03-10")
        during_end = pd.to_datetime("2021-12-31")
        pre_mean = m[m["date"] <= pre_end]["flights"].mean() if not m[m["date"] <= pre_end].empty else np.nan
        during_mean = m[(m["date"] > pre_end) & (m["date"] <= during_end)]["flights"].mean() if not m[(m["date"] > pre_end) & (m["date"] <= during_end)].empty else np.nan
        post_mean = m[m["date"] > during_end]["flights"].mean() if not m[m["date"] > during_end].empty else np.nan

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Pre-pandemic avg (flights)", f"{pre_mean:,.0f}" if not np.isnan(pre_mean) else "N/A")
        col2.metric("During average (flights)", f"{during_mean:,.0f}" if not np.isnan(during_mean) else "N/A")
        col3.metric("Post-pandemic avg (flights)", f"{post_mean:,.0f}" if not np.isnan(post_mean) else "N/A")
        if not np.isnan(pre_mean) and not np.isnan(post_mean):
            recovery = (post_mean - pre_mean) / pre_mean * 100
            col4.metric("Recovery vs pre (%)", f"{recovery:.2f}%")
        else:
            col4.metric("Recovery vs pre (%)", "N/A")

        st.markdown("### Monthly aggregated table")
        st.dataframe(m[["date","flights","new_cases"]].fillna(0).astype({"flights":"int","new_cases":"int"}).tail(200), use_container_width=True)
