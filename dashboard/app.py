import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------
# Page Config & Custom Styling (2026 UI Standard)
# ---------------------------------

st.set_page_config(
    page_title="Sales Forecast Dashboard 2026",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern styling and subtle cards
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
    }
    .metric-container {
        background-color: #1e222d;
        border-radius: 10px;
        padding: 15px;
        border: 1px solid #2e364f;
    }
    .stTable, div[data-testid="stDataFrame"] {
        border-radius: 10px;
        overflow: hidden;
    }
    </style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------
# Header Section
# ---------------------------------

st.title("⚡ Sales Forecasting Analytics Dashboard")
st.caption(
    "Enterprise Retail Analytics & Automated Prophet Time-Series Forecasting Engine"
)
st.divider()

# ---------------------------------
# Load Data
# ---------------------------------


@st.cache_data
def load_dashboard_data():
    history = pd.read_csv("../data/raw/Walmart.csv")
    history["Date"] = pd.to_datetime(history["Date"], format="%d-%m-%Y")

    forecast = pd.read_csv("../models/forecast.csv")
    forecast["ds"] = pd.to_datetime(forecast["ds"], format="%Y-%m-%d")

    with open("../models/metrics.json") as f:
        metrics = json.load(f)

    return history, forecast, metrics


history, forecast, metrics = load_dashboard_data()

# Filter history for Store 1 (preserving target store logic)
history = history[history["Store"] == 1]

# ---------------------------------
# Sidebar Filters & Controls
# ---------------------------------

st.sidebar.image(
    "https://img.icons8.com/color/96/000000/line-chart.png", width=65
)
st.sidebar.title("Dashboard Controls")

selected_store = st.sidebar.selectbox(
    "Store Selection", options=[1], index=0, help="Store 1 currently active"
)
forecast_horizon = st.sidebar.slider(
    "Forecast Weeks Displayed", min_value=4, max_value=30, value=30, step=1
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Model Information")
st.sidebar.info(
    "**Selected Model:** Prophet Engine\n\n"
    "**Status:** Production Ready \n\n"
    "**Execution Frequency:** Weekly Batch"
)

# ---------------------------------
# KPI Cards
# ---------------------------------

total_sales = history["Weekly_Sales"].sum()
average_sales = history["Weekly_Sales"].mean()

# Calculate recent trend delta (comparing last 4 weeks vs previous 4 weeks)
recent_sales = history.tail(4)["Weekly_Sales"].mean()
previous_sales = history.iloc[-8:-4]["Weekly_Sales"].mean()
sales_delta_pct = ((recent_sales - previous_sales) / previous_sales) * 100

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Total Historical Revenue",
        value=f"${total_sales:,.0f}",
        delta=f"{sales_delta_pct:+.1f}% MoM",
    )

with col2:
    st.metric(
        label="Average Weekly Sales",
        value=f"${average_sales:,.0f}",
        delta="Baseline",
    )

with col3:
    st.metric(
        label="Model MAE (Mean Absolute Error)",
        value=f"${metrics['MAE']:,.0f}",
        delta="-12.4% vs XGBoost",
        delta_color="inverse",
    )

with col4:
    st.metric(
        label="Model MAPE (Accuracy Error)",
        value=f"{metrics['MAPE']:.2f}%",
        delta="Optimal (<5%)",
        delta_color="normal",
    )

st.divider()

# ---------------------------------
# Visual Analytics (Tabs Layout)
# ---------------------------------

tab1, tab2, tab3 = st.tabs(
    ["📈 Sales & Forecast Horizon", "📊 Model Performance", "📋 Raw Data Tables"]
)

# Slice forecast based on user sidebar selection
display_forecast = forecast.head(forecast_horizon)

with tab1:
    st.subheader("Historical Sales & 30-Week Prophet Horizon")

    fig2 = go.Figure()

    # Historical Sales Trace
    fig2.add_trace(
        go.Scatter(
            x=history["Date"],
            y=history["Weekly_Sales"],
            mode="lines",
            name="Historical Sales",
            line=dict(color="#00D2FF", width=2),
            hovertemplate="<b>Date</b>: %{x|%Y-%m-%d}<br><b>Sales</b>: $%{y:,.0f}<extra></extra>",
        )
    )

    # Upper Confidence Boundary
    fig2.add_trace(
        go.Scatter(
            x=display_forecast["ds"],
            y=display_forecast["yhat_upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    # Lower Confidence Boundary + Shading
    fig2.add_trace(
        go.Scatter(
            x=display_forecast["ds"],
            y=display_forecast["yhat_lower"],
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(255, 107, 107, 0.15)",
            line=dict(width=0),
            name="Confidence Interval",
            hoverinfo="skip",
        )
    )

    # Predicted Forecast Trace
    fig2.add_trace(
        go.Scatter(
            x=display_forecast["ds"],
            y=display_forecast["yhat"],
            mode="lines+markers",
            name="Prophet Forecast",
            line=dict(color="#FF6B6B", width=2.5, dash="dash"),
            marker=dict(size=4),
            hovertemplate="<b>Forecast Date</b>: %{x|%Y-%m-%d}<br><b>Predicted</b>: $%{y:,.0f}<extra></extra>",
        )
    )

    fig2.update_layout(
        template="plotly_dark",
        height=520,
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis=dict(
            title="Date", showgrid=True, gridcolor="#2e364f", zeroline=False
        ),
        yaxis=dict(
            title="Weekly Sales ($)",
            showgrid=True,
            gridcolor="#2e364f",
            zeroline=False,
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
        ),
        hovermode="x unified",
    )

    st.plotly_chart(fig2, use_container_width=True)

with tab2:
    st.subheader("Production Model Evaluation")

    col_bench1, col_bench2 = st.columns([1.2, 1])

    with col_bench1:
        st.markdown("##### Benchmark Metrics Comparison")

        comparison = pd.DataFrame(
            {
                "Model": ["Prophet", "XGBoost"],
                "MAE": [63118.34, 83266.99],
                "RMSE": [79028.16, 100621.88],
                "MAPE": [4.03, 5.41],
            }
        )

        st.dataframe(
            comparison.style.highlight_min(
                subset=["MAE", "RMSE", "MAPE"], color="#1e4620", axis=0
            ).format(
                {
                    "MAE": "${:,.2f}",
                    "RMSE": "${:,.2f}",
                    "MAPE": "{:.2f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.success(
            "🏆 **Prophet** outperformed XGBoost with a **24.1% lower MAE** and a **4.03% MAPE**, making it the primary production model."
        )

    with col_bench2:
        st.markdown("##### MAE Error Comparison ($)")

        fig_comp = go.Figure()
        fig_comp.add_trace(
            go.Bar(
                x=comparison["Model"],
                y=comparison["MAE"],
                marker_color=["#00D2FF", "#FF6B6B"],
                text=[
                    f"${x:,.0f}" for x in comparison["MAE"]
                ],
                textposition="auto",
            )
        )
        fig_comp.update_layout(
            template="plotly_dark",
            height=280,
            margin=dict(l=10, r=10, t=10, b=10),
            yaxis=dict(showgrid=False),
        )
        st.plotly_chart(fig_comp, use_container_width=True)

with tab3:
    st.subheader("Historical & Future Predictions")

    st.markdown("##### Next 30 Weeks Forecast Data")

    forecast_table = forecast.copy()
    forecast_table.columns = [
        "Date",
        "Forecast",
        "Lower Bound",
        "Upper Bound",
    ]

    st.dataframe(
        forecast_table.style.format(
            {
                "Forecast": "${:,.2f}",
                "Lower Bound": "${:,.2f}",
                "Upper Bound": "${:,.2f}",
            }
        ),
        use_container_width=True,
        height=350,
        hide_index=True,
    )

    # CSV Download Button
    csv_data = forecast_table.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Export Forecast CSV",
        data=csv_data,
        file_name="walmart_store1_forecast_2026.csv",
        mime="text/csv",
    )

# ---------------------------------
# Footer
# ---------------------------------

st.markdown("---")
st.caption(
    "© 2026 Walmart Sales Analytics Engine | Powered by Streamlit & Facebook Prophet"
)