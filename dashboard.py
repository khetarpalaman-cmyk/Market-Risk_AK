import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from risk_model import get_results

# Set page config
st.set_page_config(page_title="Market Risk Dashboard", layout="wide")

# Load data
results = get_results()

# Title
st.title("📊 Market Risk Dashboard")

# Section 1: Risk Metrics
st.header("Risk Metrics")
risk_data = {
    "Metric": ["VaR 95%", "ES 95%"],
    "Normal": [results['var_95'], results['es_95']],
    "Student-t": [results['var_95_t'], results['es_95_t']],
    "EVT": [results['evt_var'], results['evt_es']]
}
risk_df = pd.DataFrame(risk_data)
st.dataframe(risk_df, use_container_width=True)

# Section 2: PnL Distribution
st.header("PnL Distribution")
col1, col2 = st.columns(2)

with col1:
    st.subheader("Normal Distribution")
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    ax1.hist(results['portfolio_pnl'], bins=50, alpha=0.7, color='blue', edgecolor='black')
    ax1.axvline(results['var_95'], color='red', linestyle='--', linewidth=2, label=f"VaR 95%: {results['var_95']:.2f}")
    ax1.set_xlabel("PnL")
    ax1.set_ylabel("Frequency")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    st.pyplot(fig1)

with col2:
    st.subheader("Student-t Distribution")
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.hist(results['portfolio_pnl_t'], bins=50, alpha=0.7, color='green', edgecolor='black')
    ax2.axvline(results['var_95_t'], color='red', linestyle='--', linewidth=2, label=f"VaR 95%: {results['var_95_t']:.2f}")
    ax2.set_xlabel("PnL")
    ax2.set_ylabel("Frequency")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)

# Section 3: Risk Contribution
st.header("Risk Contribution")
contrib_df = pd.DataFrame({
    "Position": range(len(results['pct_contribution'])),
    "Contribution %": results['pct_contribution']
})
fig3, ax3 = plt.subplots(figsize=(12, 5))
ax3.bar(contrib_df["Position"], contrib_df["Contribution %"], color='steelblue', edgecolor='black')
ax3.set_xlabel("Position")
ax3.set_ylabel("Contribution to Risk (%)")
ax3.grid(True, alpha=0.3, axis='y')
st.pyplot(fig3)

# Section 4: Backtesting
st.header("Backtesting Results")
backtest_df = pd.DataFrame({
    "Day": range(len(results['actual_returns'])),
    "Actual Returns": results['actual_returns'],
    "VaR 95%": results['backtest_var'],
    "Breach": results['breaches']
})

fig4 = go.Figure()
fig4.add_trace(go.Scatter(y=backtest_df["Actual Returns"], mode='lines', name='Actual Returns', line=dict(color='blue')))
fig4.add_trace(go.Scatter(y=backtest_df["VaR 95%"], mode='lines', name='VaR 95%', line=dict(color='red', dash='dash')))

# Highlight breaches
breaches = backtest_df[backtest_df["Breach"] == True]
if len(breaches) > 0:
    fig4.add_trace(go.Scatter(x=breaches["Day"], y=breaches["Actual Returns"], mode='markers', 
                              name='Breaches', marker=dict(size=10, color='red', symbol='x')))

fig4.update_layout(title="Backtesting: Actual Returns vs VaR", xaxis_title="Day", yaxis_title="Returns", 
                   hovermode='x unified', height=500)
st.plotly_chart(fig4, use_container_width=True)

# Summary metrics
st.subheader("Summary")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total Breaches", len(breaches))
with col2:
    st.metric("Breach Rate", f"{len(breaches)/len(backtest_df)*100:.2f}%")
with col3:
    st.metric("Avg PnL", f"{results['portfolio_pnl'].mean():.2f}")pip install streamlit