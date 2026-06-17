# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf


# %%
assets = ['AAPL', 'MSFT', 'GOOG', 'SPY']
data = yf.download(assets, start='2018-01-01')['Close']
returns = np.log(data/data.shift(1)).dropna()
returns.columns.name = None
returns.index.name = 'Date'
returns.head()

# %%
lambda_ewma = 0.94
rolling_window = 60

volatility = pd.DataFrame(index=returns.index, columns=returns.columns, dtype=float)
volatility.iloc[0] = returns.iloc[:30].var()

for t in range(1, len(returns)):
    volatility.iloc[t] = (lambda_ewma*volatility.iloc[t-1] + (1-lambda_ewma)*(returns.iloc[t-1]**2))
volatility = np.sqrt(volatility)


correlation_matrices = []
for i in range(rolling_window,len(returns)):
    train_data = returns.iloc[i-rolling_window:i]
    corr_matrix = train_data.corr()
    correlation_matrices.append(corr_matrix)

correlation_matrix = correlation_matrices[-1]


latest_vol = volatility.iloc[-1]
cov_matrix = np.outer(latest_vol,latest_vol)*correlation_matrix.values
cov_matrix = pd.DataFrame(cov_matrix, index=returns.columns, columns=returns.columns)





# %%
#Return Distribution
returns.hist(bins=50, figsize=(5,3))
plt.suptitle("Returns Distribution")
plt.show()


# %%
#EWMA Volatility
plt.figure(figsize=(6,3))
plt.plot(volatility.index, volatility.iloc[:,0])
plt.title(f'EWMA Volatility-{returns.columns[0]}')
plt.show()


# %%
#Correlation Heatmap
plt.figure(figsize=(4,2))
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm")
plt.title("Last Correlation Matrix")
plt.show()

# %%
#Risk Measures

# %%
n_sim = 5000
confidence_level = 0.95
weights = np.ones(len(returns.columns))/len(returns.columns)

mean_returns = returns.mean()
sim_returns = np.random.multivariate_normal(
    mean= mean_returns,
    cov= cov_matrix,
    size= n_sim
)

sim_returns = pd.DataFrame(sim_returns, columns=returns.columns)
portfolio_pnl = sim_returns@weights

var_95 = np.percentile(portfolio_pnl,5)
es_95 = portfolio_pnl[portfolio_pnl<=var_95].mean()

#Student T

df = 5

t_shocks = np.random.standard_t(df=5, size=(n_sim,len(weights)))
chol = np.linalg.cholesky(cov_matrix)

sim_returns_t = t_shocks@chol.T
sim_returns_t = pd.DataFrame(sim_returns_t, columns=returns.columns)

portfolio_pnl_t = sim_returns_t @ weights

var_95_t = np.percentile(portfolio_pnl_t,5)
es_95_t = portfolio_pnl_t[portfolio_pnl_t<=var_95_t].mean()



# %%
plt.figure(figsize=(8,4))
plt.hist(portfolio_pnl, bins=50, alpha=0.6, label="Normal")
plt.hist(portfolio_pnl_t, bins=50, alpha=0.6, label="Student t")

plt.axvline(var_95, color='blue', linestyle='--', label='VaR Normal')
plt.axvline(var_95_t, color='red', linestyle='--', label='VaR Student t')

plt.title('Portfolio PnL Dist')
plt.legend()
plt.show()

# %%
#EVT
from scipy.stats import genpareto

losses = -portfolio_pnl
threshold = np.percentile(losses, 99)
tail_losses = losses[losses >= threshold]
excess_losses = tail_losses - threshold

params = genpareto.fit(excess_losses, floc=0)
xi, loc, beta = params

print("xi: ", xi)

#EVT VaR(99%)
n = len(portfolio_pnl)
nu = len(excess_losses)

evt_var = threshold + (beta / xi) * (((n / nu) * (1 - 0.99)) ** (-xi) - 1)

if xi < 1:
    evt_es = (evt_var + (beta - xi * threshold)) / (1 - xi)
else:
    evt_es = np.nan
    print("Warning: ES undefined (xi >= 1)")

print("EVT VaR: ", evt_var)
print("EVT_ES: ", evt_es)


# %%
print("Normal VaR: ", var_95)
print("Normal ES: ", es_95 )
print("Student t VaR: ", var_95_t)
print("Student t ES: ", es_95_t )


# %%
#Component ES

tail_mask = portfolio_pnl_t <= var_95_t
tail_returns = sim_returns_t[tail_mask]

component_es = (tail_returns*weights).mean()

pct_contribution = component_es/component_es.sum()

print("Component ES: ", component_es)
print("Component ES %: ", pct_contribution)

plt.figure(figsize=(8,4))
pct_contribution.plot(kind='bar')
plt.title('Component ES % Cont')
plt.show()

# %%
#stress example

stress_vol = latest_vol*1.6

stress_cov = np.outer(stress_vol, stress_vol)*corr_matrix.values
sim_stress = np.random.multivariate_normal(
    mean= mean_returns,
    cov= stress_cov,
    size= n_sim
)

portfolio_stress = sim_stress @ weights

stress_var = np.percentile(portfolio_stress, 5)
stress_es = portfolio_stress[portfolio_stress<= stress_var].mean()

print("Stress VaR: ", stress_var)
print("Stress ES: ", stress_es)

# %%
#Backtesting

window= 100
backtest_var= []
actual_returns= []

for t in range(window,len(returns)):
    data_window= returns.iloc[t-window:t]
    vol = data_window.var().values
    corr= data_window.corr().values
    cov= np.outer(np.sqrt(vol), np.sqrt(vol))*corr
    sim = np.random.multivariate_normal(
        mean= data_window.mean(),
        cov= cov,
        size= 2000
    )
    pnl = sim@weights
    var_t = np.percentile(pnl,5)
    backtest_var.append(var_t)
    actual_returns.append(returns.iloc[t]@weights)

backtest_var = pd.Series(backtest_var,index=returns.index[window:])
actual_returns = pd.Series(actual_returns, index= returns.index[window:])

breaches = actual_returns < backtest_var
breach_rate = breaches.mean()
print("Breahc Rate: ", breach_rate)



# %%
#kupiec test

import scipy.stats as stats

T = len(breaches)
x = breaches.sum()
p = 0.05

# Likelihood ratio
LR = -2 * np.log(
    ((1 - p) ** (T - x) * p ** x) /
    ((1 - x / T) ** (T - x) * (x / T) ** x)
)

p_value = 1 - stats.chi2.cdf(LR, df=1)

print("Kupiec Test Statistic:", LR)
print("Kupiec p-value:", p_value)

# %%
plt.figure(figsize=(8,4))
plt.plot(actual_returns.index, actual_returns, label="Returns")
plt.plot(backtest_var.index, backtest_var, color='red', label= "VaR")

plt.scatter(
    actual_returns.index[breaches],
    actual_returns[breaches],
    color='red',
    label='Breach'
)

plt.legend()
plt.title("Var Backtesting")
plt.show()

# %%
print("\n===== FINAL RISK SUMMARY =====")

print(f"Normal VaR: {var_95:.4f}")
print(f"Student-t VaR: {var_95_t:.4f}")
print(f"EVT VaR: {-evt_var:.4f}")

print(f"\nNormal ES: {es_95:.4f}")
print(f"Student-t ES: {es_95_t:.4f}")
print(f"EVT ES: {-evt_es:.4f}")

print(f"\nBreach Rate: {breach_rate:.4f}")
print(f"Kupiec p-value: {p_value:.4f}")

# ==============================
# EXPORT VARIABLES FOR DASHBOARD
# ==============================

def get_results():
    return {
        "portfolio_pnl": portfolio_pnl,
        "portfolio_pnl_t": portfolio_pnl_t,
        "var_95": var_95,
        "var_95_t": var_95_t,
        "evt_var": -evt_var,
        "es_95": es_95,
        "es_95_t": es_95_t,
        "evt_es": -evt_es,
        "pct_contribution": pct_contribution,
        "actual_returns": actual_returns,
        "backtest_var": backtest_var,
        "breaches": breaches
    }
