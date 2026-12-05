# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Volatility targeting: an AI trained for accuracy vs an AI trained for money
# **AI for Finance capstone. Sasha Tucakov.**
#
# **Research question:** Does a volatility forecast trained directly for portfolio performance beat
# one trained for forecast accuracy, once it is used to manage a real portfolio?
#
# The notebook runs top to bottom and rebuilds every number, table and chart in the paper.

# %% [markdown]
# ## 1. Setup
# Libraries used: pandas and numpy for the data, matplotlib for charts, PyTorch for the neural networks. All of them come pre-installed in Colab.
# The fixed seed makes every run give the same numbers.

# %%
import os, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from IPython.display import display

SEED = 0
np.random.seed(SEED)

# %% [markdown]
# ## 2. Load the data
# We use three daily series from Yahoo Finance, 1990 to November 2025:
# - **S&P 500 Total Return index** (`^SP500TR`). It includes dividends, so it shows what an investor actually earned.
# - **VIX** (`^VIX`): the market's own forecast of volatility over the next 30 days, often called the "fear index".
# - **3-month US T-bill rate** (`^IRX`, annual %): what cash earns, and what borrowing costs.
#
# The data was downloaded once (`get_data.py`) and saved with the project, so the notebook never depends on Yahoo
# being up. If the file is not next to the notebook (in Colab, for example), it is fetched from the GitHub repo.

# %%
CSV = "data/market.csv"
RAW_URL = "https://raw.githubusercontent.com/Sasha-Tucakov/vol-targeting-capstone/main/data/market.csv"
if not os.path.exists(CSV):
    os.makedirs("data", exist_ok=True)
    urllib.request.urlretrieve(RAW_URL, CSV)

raw = pd.read_csv(CSV, index_col="date", parse_dates=True)
raw.describe().round(2)

# %% [markdown]
# ## 3. Line up the three series
# The S&P and VIX trade on the same days. The T-bill series has a few missing days; on those we carry the previous
# day's rate forward (the rate barely moves day to day). Dropping those days instead would merge two days of S&P
# moves into one and distort the volatility numbers. Any day still missing the S&P or VIX is dropped.

# %%
print("Missing values per series:", raw.isna().sum().to_dict())
raw["irx"] = raw["irx"].ffill()
daily = raw.dropna()
print(f"Days in file: {len(raw)} | kept: {len(daily)} | dropped: {len(raw) - len(daily)}")
print(f"From {daily.index.min().date()} to {daily.index.max().date()}")

# %% [markdown]
# ## 4. Daily returns and volatility ingredients
# - **Daily log return**: the % move of the S&P from one close to the next, in log form, so that a week's
#   return is simply the sum of its daily returns.
# - **Realised volatility** over the last 1, 5 and 22 trading days (about a day, a week and a month).
#   These are the three ingredients of the HAR model (Corsi, 2009), the standard academic volatility forecaster.
#   Volatility is annualised (× √252 trading days), so 0.15 means 15% a year.
#
# Every one of these numbers only uses days **up to and including** the day it is dated, so nothing comes from the future.

# %%
daily["r"] = np.log(daily["sp500tr"]).diff()
daily = daily.dropna()

for n in (1, 5, 22):
    daily[f"rv{n}"] = np.sqrt((daily["r"] ** 2).rolling(n).mean() * 252)

# self-check: the 22-day vol on a given day matches a hand calculation from the 22 days ending that day
d = daily.index[100]
hand = np.sqrt((daily["r"].loc[:d].iloc[-22:] ** 2).mean() * 252)
assert np.isclose(daily.loc[d, "rv22"], hand)

# %% [markdown]
# ## 5. From days to weeks
# The portfolio is rebalanced **once a week**: at the close of the last trading day of each week (normally a
# Friday; earlier if Friday is a holiday) we decide how much S&P to hold for the following week.
#
# For each week we record:
# - **Inputs, all known at that Friday's close:** realised vol over the last 1, 5 and 22 days, the VIX close,
#   and the past week's return (markets tend to get more volatile after falls: the "leverage effect").
# - **What we try to predict (the target):** next week's realised volatility.
# - **What the portfolio then earns:** next week's S&P return, and the T-bill rate for any cash.
#
# The T-bill rate for next week is the annual rate quoted today ÷ 52. (^IRX is quoted on a "discount" basis, which
# slightly understates the true yield; the difference is under 0.01% a week, so we ignore it.)
#
# Short weeks (holidays) simply use the days they have. "Past week's return" in a 4-day week covers 4 days.
#
# ⚠️ The VIX closes at 16:15 New York time, 15 minutes after the stock market. A fund deciding at 16:00 would
# see a VIX value up to 15 minutes old. This is a small timing difference and we accept it.

# %%
week = daily.index.to_period("W-FRI")  # each day is labelled with the week (ending Friday) it belongs to
g = daily.groupby(week)

weekly = pd.DataFrame({
    "date": g.apply(lambda x: x.index[-1]),          # last trading day of the week = decision day
    "n_days": g.size(),
    "rv1": g["rv1"].last(),
    "rv5": g["rv5"].last(),
    "rv22": g["rv22"].last(),
    "vix": g["vix"].last() / 100,                      # 17.2 -> 0.172, same units as realised vol
    "ret_past": g["r"].sum(),                          # this week's log return
    "rv_week": np.sqrt(g["r"].apply(lambda x: (x ** 2).mean()) * 252),
    "irx": g["irx"].last(),
}).set_index("date")

# Next week's values, lined up on THIS week's row (that is what we forecast and what we then earn)
weekly["target_vol"] = weekly["rv_week"].shift(-1)
weekly["ret_next"] = np.exp(weekly["ret_past"].shift(-1)) - 1   # simple return held over next week
weekly["rf_next"] = weekly["irx"] / 100 / 52                     # T-bill rate known today, earned next week
weekly["n_days_next"] = weekly["n_days"].shift(-1)
weekly["target_end"] = weekly.index.to_series().shift(-1)        # last day of next week: when the target is known

weekly = weekly.dropna()          # first weeks (no 22-day history yet) and the last week (no "next week")
weekly["log_target"] = np.log(weekly["target_vol"])

FEATURES = ["rv1", "rv5", "rv22", "vix", "ret_past"]
weekly[FEATURES + ["target_vol", "ret_next", "rf_next"]].head()

# %% [markdown]
# ## 6. Checks that nothing leaks from the future
# The most dangerous mistake in a project like this is letting the model see the future. So for **every week**
# the notebook rebuilds each number again, the slow way, using only the days it is allowed to use, and stops if
# anything differs:
# 1. **Inputs** are rebuilt from the data up to the decision day only (the rest of the data is cut off).
# 2. **Target and holding return** are rebuilt from the days strictly after the decision day, up to the next
#    decision day, so they cover exactly the same days. The holding return is also checked against raw prices.
# 3. Each decision day really is the last trading day of its calendar week (checked with a second, independent
#    calendar method).
#
# Then the check itself is tested: it is run on four deliberately broken copies of the data, each using next week's
# information, and must reject all four.

# %%
iso = daily.index.isocalendar()
last_of_week = pd.Series(np.append(iso["week"].values[1:] != iso["week"].values[:-1], True), index=daily.index)

def check_no_leak(w):
    dates = w.index
    for i, today in enumerate(dates):
        row = w.iloc[i]
        past = daily.loc[:today]                         # everything known at the decision
        # (1) inputs rebuilt from the past only
        r = past["r"]
        assert np.isclose(row["rv1"], np.sqrt(r.iloc[-1] ** 2 * 252))
        assert np.isclose(row["rv5"], np.sqrt((r.iloc[-5:] ** 2).mean() * 252))
        assert np.isclose(row["rv22"], np.sqrt((r.iloc[-22:] ** 2).mean() * 252))
        assert np.isclose(row["vix"], past["vix"].iloc[-1] / 100)
        assert np.isclose(row["rf_next"], past["irx"].iloc[-1] / 100 / 52)
        this_week = r[r.index > (dates[i - 1] if i > 0 else today - pd.Timedelta(days=7))]
        assert np.isclose(row["ret_past"], this_week.sum())
        # (2) target and return from the days after today, up to the next decision day
        nxt = daily[(daily.index > today) & (daily.index <= row["target_end"])]
        assert len(nxt) == row["n_days_next"] and nxt.index[0] > today
        assert np.isclose(row["target_vol"], np.sqrt((nxt["r"] ** 2).mean() * 252))
        assert np.isclose(row["ret_next"], nxt["sp500tr"].iloc[-1] / past["sp500tr"].iloc[-1] - 1)
        # (3) decision day = last trading day of its calendar week
        assert last_of_week[today] and last_of_week[row["target_end"]]

check_no_leak(weekly)
assert weekly.index.is_monotonic_increasing and weekly.index.is_unique
print(f"All timing checks passed on all {len(weekly)} weeks.")

# Test of the test: four deliberately broken copies of the data, each sneaking in next week's information.
# The check must reject every one of them.
broken = {
    "past return replaced by next week's": lambda w: w.assign(ret_past=w["ret_past"].shift(-1)),
    "22-day vol taken from a week later":  lambda w: w.assign(rv22=w["rv22"].shift(-1)),
    "VIX taken from a week later":         lambda w: w.assign(vix=w["vix"].shift(-1)),
    "target = this week's vol, not next":  lambda w: w.assign(target_vol=w["rv_week"]),
}
for name, corrupt in broken.items():
    try:
        check_no_leak(corrupt(weekly.copy()))
        raise RuntimeError(f"Leak NOT caught: {name}")
    except AssertionError:
        print(f"Caught as expected: {name}")
print(f"Decision days that were not a Friday (Friday holiday): {(weekly.index.day_of_week != 4).sum()}")

# %% [markdown]
# **Data quality note.** A few days in the Yahoo index show exactly zero change, where the real index moved (a stale
# price). Weekly returns are unaffected (the move shows up the next day); only the split of volatility between two
# days is slightly off. We report them and keep them.

# %%
zero = daily.index[daily["r"] == 0]
print(f"Days with exactly zero S&P change: {len(zero)} ->", [d.date().isoformat() for d in zero])

# %% [markdown]
# ## 7. Sanity checks on the dataset
# Does the data look like the real market? We expect roughly 1,860 weeks, average weekly volatility around 15%
# (a bit below the VIX, which normally sits above realised volatility), and spikes in 2008 and March 2020.
# Note: the data ends in November 2025, so 2025 is a partial year (January to November).

# %%
assert weekly.notna().all().all()
print(f"Weeks: {len(weekly)} | from {weekly.index.min().date()} to {weekly.index.max().date()}")
print(f"Short weeks (fewer than 5 trading days): {(weekly['n_days'] < 5).sum()}")
print(f"Weekly S&P return: mean {weekly['ret_next'].mean():.4%}, annualised ≈ {weekly['ret_next'].mean() * 52:.1%}")
print(weekly[["target_vol", "vix", "rv22"]].describe().round(3))
print("\nThe five most volatile weeks:")
print(weekly["target_vol"].nlargest(5).round(2))

assert 0.13 < weekly["target_vol"].mean() < 0.17   # average of weekly vols; below VIX as expected
assert weekly["target_vol"].max() < 2.0            # even March 2020 stayed below 200%

# %%
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(weekly.index, weekly["target_vol"], lw=0.6, label="Realised volatility (next week)")
ax.plot(weekly.index, weekly["vix"], lw=0.6, alpha=0.7, label="VIX (the market's forecast)")
ax.set_ylabel("Annualised volatility")
ax.set_title("S&P 500 weekly volatility, 1990-2025")
ax.legend()
plt.show()

# %% [markdown]
# # Part 2: the portfolios
# ## 8. How a forecast becomes a portfolio
# Every strategy holds the S&P 500 plus cash. Each Friday it sets the share in the S&P:
#
# **weight = target volatility ÷ forecast volatility**, kept between 0% and 150%.
#
# If we expect a calm week (forecast 10%) we hold 150% (capped); if we expect a storm (forecast 40%) we hold 37.5%.
# The target is **15% a year**, fixed in advance. Above 100% the portfolio borrows at the T-bill rate (a real
# investor would pay a little more than that; we note this as a limitation).
#
# Each week the portfolio earns: weight × S&P return + (1 − weight) × T-bill rate − trading cost.
# The trading cost is **0.05% of the amount traded** (5 basis points × the change in weight).
#
# We judge results mainly by the **Sharpe ratio** (return above cash per unit of risk, per year) and the **maximum
# drawdown** (the worst fall from a peak). Raw returns are misleading here: the managed portfolios aim for 15% risk,
# below the S&P's own ~19%, so they are expected to earn less while taking less risk.

# %%
TARGET_VOL, MAX_W, COST = 0.15, 1.5, 0.0005

def weights_from(forecast, max_w=MAX_W):
    return (TARGET_VOL / forecast).clip(0, max_w)

def portfolio_returns(w, data, cost=COST, borrow_spread=0.0):
    # shortcut: turnover ignores weight drift within the week and the first week's entry trade; both are small, upgrade if costs matter
    turnover = w.diff().abs().fillna(0)
    borrowed = (w - 1).clip(lower=0)            # share above 100% is borrowed; a spread (annual) can be added on it
    return w * data["ret_next"] + (1 - w) * data["rf_next"] - cost * turnover - borrowed * borrow_spread / 52

def summary(ret, data, w):
    excess = ret - data["rf_next"]
    wealth = pd.concat([pd.Series([1.0]), (1 + ret).cumprod()])   # start at 1 so a first-week loss counts
    years = (data.index[-1] - data.index[0]).days / 365.25 + 1 / 52
    return pd.Series({
        "Sharpe": excess.mean() / excess.std() * np.sqrt(52),
        "Annual return": wealth.iloc[-1] ** (1 / years) - 1,
        "Volatility": ret.std() * np.sqrt(52),
        "Max drawdown": (wealth / wealth.cummax() - 1).min(),
        "Avg weight": w.mean(),
        "Weeks at 150% cap": (w >= MAX_W).mean(),
        "Turnover/yr": w.diff().abs().sum() / years,
    })

# self-check on a hand example: weight 1.5 in a week where S&P +2% and cash 0.1%, after moving from 1.0
toy = pd.DataFrame({"ret_next": [0.0, 0.02], "rf_next": [0.001, 0.001]})
r = portfolio_returns(pd.Series([1.0, 1.5]), toy)
assert np.isclose(r.iloc[1], 1.5 * 0.02 + (-0.5) * 0.001 - 0.0005 * 0.5)   # borrowing 50% costs the T-bill rate
assert weights_from(pd.Series([0.05, 0.15, 0.60])).tolist() == [1.5, 1.0, 0.25]

# %% [markdown]
# ## 9. Walk-forward testing: no peeking at the future
# The models are tested the way they would have been used in real time. Every January from 2007 to 2025:
# 1. **Train** on all weeks whose outcome was known before 1 January of that year.
# 2. **Forecast** each week of the year ahead, without updating the model.
# 3. Move forward one year and repeat, with the extra year added to the training data.
#
# So the 2008 crash is forecast by a model trained only on 1990–2007, and Covid by one trained on 1990–2019.
# A week belongs to the year in which its outcome is known (its `target_end`), so no week falls between two years.
#
# **Level calibration (applied identically to every model).** After each refit, the model's forecasts are multiplied
# by one constant so that, *on the training data*, their average equals the average actual volatility.
# Every model gets the same tune-up, so they are compared on the same scale. The same constant is then used unchanged
# for the year ahead. This matters most for the money-trained network: a Sharpe ratio does not care about the overall
# level of the weights, only about when they go up or down, so its raw forecast has no meaningful level.
#
# **Non-stationarity.** Markets change over time, so a model fitted on old data can go stale. Three choices deal with
# it: volatility is modelled in logs (its swings are more stable), inputs are returns rather than prices, and every
# model is refitted each year on a training window that grows to include the most recent data.

# %%
TEST_YEARS = range(2007, 2026)

# Model inputs, the same for the linear model and both neural networks. Volatilities enter as logs (they are skewed
# and multiply rather than add); last week's return enters as is.
X_COLS = ["log_rv1", "log_rv5", "log_rv22", "log_vix", "ret_past"]
for c in ["rv1", "rv5", "rv22", "vix"]:
    weekly[f"log_{c}"] = np.log(weekly[c].clip(lower=0.001))   # floor at 0.1%/yr so log() works on near-zero days
print("Weeks where the 0.1% floor on 1-day volatility applies:", (weekly["rv1"] < 0.001).sum())

# RiskMetrics EWMA volatility (J.P. Morgan, 1996), the bank standard from the course's Lab 8: each day keeps 94% of
# yesterday's variance and takes 6% from today's squared return. Uses only days up to the decision day.
daily["ewma"] = np.sqrt((daily["r"] ** 2).ewm(alpha=0.06, adjust=False).mean() * 252)
weekly["log_ewma"] = np.log(daily.loc[weekly.index, "ewma"])
INPUTS = X_COLS + ["log_ewma"]   # everything a model may look at (all known at the decision); targets are never passed

def calibrate(log_raw, log_target):
    """The level calibration, in log form: the shift that makes mean(forecast) = mean(actual vol) on training data."""
    return np.log(np.exp(log_target).mean()) - np.log(np.exp(log_raw).mean())

train_sharpe = {}   # Sharpe each model achieved on its own training years, per refit

def sharpe_of(forecast, data):
    excess = portfolio_returns(weights_from(forecast), data) - data["rf_next"]
    return excess.mean() / excess.std() * np.sqrt(52)

def walk_forward(fit, name):
    """fit(train) returns a function that maps the model inputs to a forecast of LOG volatility."""
    out, train_sharpe[name] = [], []
    for year in TEST_YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        train = weekly[weekly["target_end"] < start]
        test = weekly[weekly["target_end"].dt.year == year]
        assert train["target_end"].max() < start <= test["target_end"].min()      # refit-boundary rule
        assert train.index.intersection(test.index).empty
        predict = fit(train)
        shift = calibrate(np.asarray(predict(train[INPUTS])), train["log_target"].values)   # training data only
        out.append(pd.Series(np.exp(np.asarray(predict(test[INPUTS])) + shift), index=test.index))
        train_sharpe[name].append(sharpe_of(pd.Series(np.exp(np.asarray(predict(train[INPUTS])) + shift), index=train.index), train))
    return pd.concat(out)

# %% [markdown]
# ## 10. The benchmarks
# 1. **Buy & hold:** 100% S&P every week.
# 2. **Constant risk (no timing):** a fixed S&P share for the whole year, set so that the portfolio would have had 15%
#    volatility over the training years (share = 15% ÷ the S&P's volatility over those years). It aims at the same
#    risk as the other strategies but never reacts to the market. It answers the question "is the gain just from
#    holding less stock?"
# 3. **Trailing-volatility rule:** forecast = the last 22 trading days' realised volatility. No fitting at all.
#    (Only the common level tune-up is applied.) This is the rule volatility-targeting funds actually use, and the one behind Moreira & Muir (2017).
# 4. **EWMA (RiskMetrics):** the volatility measure banks use for risk limits, taught in Lab 8: an average of past
#    squared returns in which each older day counts 6% less. No fitting except the common level tune-up.
# 5. **Linear model (HAR-X):** a linear regression of next week's log volatility on the same five inputs the neural
#    networks get. HAR is the standard academic volatility model (Corsi, 2009); "X" means extra inputs (VIX and last
#    week's return). Giving it the networks' exact inputs means any gap later is down to the model, not the data.

# %%
def fit_linear(train):
    X = np.column_stack([np.ones(len(train)), train[X_COLS]])
    beta = np.linalg.lstsq(X, train["log_target"], rcond=None)[0]
    return lambda d: np.column_stack([np.ones(len(d)), d[X_COLS]]) @ beta

def fit_trailing(train):
    return lambda d: d["log_rv22"].values          # no fitting; only the common calibration is applied

def fit_ewma(train):
    return lambda d: d["log_ewma"].values

test = weekly[weekly["target_end"].dt.year.isin(TEST_YEARS)].copy()
forecasts = {
    "Constant risk": pd.concat([   # not a forecast model, so no calibration: the S&P's own volatility over the training years
        pd.Series(weekly.loc[weekly["target_end"] < f"{y}-01-01", "ret_next"].std() * np.sqrt(52),
                  index=test.index[test["target_end"].dt.year == y]) for y in TEST_YEARS]),
    "Trailing-vol rule": walk_forward(fit_trailing, "Trailing-vol rule"),
    "EWMA (RiskMetrics)": walk_forward(fit_ewma, "EWMA (RiskMetrics)"),
    "Linear (HAR-X)": walk_forward(fit_linear, "Linear (HAR-X)"),
}
assert all(f.index.equals(test.index) for f in forecasts.values())   # every test week forecast exactly once
print(f"Test period: decisions from {test.index.min().date()} to {test.index.max().date()} ({len(test)} weeks held in 2007-2025)")

# %% [markdown]
# ## 11. The two neural networks
# Both networks are **identical**: same inputs (the five above), same size (two hidden layers of 16 units), same random
# starting points, same training budget and the same tuning procedure. **The only difference is what they are
# rewarded for during training:**
#
# - **AI trained for accuracy:** penalised for how far each forecast is from the actual volatility (mean squared
#   error of log volatility). This is the standard way to train a forecaster.
# - **AI trained for money:** its forecasts are turned into portfolio weights (with the same rule and the same level
#   tune-up as every other model), and it is rewarded for the **Sharpe ratio of that portfolio after trading costs**
#   over the training years. It never sees a "right answer" for volatility; it only learns which forecasts lead to
#   better risk-adjusted returns.
#
# Three technical details:
# - **Both networks' raw forecasts are kept between 3% and 100% a year**, the range weekly S&P volatility stayed in
#   during 98.8% of weeks since 1990 (the level tune-up is applied afterwards, so final forecasts can move a little
#   outside it). The limit rules out impossible numbers, such as a 0.3% forecast that would put the portfolio at
#   maximum leverage. It does not stop the network from jumping between the two ends of the range, and section 18
#   shows that the money network still does. Section 14 reruns it with a much wider range (1% to 300%).
# - During training the 150% cap is a smooth curve instead of a hard corner (a hard cap gives the network no signal
#   to learn from once it is reached). It is a little gentler than the real rule below the cap; the real hard cap is
#   used for all tuning scores and all results.
# - The level tune-up is applied inside the money network's training too, so it is trained on exactly the rule it
#   is later used with.
#
# **Tuning, without touching test data.** In each yearly refit, the last four years of the training window are held
# back as a validation set (with a two-week gap). Each network picks its own number of training rounds and one
# setting (weight decay: how strongly large weights are discouraged, from 0, 0.0001, 0.001) by **its own goal** on
# that validation set: lowest error for the accuracy network, highest Sharpe for the money network. It is then
# retrained on the full training window with those settings.
#
# **Note:** the money network often picks the earliest checkpoint (25 rounds): on validation data its Sharpe ratio was
# usually best before much training had happened, an early sign that what it learns from the training years does
# not carry over.
#
# **Five random starts.** Each network is trained from 5 different random starting points and the 5 forecasts are
# averaged, so one lucky start cannot decide the result. Tuning scores the averaged forecast, exactly as it is used.

# %%
torch.set_num_threads(os.cpu_count() or 1)
SEEDS, HIDDEN, LR, MAX_EPOCHS, CHECK_EVERY = 5, 16, 0.01, 500, 25
LOG_LO, LOG_HI = np.log(0.03), np.log(1.0)
VAL_YEARS = 4
print(f"Weeks with realised volatility between 3% and 100%: {weekly['target_vol'].between(0.03, 1.0).mean():.1%}")
WEIGHT_DECAYS = [0.0, 1e-4, 1e-3]

def init_nets(n_seeds, seed=SEED):
    """5 small networks stored side by side so they train in one go (each has its own weights).
    Each network is: 5 inputs -> 16 units -> 16 units -> 1 output, like keras Sequential([Dense(16, relu),
    Dense(16, relu), Dense(1)]). The weights of all 5 are kept in arrays with one slice per network."""
    torch.manual_seed(seed)
    def layer(n_in, n_out):
        lim = 1 / np.sqrt(n_in)   # PyTorch's default starting range
        return [((torch.rand(n_seeds, n_in, n_out) * 2 - 1) * lim).requires_grad_(),
                ((torch.rand(n_seeds, 1, n_out) * 2 - 1) * lim).requires_grad_()]
    return layer(len(X_COLS), HIDDEN) + layer(HIDDEN, HIDDEN) + layer(HIDDEN, 1)

def forward(p, X):
    h = torch.relu(X @ p[0] + p[1])      # hidden layer 1: weighted sum of the inputs, negatives set to zero (ReLU)
    h = torch.relu(h @ p[2] + p[3])      # hidden layer 2: the same again
    z = (h @ p[4] + p[5]).squeeze(-1)    # output layer: one number per week
    return LOG_LO + (LOG_HI - LOG_LO) * torch.sigmoid(z)   # one log-vol forecast per network per week, kept in 3%-100%

def torch_calibrate(log_raw, log_target):
    # the level tune-up of section 9, one shift per network: makes mean(forecast) = mean(actual vol) on this data
    return torch.log(torch.exp(log_target).mean()) - torch.log(torch.exp(log_raw).mean(dim=-1, keepdim=True))

def sharpe_loss(log_fc, y):
    w = TARGET_VOL / torch.exp(log_fc)
    w = MAX_W * torch.tanh(w / MAX_W)             # smooth version of the 0-150% cap, for training only:
                                                  # rises like w for small weights and bends gently towards 150%
    turnover = torch.cat([torch.zeros_like(w[..., :1]), (w[..., 1:] - w[..., :-1]).abs()], dim=-1)
    excess = w * y["ret_next"] + (1 - w) * y["rf_next"] - COST * turnover - y["rf_next"]
    return -(excess.mean(-1) / (excess.std(-1) + 1e-8))      # one value per network

def ensemble(p, X, shift):
    """The forecast actually used: each network put on the common scale, then the 5 averaged (in volatility terms)."""
    return torch.log(torch.exp(forward(p, X) + shift).mean(0))

def score(kind, log_fc, y):
    """Validation score of the averaged forecast, lower is better: error for accuracy, -Sharpe (hard cap) for money."""
    if kind == "accuracy":
        return ((log_fc - y["log_target"]) ** 2).mean().item()
    w = (TARGET_VOL / torch.exp(log_fc)).clamp(0, MAX_W)
    turnover = torch.cat([torch.zeros(1), (w[1:] - w[:-1]).abs()])
    excess = w * y["ret_next"] + (1 - w) * y["rf_next"] - COST * turnover - y["rf_next"]
    return -(excess.mean() / excess.std()).item()

def loss_per_net(kind, p, X, y, shift=None):
    raw = forward(p, X)
    if kind == "accuracy":
        return ((raw - y["log_target"]) ** 2).mean(-1)
    # money: apply the level calibration first (computed on this same data unless a shift is given)
    shift = torch_calibrate(raw, y["log_target"]) if shift is None else shift
    return sharpe_loss(raw + shift, y)

def to_tensors(d, mean, std):
    X = torch.tensor(((d[X_COLS] - mean) / std).values, dtype=torch.float32)
    y = {c: torch.tensor(d[c].values, dtype=torch.float32) for c in ["log_target", "ret_next", "rf_next"]}
    return X, y

def train_nets(kind, d, wd, epochs, mean, std, val=None):
    """Train 5 networks on d. If val is given, also return the validation score every CHECK_EVERY rounds."""
    p = init_nets(SEEDS)
    opt = torch.optim.Adam(p, lr=LR, weight_decay=wd)
    X, y = to_tensors(d, mean, std)
    if val is not None:
        Xv, yv = to_tensors(val, mean, std)
    scores = []
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        loss_per_net(kind, p, X, y).sum().backward()   # the 5 networks share nothing, so summing trains each separately
        opt.step()
        if val is not None and epoch % CHECK_EVERY == 0:
            with torch.no_grad():
                shift = torch_calibrate(forward(p, X), y["log_target"])   # calibration from the training part only
                scores.append(score(kind, ensemble(p, Xv, shift), yv))
    return p, scores

def fit_nn(kind, weight_decays=WEIGHT_DECAYS):
    def fit(train):
        # validation = last VAL_YEARS years of the training window, after a two-week gap
        val_start = train.index[-1] - pd.DateOffset(years=VAL_YEARS)
        tr = train[train["target_end"] < val_start]
        va = train[train.index > tr["target_end"].max() + pd.Timedelta(days=7)]
        tr_mean, tr_std = tr[X_COLS].mean(), tr[X_COLS].std()       # scaling for tuning: from the training part only
        best = min(((s, wd, CHECK_EVERY * (i + 1)) for wd in weight_decays
                    for i, s in enumerate(train_nets(kind, tr, wd, MAX_EPOCHS, tr_mean, tr_std, val=va)[1])))
        mean, std = train[X_COLS].mean(), train[X_COLS].std()      # scaling for the final refit: full training window
        _, wd, epochs = best
        chosen.append({"model": kind, "test_year": train["target_end"].max().year + 1, "weight_decay": wd, "epochs": epochs})
        p, _ = train_nets(kind, train, wd, epochs, mean, std)       # retrain on the full window
        X, y = to_tensors(train, mean, std)
        with torch.no_grad():
            seed_shift = torch_calibrate(forward(p, X), y["log_target"])   # put each network on the same scale first
        def predict(d):
            with torch.no_grad():
                Xd = torch.tensor(((d[X_COLS] - mean) / std).values, dtype=torch.float32)
                return ensemble(p, Xd, seed_shift).numpy()
        return predict
    return fit

# self-check: the Sharpe loss on a hand example (constant 100% weight -> the S&P's own Sharpe)
y_toy = {"ret_next": torch.tensor([0.01, -0.02, 0.03]), "rf_next": torch.zeros(3), "log_target": torch.zeros(3)}
w1 = torch.full((1, 3), np.log(TARGET_VOL / (MAX_W * np.arctanh(1 / MAX_W))))   # forecast that gives exactly w = 1
ex = y_toy["ret_next"]
assert torch.isclose(sharpe_loss(w1, y_toy)[0], -(ex.mean() / ex.std()), atol=1e-4)

# %%
import time
chosen = []
t0 = time.time()
forecasts["AI trained for accuracy"] = walk_forward(fit_nn("accuracy"), "AI trained for accuracy")
forecasts["AI trained for money"] = walk_forward(fit_nn("money"), "AI trained for money")
print(f"Both networks trained on all {len(TEST_YEARS)} years in {(time.time() - t0) / 60:.1f} minutes")
pd.DataFrame(chosen).pivot(index="test_year", columns="model", values=["weight_decay", "epochs"])

# %% [markdown]
# ## 12. Results (test period 2007–2025)
# **Main table**, after trading costs. The second table repeats it with no costs, to show how much trading costs matter.

# %%
def results_table(forecasts, cost=COST):
    rows = {"Buy & hold": summary(test["ret_next"], test, pd.Series(1.0, index=test.index))}
    for name, f in forecasts.items():
        w = weights_from(f)
        rows[name] = summary(portfolio_returns(w, test, cost), test, w)
    return pd.DataFrame(rows).T

fmt = {"Sharpe": "{:.2f}", "Annual return": "{:.1%}", "Volatility": "{:.1%}", "Max drawdown": "{:.1%}",
       "Avg weight": "{:.0%}", "Weeks at 150% cap": "{:.0%}", "Turnover/yr": "{:.1f}"}
main = results_table(forecasts)
print("After costs:"); display(main.style.format(fmt))
print("Before costs:"); display(results_table(forecasts, cost=0).style.format(fmt))

# %% [markdown]
# **Accuracy:** measured as in the course's Lab 8, by **R²** on log volatility (after level calibration): the share
# of the week-to-week variation in volatility that the forecast explains. 1 would be perfect; 0 is no better than
# always forecasting the average; below 0 is worse than that. Later this is put next to the Sharpe ratios: is the
# most accurate forecast also the one that makes the most money?

# %%
def r2(f):
    y = test["log_target"]
    return 1 - ((np.log(f) - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()

accuracy = pd.Series({name: r2(f) for name, f in forecasts.items()}, name="R² (log vol)")
accuracy.round(3)

# %% [markdown]
# ## 13. Training years vs test years
# How well did each model's portfolio do on the years it was trained on, compared with the years it had never seen?
# Two cautions when reading this table. The money network was trained to maximise exactly this training Sharpe, so it
# is bound to look best there; the other models were not. And the training years (mostly the 1990s and 2000s) differ
# from the test years: the trailing-vol rule, which learns nothing, also scores differently on the two. So compare
# each model's gap with the trailing rule's gap, not with zero. A gap much larger than the trailing rule's means the
# model memorised the past instead of learning something that lasts ("overfitting").

# %%
overfit = pd.DataFrame({
    "Sharpe in training years (avg of refits)": {k: np.mean(v) for k, v in train_sharpe.items()},
    "Sharpe in test years": main["Sharpe"],
}).dropna()
overfit.round(2)

# %% [markdown]
# ## 14. Robustness checks on the networks
# Two checks, both added after seeing the main results, so they are reported separately and do not replace them:
# 1. **Stronger regularisation:** could the money network do better if it were held back harder from memorising?
#    Both networks are retrained with a stronger weight-decay menu (0.001, 0.01, 0.1) instead of (0, 0.0001, 0.001).
# 2. **No forecast limit:** the money network retrained with its raw forecasts allowed between 1% and 300% a year
#    instead of 3% to 100%.

# %%
STRONG = [1e-3, 1e-2, 1e-1]
chosen = []
robust = {
    "AI for accuracy (strong reg.)": walk_forward(fit_nn("accuracy", STRONG), "AI for accuracy (strong reg.)"),
    "AI for money (strong reg.)": walk_forward(fit_nn("money", STRONG), "AI for money (strong reg.)"),
}
# The money network without the 3%-100% limit (range 1%-300%, everything else as in section 11)
LOG_LO, LOG_HI = np.log(0.01), np.log(3.0)
robust["AI for money (no 3-100% limit)"] = walk_forward(fit_nn("money"), "AI for money (no 3-100% limit)")
LOG_LO, LOG_HI = np.log(0.03), np.log(1.0)   # restore
robust_table = results_table(robust).drop(index="Buy & hold")
robust_table["Sharpe in training years"] = [np.mean(train_sharpe[k]) for k in robust_table.index]
robust_table["R² (log vol)"] = [r2(f) for f in robust.values()]
display(robust_table.round(3))

# %% [markdown]
# ## 15. Does the most accurate forecast make the most money?
# The punchline table: each model's forecast accuracy next to the money its portfolio made. If accuracy were all
# that mattered, the two rankings would match. (Equal values share a rank. The linear model and the accuracy network
# are effectively tied on accuracy: they differ only in the third decimal.)

# %%
punchline = pd.DataFrame({"Forecast accuracy (R², higher = better)": accuracy,
                          "Sharpe ratio after costs": main["Sharpe"].drop("Buy & hold")})
punchline["Accuracy rank"] = punchline.iloc[:, 0].round(2).rank(ascending=False, method="min").astype(int)
punchline["Money rank"] = punchline.iloc[:, 1].round(2).rank(ascending=False, method="min").astype(int)
punchline.sort_values("Accuracy rank").round(3)

# %% [markdown]
# **A note on the accuracy scores.** The level tune-up matches each model's *average* forecast to the average actual
# volatility. Measured in logs, as R² is, this leaves every forecast a little too high on average, which lowers all
# R² values somewhat. The "Constant risk" number is the S&P's past volatility, not a forecast of next week, which is
# why it scores below zero.

# %%
strategy_returns = {"Buy & hold": test["ret_next"],
                    **{k: portfolio_returns(weights_from(f), test) for k, f in forecasts.items()}}

# %% [markdown]
# ## 16. Is the difference real, or luck?
# Nineteen years of weekly returns is still a small sample, so two Sharpe ratios can differ by chance. A **block
# bootstrap** estimates how much: it rebuilds 5,000 alternative histories by stitching together random chunks of the
# real test period (chunks, not single weeks, so calm and stormy spells stay together), and recomputes the Sharpe
# difference in each. The same chunks are used for both strategies, so they are compared on identical market
# conditions.
#
# **How to read it:** if the 95% range of the difference does not include zero, the difference is unlikely to be luck.
# Volatility regimes can last months, so the test is repeated with chunks of 6, 13 (a quarter) and 26 weeks.

# %%
def bootstrap_sharpe_diff(name_a, name_b, block, n=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    ex = {k: (strategy_returns[k] - test["rf_next"]).values for k in (name_a, name_b)}
    T = len(test)
    starts = rng.integers(0, T, size=(n, -(-T // block)))
    idx = ((starts[:, :, None] + np.arange(block)) % T).reshape(n, -1)[:, :T]   # circular blocks, trimmed to T weeks
    sr = {k: v[idx].mean(1) / v[idx].std(1) * np.sqrt(52) for k, v in ex.items()}
    lo, hi = np.percentile(sr[name_a] - sr[name_b], [2.5, 97.5])
    return lo, hi

def sharpe_ret(name):
    ex = strategy_returns[name] - test["rf_next"]
    return ex.mean() / ex.std() * np.sqrt(52)

pairs = [("Trailing-vol rule", "Buy & hold"), ("Trailing-vol rule", "Constant risk"),
         ("Trailing-vol rule", "Linear (HAR-X)"), ("Trailing-vol rule", "EWMA (RiskMetrics)"),
         ("Trailing-vol rule", "AI trained for accuracy"), ("AI trained for accuracy", "AI trained for money"),
         ("Linear (HAR-X)", "AI trained for money"), ("Trailing-vol rule", "AI trained for money")]
rows = []
for a, b in pairs:
    row = {"Comparison (A vs B)": f"{a} vs {b}", "Sharpe A − B": sharpe_ret(a) - sharpe_ret(b)}
    for block in (6, 13, 26):
        lo, hi = bootstrap_sharpe_diff(a, b, block)
        row[f"95% range, {block}-wk chunks"] = f"{lo:+.2f} to {hi:+.2f}" + ("" if lo < 0 < hi else "  *")
    rows.append(row)
boot = pd.DataFrame(rows).set_index("Comparison (A vs B)")
print("* = the 95% range excludes zero")
boot.round(2)

# %% [markdown]
# ## 17. Growth of €1 invested at the start of 2007
# Log scale, so equal percentage moves look the same size at any point in time.

# %%
from matplotlib.ticker import ScalarFormatter
start_date = test.index[0]                      # the first decision; each return is plotted when it is earned
fig, ax = plt.subplots(figsize=(10, 4.5))
for name, ret in strategy_returns.items():
    wealth = pd.concat([pd.Series([1.0], index=[start_date]),
                        pd.Series((1 + ret).cumprod().values, index=test["target_end"])])
    ax.plot(wealth.index, wealth, label=name, lw=1, **({"color": "black"} if name == "Buy & hold" else {}))
ax.set_yscale("log")
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.set_ylabel("Value of €1 (log scale)")
ax.set_title("Growth of €1, 2007-2025, after trading costs")
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# ## 18. How the two networks behave differently
# The share of the portfolio in the S&P each week. This shows *why* the results differ: the accuracy network moves
# its position gradually, while the money network jumps between the 150% cap and much lower positions from week to
# week.

# %%
fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
for ax, name in zip(axes, ["AI trained for accuracy", "AI trained for money"]):
    ax.plot(test.index, weights_from(forecasts[name]), lw=0.6)
    ax.set_ylabel("S&P share")
    ax.set_ylim(0, 1.6)
    ax.set_title(name, fontsize=10)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 19. Crisis periods
# Return and worst fall of each portfolio in three market crises: the 2008 financial crisis (September 2008 to
# March 2009), the Covid crash (February to April 2020) and the 2022 bear market. Each window uses whole weeks: the
# weeks whose holding period ends inside it (dates printed above the table).

# %%
CRISES = {"2008 crisis": ("2008-09-01", "2009-03-31"), "Covid 2020": ("2020-02-19", "2020-04-30"),
          "2022": ("2022-01-01", "2022-12-31")}

def period_stats(ret):
    wealth = pd.concat([pd.Series([1.0]), (1 + ret).cumprod()])
    return wealth.iloc[-1] - 1, (wealth / wealth.cummax() - 1).min()

rows = {}
for crisis, (a, b) in CRISES.items():
    in_window = (test["target_end"] >= a) & (test["target_end"] <= b)
    held = test.index[in_window]
    print(f"{crisis}: held from {held[0].date()} to {test.loc[held[-1], 'target_end'].date()} ({in_window.sum()} weeks)")
    for name, ret in strategy_returns.items():
        r, fall = period_stats(ret[in_window])
        rows.setdefault(name, {}).update({(crisis, "Return"): r, (crisis, "Worst fall"): fall})
crisis_table = pd.DataFrame(rows).T
crisis_table.style.format("{:.1%}")

# %% [markdown]
# ## 20. Robustness: sub-periods and different cost assumptions
# Do the conclusions depend on the period or on the cost assumptions? The first table splits the test into two
# halves. The second recomputes every Sharpe ratio under harsher assumptions: higher trading costs, a 1% a year extra
# cost on borrowed money, and no borrowing at all (S&P share capped at 100%).

# %%
halves = {"2007-2015": test["target_end"].dt.year <= 2015, "2016-2025": test["target_end"].dt.year >= 2016}
sub = pd.DataFrame({h: {k: (r[m] - test["rf_next"][m]).mean() / (r[m] - test["rf_next"][m]).std() * np.sqrt(52)
                        for k, r in strategy_returns.items()} for h, m in halves.items()})
print("Sharpe ratio after costs, by half:"); display(sub.round(2))

def sharpe_under(f, **kw):
    max_w = kw.pop("max_w", MAX_W)
    r = portfolio_returns(weights_from(f, max_w), test, **kw)
    ex = r - test["rf_next"]
    return ex.mean() / ex.std() * np.sqrt(52)

scenarios = {"No costs": dict(cost=0), "5 bps (main)": dict(), "10 bps": dict(cost=0.001),
             "20 bps": dict(cost=0.002), "5 bps + 1%/yr borrowing spread": dict(borrow_spread=0.01),
             "5 bps, no borrowing (cap 100%)": dict(max_w=1.0)}
sens = pd.DataFrame({sc: {k: sharpe_under(f, **dict(kw)) for k, f in forecasts.items()} for sc, kw in scenarios.items()})
sens.loc["Buy & hold"] = sharpe_ret("Buy & hold")
print("Sharpe ratio under different cost assumptions:"); display(sens.round(2))

# %% [markdown]
# ## 21. What the results say
# *(Numbers below are from the reference run. A different machine can shift the networks' figures in the second
# decimal; the tables above are always the current ones.)*
#
# **1. Volatility targeting reduced the worst losses; its Sharpe gain is too small to be sure of.** The trailing-vol rule had
# a Sharpe ratio of 0.67 against 0.58 for buy-and-hold, and its worst fall was −36% against −55%. In the 2008 crisis
# it lost about 15% while buy-and-hold lost about 35%. Holding less stock does not explain this: the constant-risk
# portfolio, which aims at the same risk but never changes its share, fell as far as buy-and-hold. The Sharpe gain
# itself is not statistically secure: the bootstrap range for trailing rule minus buy-and-hold runs from about −0.13
# to +0.31 (section 16). The protection is also uneven. In the Covid crash, which came within days, the trailing rule
# lost slightly more than buy-and-hold over the period (−18% against −16%), although its worst fall was smaller.
#
# **2. Among the four volatility forecasters, the more accurate ones made less money.** The linear model and the
# accuracy network explain about 55% of the week-to-week variation in volatility, the EWMA 39% and the trailing rule
# 36%. Their Sharpe ratios come in the opposite order: trailing rule 0.67, EWMA 0.65, accuracy network 0.61, linear
# model 0.59. The individual gaps are small. Of the three tested in section 16, only trailing rule against linear
# model (0.08) has a bootstrap range that stays above zero, just, and only with 13- and 26-week chunks; trailing rule
# against EWMA (0.02) and against the accuracy network (0.06) could be chance. The pattern is consistent, though: the
# trailing rule beat both the linear model and the accuracy network in each half of the test period, with no costs,
# with higher costs and without borrowing (section 20). Trading costs
# explain little of it, because the order is the same before costs. Across all six models the rankings do agree at
# the bottom: the money network is both the least accurate and the worst performer.
#
# **3. Training directly for money did worse.** The money network had the lowest Sharpe ratio (0.42), the highest
# volatility (21% against a 15% target) and the deepest fall (−62%). It traded five times as often as the trailing
# rule and sat at the 150% cap in 54% of weeks. On its own training years its Sharpe ratio averaged 1.16, more than
# double any other model's; on the test years it was the worst. Its weights (section 18) jump between the cap and
# much lower positions from one week to the next. Its average S&P share (115%) is the same as the accuracy network's,
# so its extra risk came from how its position moved. The likely explanation, which this notebook does not test
# directly, is that it learned to time returns from patterns in past weeks that did not repeat. The result held under two further versions (section 14): with much
# stronger regularisation (Sharpe 0.50) and without the 3%–100% forecast limit (0.39). The bootstrap ranges for the
# money network against the three models it was tested against (trailing rule, linear model, accuracy network) all
# include zero, narrowly against the trailing rule, so the evidence supports "no benefit from training for money"
# and is too weak to show harm.
#
# **4. The network added nothing over a linear model.** Given the same five inputs, the accuracy network and the
# linear model reached the same accuracy (R² 0.549 and 0.550) and similar Sharpe ratios (0.61 and 0.59). This echoes
# the course's Lab 8.1, where a linear regression on the 30 days of inputs beat the LSTM.
#
# **What a fund manager could take from this.** A simple volatility rule protected the portfolio in two of the three
# crises without lowering returns. A better volatility forecast did not improve it, and an AI rewarded directly for
# profit chased past returns. Before paying for a more sophisticated model, a fund should check it against the
# trailing-vol rule on risk-adjusted returns after costs. No model in this study had a higher Sharpe ratio than it.

# %% [markdown]
# ## 22. Limits of this study
# - **One market, one period.** Only the S&P 500, 2007 to November 2025 (2025 is a partial year).
# - **Costs are simplified.** The main results use 5 basis points per unit traded, borrowing at the T-bill rate, and
#   no allowance for the weight drifting within a week. Section 20 tests higher costs, a borrowing spread and no
#   borrowing. The trailing rule stayed ahead of the linear model and the accuracy network in every scenario. At
#   10 bps or with the borrowing spread the linear model falls below buy-and-hold, and at 20 bps the accuracy network
#   does too.
# - **Small networks, limited tuning.** One architecture and one tuned setting (weight decay plus the number of
#   training rounds). A larger search could change the networks' numbers, though it would also raise the risk of
#   overfitting that the results already show.
# - **The money network's design involves choices.** The forecast range, the smooth cap used in training and the
#   level tune-up all shape what it can learn. Three versions were tested (sections 12 and 14) and all three lost to
#   the accuracy network, but other designs, for example one that outputs the weight directly, were not tried.
# - **Fixed settings.** The 15% risk target, the 150% cap and weekly rebalancing were set once in advance and not
#   varied, apart from the no-borrowing check in section 20.
# - **Data timing.** The VIX closes 15 minutes after the stock market, and a few days in the Yahoo index carry a stale
#   price (section 6). Neither affects weekly returns.
