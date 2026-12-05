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

# %%
iso = daily.index.isocalendar()
last_of_week = pd.Series(np.append(iso["week"].values[1:] != iso["week"].values[:-1], True), index=daily.index)

dates = weekly.index
for i, today in enumerate(dates):
    row = weekly.iloc[i]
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

assert weekly.index.is_monotonic_increasing and weekly.index.is_unique
print(f"All timing checks passed on all {len(weekly)} weeks.")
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
# Note: the data ends in November 2025, so 2025 is a partial year (January to mid-November).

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

def weights_from(forecast):
    return (TARGET_VOL / forecast).clip(0, MAX_W)

def portfolio_returns(w, data, cost=COST):
    # shortcut: turnover ignores weight drift within the week and the first week's entry trade; both are small, upgrade if costs matter
    turnover = w.diff().abs().fillna(0)
    return w * data["ret_next"] + (1 - w) * data["rf_next"] - cost * turnover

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

def calibrate(log_raw, log_target):
    """The level calibration, in log form: the shift that makes mean(forecast) = mean(actual vol) on training data."""
    return np.log(np.exp(log_target).mean()) - np.log(np.exp(log_raw).mean())

train_sharpe = {}   # Sharpe each model achieved on its own training years, per refit

def sharpe_of(forecast, data):
    excess = portfolio_returns(weights_from(forecast), data) - data["rf_next"]
    return excess.mean() / excess.std() * np.sqrt(52)

def walk_forward(fit, name):
    """fit(train) returns a function that maps the 5 inputs to a forecast of LOG volatility."""
    out, train_sharpe[name] = [], []
    for year in TEST_YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        train = weekly[weekly["target_end"] < start]
        test = weekly[weekly["target_end"].dt.year == year]
        assert train["target_end"].max() < start <= test["target_end"].min()      # refit-boundary rule
        assert train.index.intersection(test.index).empty
        predict = fit(train)
        shift = calibrate(np.asarray(predict(train[X_COLS])), train["log_target"].values)   # training data only
        out.append(pd.Series(np.exp(np.asarray(predict(test[X_COLS])) + shift), index=test.index))
        train_sharpe[name].append(sharpe_of(pd.Series(np.exp(np.asarray(predict(train[X_COLS])) + shift), index=train.index), train))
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
# 4. **Linear model (HAR-X):** a linear regression of next week's log volatility on the same five inputs the neural
#    networks get. HAR is the standard academic volatility model (Corsi, 2009); "X" means extra inputs (VIX and last
#    week's return). Giving it the networks' exact inputs means any gap later is down to the model, not the data.

# %%
def fit_linear(train):
    X = np.column_stack([np.ones(len(train)), train[X_COLS]])
    beta = np.linalg.lstsq(X, train["log_target"], rcond=None)[0]
    return lambda d: np.column_stack([np.ones(len(d)), d[X_COLS]]) @ beta

def fit_trailing(train):
    return lambda d: d["log_rv22"].values          # no fitting; only the common calibration is applied

test = weekly[weekly["target_end"].dt.year.isin(TEST_YEARS)].copy()
forecasts = {
    "Constant risk": pd.concat([   # not a forecast model, so no calibration: the S&P's own volatility over the training years
        pd.Series(weekly.loc[weekly["target_end"] < f"{y}-01-01", "ret_next"].std() * np.sqrt(52),
                  index=test.index[test["target_end"].dt.year == y]) for y in TEST_YEARS]),
    "Trailing-vol rule": walk_forward(fit_trailing, "Trailing-vol rule"),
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
# Two technical details make the money-trained network learnable:
# - During training the 150% cap is a smooth curve instead of a hard corner (a hard cap gives the network no signal
#   to learn from once it is reached). The real hard cap is used for all results.
# - Forecasts are kept between 2% and 300% a year during training, so the arithmetic never breaks.
#
# **Tuning, without touching test data.** In each yearly refit, the last two years of the training window are held
# back as a validation set (with a one-week gap). Each network picks its own number of training rounds and one
# setting (weight decay: how strongly large weights are discouraged, from 0, 0.0001, 0.001) by **its own goal** on
# that validation set: lowest error for the accuracy network, highest Sharpe for the money network. It is then
# retrained on the full training window with those settings.
#
# **Five random starts.** Each network is trained from 5 different random starting points and the 5 forecasts are
# averaged, so one lucky start cannot decide the result.

# %%
torch.set_num_threads(os.cpu_count() or 1)
SEEDS, HIDDEN, LR, MAX_EPOCHS, CHECK_EVERY = 5, 16, 0.01, 500, 25
LOG_LO, LOG_HI = np.log(0.01), np.log(3.0)
WEIGHT_DECAYS = [0.0, 1e-4, 1e-3]

def init_nets(n_seeds, seed=SEED):
    """5 small networks stored side by side so they train in one go (each has its own weights)."""
    torch.manual_seed(seed)
    def layer(n_in, n_out):
        lim = 1 / np.sqrt(n_in)   # PyTorch's default starting range
        return [((torch.rand(n_seeds, n_in, n_out) * 2 - 1) * lim).requires_grad_(),
                ((torch.rand(n_seeds, 1, n_out) * 2 - 1) * lim).requires_grad_()]
    return layer(len(X_COLS), HIDDEN) + layer(HIDDEN, HIDDEN) + layer(HIDDEN, 1)

def forward(p, X):
    h = torch.relu(X @ p[0] + p[1])
    h = torch.relu(h @ p[2] + p[3])
    z = (h @ p[4] + p[5]).squeeze(-1)
    return LOG_LO + (LOG_HI - LOG_LO) * torch.sigmoid(z)   # one log-vol forecast per network per week, kept in 1%-300%

def torch_calibrate(log_raw, log_target):
    return torch.log(torch.exp(log_target).mean()) - torch.log(torch.exp(log_raw).mean(dim=-1, keepdim=True))

def sharpe_loss(log_fc, y):
    w = TARGET_VOL / torch.exp(log_fc)
    w = MAX_W * torch.tanh(w / MAX_W)             # smooth version of the 0-150% cap, for training only
    turnover = torch.cat([torch.zeros_like(w[..., :1]), (w[..., 1:] - w[..., :-1]).abs()], dim=-1)
    excess = w * y["ret_next"] + (1 - w) * y["rf_next"] - COST * turnover - y["rf_next"]
    return -(excess.mean(-1) / (excess.std(-1) + 1e-8))      # one value per network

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
                shift = torch_calibrate(forward(p, X), y["log_target"]) if kind == "money" else None
                scores.append(loss_per_net(kind, p, Xv, yv, shift).mean().item())
    return p, scores

def fit_nn(kind, weight_decays=WEIGHT_DECAYS):
    def fit(train):
        mean, std = train[X_COLS].mean(), train[X_COLS].std()      # input scaling from training data only
        # validation = last 2 years of the training window, after a one-week gap
        val_start = train.index[-1] - pd.DateOffset(years=2)
        tr = train[train["target_end"] < val_start]
        va = train[train.index > tr["target_end"].max() + pd.Timedelta(days=7)]
        best = min(((s, wd, CHECK_EVERY * (i + 1)) for wd in weight_decays
                    for i, s in enumerate(train_nets(kind, tr, wd, MAX_EPOCHS, mean, std, val=va)[1])))
        _, wd, epochs = best
        chosen.append({"model": kind, "test_year": train["target_end"].max().year + 1, "weight_decay": wd, "epochs": epochs})
        p, _ = train_nets(kind, train, wd, epochs, mean, std)       # retrain on the full window
        X, y = to_tensors(train, mean, std)
        with torch.no_grad():
            seed_shift = torch_calibrate(forward(p, X), y["log_target"])   # put each network on the same scale first
        def predict(d):
            with torch.no_grad():
                Xd = torch.tensor(((d[X_COLS] - mean) / std).values, dtype=torch.float32)
                return torch.log(torch.exp(forward(p, Xd) + seed_shift).mean(0)).numpy()   # average of the 5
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
       "Avg weight": "{:.0%}", "Turnover/yr": "{:.1f}"}
main = results_table(forecasts)
print("After costs:"); display(main.style.format(fmt))
print("Before costs:"); display(results_table(forecasts, cost=0).style.format(fmt))

# %% [markdown]
# **Accuracy:** the average forecast miss, measured as the root-mean-square error of log volatility (after level
# calibration). Lower is better. As a rough guide, an RMSE of 0.45 means a typical forecast is off by about 45% of
# the true level, in either direction: weekly volatility is very hard to predict precisely. Later this is put next to the Sharpe ratios: is the most accurate
# forecast also the one that makes the most money?

# %%
accuracy = pd.Series({name: np.sqrt(((np.log(f) - test["log_target"]) ** 2).mean()) for name, f in forecasts.items()},
                     name="RMSE (log vol)")
accuracy.round(3)

# %% [markdown]
# ## 13. Training years vs test years
# How well did each model do on the years it was trained on, compared with the years it had never seen? A big gap
# means the model memorised the past instead of learning something that lasts ("overfitting").

# %%
overfit = pd.DataFrame({
    "Sharpe in training years (avg of refits)": {k: np.mean(v) for k, v in train_sharpe.items()},
    "Sharpe in test years": main["Sharpe"],
}).dropna()
overfit.round(2)

# %% [markdown]
# ## 14. Robustness check: stronger regularisation for both networks
# Could the money-trained network do better if it were held back harder from memorising? Here both networks are
# retrained with a stronger weight-decay menu (0.001, 0.01, 0.1) instead of (0, 0.0001, 0.001), everything else
# unchanged. This check was added after seeing the main results, so it is reported separately and does not replace them.

# %%
STRONG = [1e-3, 1e-2, 1e-1]
chosen = []
robust = {
    "AI for accuracy (strong reg.)": walk_forward(fit_nn("accuracy", STRONG), "AI for accuracy (strong reg.)"),
    "AI for money (strong reg.)": walk_forward(fit_nn("money", STRONG), "AI for money (strong reg.)"),
}
robust_table = results_table(robust).drop(index="Buy & hold")
robust_table["Sharpe in training years"] = [np.mean(train_sharpe[k]) for k in robust_table.index]
robust_table["RMSE (log vol)"] = [np.sqrt(((np.log(f) - test["log_target"]) ** 2).mean()) for f in robust.values()]
display(robust_table.round(3))
