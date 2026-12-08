# Volatility targeting: an AI trained for accuracy vs an AI trained for money

AI for Finance capstone (IE, Prof. Josep Gisbert). Sasha Tucakov.

**Question.** Does a volatility forecast trained directly for portfolio performance beat one trained for forecast
accuracy, once it is used to manage a real portfolio?

## 1. The idea

A volatility-targeting fund holds less stock when it expects a rough market and more when it expects a calm one. Each
week it holds 15% ÷ (forecast volatility) of its money in the S&P 500, between 0% and 150%, and the rest in T-bills. So
the whole strategy depends on one forecast: how much the market will move next week.

I trained **the same small neural network twice** on the same five inputs (realised volatility over 1, 5 and 22 days,
the VIX and last week's return):

- **AI trained for accuracy** learns to make its forecast as close as possible to the real volatility.
- **AI trained for money** learns to make the Sharpe ratio of the portfolio it steers as high as possible, after costs.

## 2. The test

- Weekly S&P 500 data from 1990 to November 2025. **Test period: 2007 to 2025, 987 weeks**, which includes 2008,
  Covid and 2022.
- **Walk-forward:** each January every model is refitted on past data only and then trades the next year untouched.
- **After trading costs** of 5 basis points per unit traded.
- **No look-ahead:** the notebook rebuilds all 1,869 weeks from past data only and stops if anything differs. It also
  caught all four leaks planted on purpose to test it (notebook §6).

## 3. Results (2007–2025, after costs)

| # | Strategy | Sharpe ratio | Volatility | Worst fall | Accuracy (R²) |
|---|---|---|---|---|---|
| 1 | Buy-and-hold | 0.58 | 18.2% | −54.7% | – |
| 2 | Constant risk (fixed stock share, no timing) | 0.54 | 16.9% | −54.1% | −0.21 |
| 3 | **Trailing-vol rule** (last 22 days, no AI) | **0.67** | 15.6% | **−35.6%** | 0.36 |
| 4 | EWMA (RiskMetrics, the bank standard) | 0.65 | 15.6% | −34.8% | 0.39 |
| 5 | Linear model (HAR-X, same 5 inputs) | 0.59 | 15.6% | −39.1% | 0.55 |
| 6 | **AI trained for accuracy** | **0.61** | 15.5% | −38.4% | 0.55 |
| 7 | **AI trained for money** | **0.42** | 20.7% | −61.9% | −1.89 |

R² is the share of the week-to-week variation in volatility the forecast explains (higher = more accurate).

**What the table shows**

1. **The AI trained for money came last** (row 7). On its own training years its Sharpe ratio was 1.16, so it learned
   patterns in past returns that did not repeat.
2. **More accuracy did not mean more money.** Among the four volatility forecasts (rows 3–6), the least accurate, the
   trailing rule, had the highest Sharpe ratio.
3. **Volatility targeting protects in crashes.** The trailing rule's worst fall was 36% against 55% for buy-and-hold.
   Row 2 takes similar risk without timing and fell as far as buy-and-hold, so the protection comes from the timing.

![Growth of 1 invested in 2007, log scale](figures/growth.png)

*Growth of 1 unit invested at the start of 2007 (log scale). The brown line is the AI trained for money: it falls
furthest in 2008 and never catches up.*

![Share of the portfolio in the S&P each week](figures/weights.png)

*How much stock each AI held each week (1.5 = the 150% cap). The accuracy AI moves gradually. The money AI jumps
between the cap and much smaller positions from week to week, and sat at the cap in 54% of weeks.*

## 4. What it means, and the limits

- Most of these Sharpe gaps are **within statistical noise** (block bootstrap, 5,000 resampled histories). The gap
  between the two AIs is 0.19, with a 95% range of about −0.07 to +0.45. So the claim is narrower: in three versions
  tested, training for money never helped.
- One market over 19 years.
- **The practical lesson for a fund:** test any new forecasting model against the simple trailing rule, after costs,
  before paying for it. No model here beat it.

The full write-up is the paper. Everything above is produced by `capstone.ipynb`.

## Run it
Open `capstone.ipynb` in Google Colab (File → Open notebook → GitHub, paste this repository's URL) and choose
Runtime → Run all. It needs no upload and no login: the data is read from `data/market.csv` in this repository.
A full run takes roughly 30 minutes on a free Colab CPU (about 15 on a 4-core machine), almost all of it training the neural networks. Every output is already saved in the notebook, so it can be read without running it.

To run locally: `pip install -r requirements.txt`, then open `capstone.ipynb` in Jupyter and run all cells.

## Files
| File | What it is |
|---|---|
| `capstone.ipynb` | the whole project: data, checks, models, results, charts |
| `capstone.py` | the same notebook as a plain Python file (jupytext format), easier to read in a diff |
| `data/market.csv` | daily S&P 500 total return index, VIX and 3-month T-bill rate, 1990 to Nov 2025 (Yahoo Finance) |
| `get_data.py` | the script that downloaded `data/market.csv` (not needed to run the notebook) |
| `requirements.txt` | library versions used for the reference run |
| `figures/` | the two charts above, copied from the notebook's saved output |
