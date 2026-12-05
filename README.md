# Volatility targeting: an AI trained for accuracy vs an AI trained for money

AI for Finance capstone (IE, Prof. Josep Gisbert). Sasha Tucakov.

**Question.** Does a volatility forecast trained directly for portfolio performance beat one trained for forecast
accuracy, once it is used to manage a real portfolio?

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
