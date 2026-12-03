# Crypto Ranker: A Neural Network from Scratch in NumPy

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DAS-Bodhi/numpy-crypto-ranker/blob/main/notebooks/Numpy_Crypto.ipynb)

A fully connected neural network built **from scratch in NumPy** (no PyTorch, no TensorFlow) that ranks 50 cryptocurrencies every week and picks the 10 it expects to do best. Every piece is written by hand: initialisation, four activation functions, forward pass, backpropagation, three optimisers (SGD, Adam, Lion), a training loop with early stopping, and an honest walk-forward test over time.

The goal of the project is to **understand the full training workflow end to end**, not to build a trading system.

---

## What's inside

| Step | What it does |
|---|---|
| Data preparation | Cleans daily prices, keeps the 50 coins with a complete history, builds 8 weekly features, rank-scales them to [−1, +1] |
| Parameter initialisation | He (ReLU, Leaky ReLU) and Xavier (tanh, sigmoid) initialisation |
| Activations | ReLU, Leaky ReLU, tanh, sigmoid, each with its derivative |
| Forward pass | Network `[8 → 32 → 16 → 8 → 1]`, linear output |
| Loss | Mean squared error and its gradient |
| Backward pass | Backpropagation through every layer using the chain rule |
| Optimisers | SGD, Adam and Lion, with optional learned learning rate (and β1, β2 for Adam) via hypergradients |
| Training loop | Mini-batches, shuffling, early stopping |
| Walk-forward test | Train on the past, predict the next 4 weeks, move forward, repeat (warm start) |
| Picking and scoring | Top 10 coins per week, compared with the equal-weighted market |
| Baselines | Linear regression and random forest through the same test |

Each code cell in the notebook is followed by a text cell explaining the maths behind it.

**Features** (all computed from information available on that Sunday): 1-week, 4-week and 12-week momentum, 4-week volatility, biggest daily gain in 4 weeks, market cap, 4-week trading volume, and turnover.

**Target:** each coin's next-week return, converted to a rank score from −1 (worst) to +1 (best) within each week.

---

## Results

Walk-forward test over **159 weeks** (Sep 2015 to Sep 2018), 50 coins, picking 10 per week. Sorted by median weekly excess return over the equal-weighted market.

| Model | Mean weekly excess | Median weekly excess | Win rate | Mean hits (of top 10) |
|---|---|---|---|---|
| Random forest (baseline) | 6.0% | 3.3% | 67% | 2.64 |
| NN: sigmoid + Lion | 5.7% | 3.3% | 70% | 2.60 |
| NN: sigmoid + SGD | 6.0% | 3.1% | 66% | 2.72 |
| Linear regression (baseline) | 5.1% | 3.0% | 69% | 2.59 |
| NN: tanh + Lion | 4.0% | 2.7% | 64% | 2.24 |
| NN: sigmoid + Adam | 5.7% | 2.7% | 67% | 2.67 |
| NN: tanh + SGD | 4.8% | 2.3% | 65% | 2.45 |
| NN: tanh + Adam | 3.2% | 2.2% | 62% | 2.23 |
| NN: Leaky ReLU + SGD | 4.0% | 1.8% | 61% | 2.42 |
| NN: ReLU + SGD | 3.9% | 1.8% | 62% | 2.47 |
| NN: ReLU + Adam | 3.1% | 1.4% | 61% | 2.25 |
| NN: Leaky ReLU + Adam | 3.2% | 1.0% | 61% | 2.23 |
| NN: Leaky ReLU + Lion | 1.7% | 0.8% | 55% | 2.26 |
| NN: ReLU + Lion | 2.0% | 0.7% | 53% | 2.28 |

Full table: [`results/results.csv`](results/results.csv). The neural-network runs use learned hyperparameters (learning rate for all, plus β1 and β2 for Adam).

### What the results say

- **The signal is modest.** Picking 10 of 50 coins at random catches about **2** of the real top 10 each week. The models catch 2.2 to 2.7.
- **The from-scratch network matches the standard models, but doesn't beat them.** The best network ties the random forest, and plain linear regression ranks 4th.
- **Sigmoid works best here; ReLU and Leaky ReLU work worst.** Differences between neighbouring rows (around 0.5% a week) are within noise.
- **Sanity check:** on synthetic random-walk prices (no real signal), every model scores about 2 hits and about 0% excess, the same as random. The pipeline doesn't invent a signal.

### Limitations

- **No trading costs.** Fees, spreads and slippage, especially in small, illiquid coins, would reduce the excess returns.
- **Equal weighting.** Small coins count as much as Bitcoin.
- **Survivorship.** Only coins with a complete price history from 2014 to 2018 are used, so coins that died along the way are excluded.
- **Many configurations, one period.** 12 network setups are compared on one 3-year window, so the best one partly benefits from luck.

This is a learning project, **not financial advice**.

---

## How to run

### Option 1: Google Colab (no installation)

1. Click the **Open in Colab** badge above.
2. Download `all_currencies.csv` (see [`data/README.md`](data/README.md)).
3. Put it in a Google Drive folder called `Neural network dataset` (in My Drive). The first cell mounts Drive and reads the file from there.
4. **Runtime → Run all.**

### Option 2: Locally

```bash
git clone https://github.com/DAS-Bodhi/numpy-crypto-ranker.git
cd numpy-crypto-ranker
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download `all_currencies.csv` into the `data/` folder (see [`data/README.md`](data/README.md)). The notebook is written for Colab, so in the first cell:

1. delete the two Google Drive lines (`from google.colab import drive` and `drive.mount(...)`), and
2. change `BASE` to `"../data"`.

Then:

```bash
jupyter notebook notebooks/Numpy_Crypto.ipynb
```

and run all cells. The full run takes a few minutes on a laptop CPU. No GPU is needed.

---

## Repository structure

```
numpy-crypto-ranker/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md          how to download the dataset (CSV files are not committed)
├── notebooks/
│   └── Numpy_Crypto.ipynb the full project: code + explanations
└── results/
    └── results.csv        final results table
```

---

## Data

[Complete Cryptocurrency Market History](https://www.kaggle.com/datasets/taniaj/cryptocurrency-market-history-coinmarketcap) on Kaggle, scraped from CoinMarketCap: daily open, high, low and close prices, trading volume and market cap for each coin. The CSV files are not committed; see [`data/README.md`](data/README.md) for how to download them.
