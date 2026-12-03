# Data

The dataset is **not** stored in this repository. Download it once and place it here.

## Download

1. Go to [Complete Cryptocurrency Market History](https://www.kaggle.com/datasets/taniaj/cryptocurrency-market-history-coinmarketcap) on Kaggle (a free account is needed).
2. Download the dataset and unzip it.
3. Copy `all_currencies.csv` into this folder:

```
data/
└── all_currencies.csv
```

Or, with the Kaggle CLI:

```bash
kaggle datasets download -d taniaj/cryptocurrency-market-history-coinmarketcap -p data --unzip
```

## Expected file

| Column | Meaning |
|---|---|
| (unnamed) | row number |
| Date | trading day |
| Symbol | coin ticker, e.g. BTC |
| Open, High, Low, Close | daily prices (USD) |
| Volume | value traded that day |
| Market Cap | price × coins in circulation |

632,218 rows, 887 coins, 28 Apr 2013 to 27 Sep 2018.

## Generated file

Running the notebook creates `nn_data.csv` in this folder: one row per coin per week (211 weeks × 50 coins), with the 8 rank-scaled features and the next-week return. It is rebuilt on every run, so it is not committed either.
