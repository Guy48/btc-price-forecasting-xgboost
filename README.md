# Bitcoin Price Prediction with XGBoost, Random Forest and LSTM

[![tests](https://github.com/Guy48/btc-price-forecasting-xgboost/actions/workflows/tests.yml/badge.svg)](https://github.com/Guy48/btc-price-forecasting-xgboost/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

An end-to-end machine learning project on Bitcoin price data:
- download 8 years of daily candles (and 4.5 million 1-minute candles) from Binance
- engineer technical-indicator features
- train XGBoost, Random Forest and LSTM models, plus a tuned XGBoost up/down classifier
- evaluate them with significance tests and **walk-forward validation**
- explain the model with **SHAP**
- backtest a fee-aware trading strategy and check it with a **shuffle test**

**Spoiler:** no model reliably beats the naive forecast "tomorrow's price = today's price". This README shows how I tested that properly and what I learned, which turned out to be the most valuable part of the project.

**Tech:** Python, pandas, NumPy, SciPy, scikit-learn, XGBoost, TensorFlow/Keras, matplotlib, pytest, GitHub Actions

---

## What worked and what didn't

**Worked well**
- **Data pipeline:** downloads any date range of Binance candles, using monthly files where possible (about 100 downloads instead of 3,000 for 8 years). It retries on errors and handles Binance's change of timestamp format.
- **No look-ahead leakage:**
  - the train/test split is chronological
  - every feature uses only data available at prediction time, and a unit test checks this
  - feature selection and early stopping use only the training period
- **Fixing the "flat line" problem:** early models drew a flat line whenever Bitcoin traded above its training-period high. Predicting *returns* with *scale-free* features fixed it (details [below](#1-tree-models-cannot-extrapolate)).
- **Honest evaluation:**
  - every model is compared with a naive forecast and an "always up" guess
  - p-values say whether a difference could be luck
  - walk-forward validation retrains the models 11 times and tests each on the next 6 months
- **Explainability:** SHAP values show what drives each prediction.
- **A backtest** with fees and two stop-loss rules. A shuffle test checks whether the model's timing adds anything.
- **Engineering:**
  - 18 unit tests run on every push (GitHub Actions)
  - fixed seeds and TensorFlow's deterministic mode make re-runs give identical numbers on the same setup

**Didn't work**
- **Price error:** no model beats the naive forecast. Over 1,916 out-of-sample days, XGBoost and the LSTM are within 0.6% of it, and Random Forest is significantly worse.
- **Direction:** the best models get up/down right 51.0% of the time (p = 0.19), which is not distinguishable from a coin flip. The dedicated classifier gets 49.7%.
- **A result that looked good was luck.** The first version of this pipeline showed the LSTM at 54.9% direction accuracy. After a few small fixes to the training procedure it dropped to 51.2%, exactly what the significance tests warn about.
- **Minute-level prediction:** much worse than naive. 1.19% error against 0.04% for "no change", and 20.7% on the full history.
- **Trading:** the strategy from the design document loses money. With a wider, volatility-based stop-loss two models beat buy-and-hold, but the shuffle test puts that at p ≈ 0.06–0.07, so not convincingly better than luck.
- **Reproducing a paper:** I could not get anywhere near the 90.4% up/down accuracy reported in a paper I tried to replicate; I got about 50%.

---

## Project structure

```
├── data/
│   └── BTCUSDT_1d.csv          daily BTC/USDT candles, 2018-04-01 to 2026-04-01
├── src/
│   ├── download_data.py        download candles from Binance's public data site
│   ├── features.py             technical-indicator features + prediction target (shared)
│   ├── evaluation.py           metrics and significance tests (binomial, Diebold-Mariano)
│   ├── train_regressor.py      XGBoost, Random Forest and LSTM vs the naive forecast, SHAP chart
│   ├── train_classifier.py     XGBoost up/down classifier tuned with time-series CV
│   ├── walk_forward.py         walk-forward validation: retrain every 6 months, 11 test periods
│   ├── backtest.py             fee-aware trading rules, two stop-loss rules, shuffle test
│   └── predict_tomorrow.py     update the data and predict tomorrow's move
├── experiments/
│   └── xgboost_log_price.py    early experiments (log-price target), kept to show what failed
├── tests/                      18 unit tests: look-ahead leakage, backtest logic, statistics, downloads
├── results/                    charts and tables written by the scripts
└── .github/workflows/          runs the tests on every push
```

## How it works

**1. Data:** [`download_data.py`](src/download_data.py) downloads candles from [data.binance.vision](https://data.binance.vision). It uses monthly zip files for complete months, daily files for the partial months at the edges, and falls back to daily files when a monthly file isn't published yet. The repository includes the daily file (2,923 days).

**2. Features:** [`features.py`](src/features.py) builds 31 features:
- moving averages and EMAs (5–200 days), MACD, RSI and ATR (Wilder's smoothing), stochastic oscillator, Bollinger bands, CCI
- candle shape, volume compared with its average, and returns over the last 1–20 days

Two rules shape them:
- **Only past data:** the features for day *t* use data up to the close of day *t*, the moment the prediction is made. A unit test checks that removing future rows does not change any past feature value.
- **Scale-free:** features are ratios and returns ("price is 3% above its 50-day average"), never dollar amounts. A model trained on 2018–2024 prices then still works at 2025 price levels.

**3. Regression:** [`train_regressor.py`](src/train_regressor.py) predicts **tomorrow's log return**. The predicted price is today's close × e^(predicted return).
- **Split:** chronological, 80/20. Training covers 2018-10 to 2024-10 (2,178 days) and testing 2024-10 to 2026-03 (545 days).
- **Validation part:** the last 20% of the training period, used only to choose the number of XGBoost trees and LSTM epochs (early stopping). Afterwards each model is **retrained on the whole training period**.
- **Feature selection:** each feature is scored on the training period without the validation part, by averaging three measures: correlation with the target, Random Forest importance and XGBoost importance. The top 25% are kept, which is 8 of 31.
- **Models:**
  - **XGBoost:** shallow trees
  - **Random Forest**
  - **LSTM:** two layers, using the last 10 days of features
- **Baselines:** the naive forecast (predicted return = 0) and "always up".

**4. Significance tests:** [`evaluation.py`](src/evaluation.py)
- **Direction accuracy** is tested against a coin flip with a one-sided binomial test.
- **Price errors** are compared with the naive forecast using the **Diebold–Mariano test**, the standard test for "are these two forecasts really different in accuracy?".

**5. Walk-forward validation:** [`walk_forward.py`](src/walk_forward.py) repeats the whole procedure every 6 months from 2021 (feature selection, early stopping, retraining), using all data before that point. Each model is then tested on the next 6 months. This gives 11 test periods and 1,916 out-of-sample days instead of one test set of 545.

**6. Classification:** [`train_classifier.py`](src/train_classifier.py) predicts up or down directly. An XGBoost classifier is tuned with a 30-candidate randomized search over 4 time-series cross-validation folds.

**7. Backtest:** [`backtest.py`](src/backtest.py) simulates the [trading rules](#trading-strategy) on the test-period predictions.

---

## Results

### Next-day price prediction (test period 2024-10-03 to 2026-03-31, 545 days)

| Model | MAE | MAPE | MAE vs naive | p-value (vs naive) | Direction accuracy | p-value (vs coin flip) |
|---|---|---|---|---|---|---|
| Naive (tomorrow = today) | $1,554 | 1.69% | – | – | – | – |
| XGBoost | $1,556 | 1.70% | +0.1% | 0.78 | 49.9% | 0.53 |
| Random Forest | $1,629 | 1.77% | +4.8% | 0.002 | 50.3% | 0.47 |
| LSTM | $1,613 | 1.76% | +3.8% | 0.011 | 51.2% | 0.30 |
| Always up | – | – | – | – | 49.7% | 0.57 |

![Regression results](results/regression_results.png)

- **XGBoost ties the naive forecast** (p = 0.78). Early stopping kept only 15 small trees, so its predictions barely move away from "no change" (the flat orange line in the returns chart). With so little signal in the data, that is the best it can do.
- **Random Forest and the LSTM** react more, and that makes them *significantly worse* than naive (p = 0.002 and 0.011).
- **No direction accuracy is significant.** All p-values are 0.30 or higher.

### Walk-forward validation (11 test periods, 2021-01 to 2026-03, 1,916 days)

| Model | MAE vs naive | p-value (vs naive) | Direction accuracy | p-value (vs coin flip) | Periods beating naive | Periods above 50% |
|---|---|---|---|---|---|---|
| XGBoost | +0.6% | 0.08 | 51.0% | 0.19 | 4 of 11 | 9 of 11 |
| Random Forest | +5.8% | < 0.001 | 50.3% | 0.40 | 0 of 11 | 4 of 11 |
| LSTM | +0.2% | 0.33 | 51.0% | 0.19 | 2 of 11 | 6 of 11 |
| Always up | – | – | 49.5% | 0.67 | – | – |

![Walk-forward validation](results/walk_forward.png)

This is the most reliable result in the project: 11 retrained models, each tested on data it never saw.
- **XGBoost** called the direction right more often than not in 9 of 11 periods, but only by 1–3 points. Pooled over 1,916 days, 51.0% is not statistically different from 50%.
- **Random Forest** was worse than the naive forecast in every single period.

### What drives the XGBoost predictions (SHAP)

![SHAP values](results/shap_xgboost.png)

Each dot is one test day; its position shows how much a feature moved that day's prediction.
- **Momentum:** high RSI, stochastic and MACD values push the prediction slightly up.
- **Mean reversion:** a strong up-day (`return_1d`) pushes it slightly down, and a big down-day (very low `close_vs_open`) predicts a bounce.
- **The effects are tiny:** mostly under ±0.1 percentage points, against typical daily moves of 2–3%.

![Feature importance](results/feature_importance.png)

### Up/down classifier

| | Accuracy |
|---|---|
| Cross-validation, training period | 54.0% |
| **Test period** | **49.7%** (p = 0.57 vs coin flip) |
| Always "up" | 49.7% |
| Test, on "confident" days only (probability ≥ 0.6 or ≤ 0.4; 333 days) | 50.5% |

<img src="results/confusion_matrix.png" width="380" alt="Confusion matrix">

- **The tuned classifier is a coin flip on unseen data.** Its 54.0% cross-validation score was optimistic: picking the best of 30 parameter sets on noisy data tends to pick a lucky one.
- **"Confident" predictions were not more accurate.**

### Trading backtest (test period, 545 days)

| Strategy | Stop-loss | Total return | Trades | Winning trades | Days in market | Shuffle test p |
|---|---|---|---|---|---|---|
| Buy and hold | – | +12.1% | 1 | – | 100% | – |
| XGBoost signals | either rule | 0.0% | 0 | – | 0% | – |
| Random Forest signals | original (50% of expected rise) | −1.6% | 44 | 9.1% | 15.0% | 0.18 |
| Random Forest signals | volatility (3 × ATR) | +19.7% | 30 | 43.3% | 21.1% | 0.06 |
| LSTM signals | original (50% of expected rise) | −16.9% | 38 | 5.3% | 10.5% | 0.78 |
| LSTM signals | volatility (1 × ATR) | +20.2% | 19 | 52.6% | 16.9% | 0.07 |

![Backtest](results/backtest.png)

- **The original stop-loss rule loses money.** It sits typically only 0.5–0.7% below entry, while Bitcoin's median daily range in this period was 3.2%, so normal daily noise triggers it on most trades.
- **The volatility stop** sits k × ATR below entry (ATR is the average daily range). The k for each model was chosen on the walk-forward predictions from *before* the test period (2021 to Oct 2024), then used unchanged. With it, Random Forest and the LSTM end above buy-and-hold while holding Bitcoin on only 17–21% of days.
- **The shuffle test questions whether that is skill.** It re-runs each strategy 300 times with the same predictions in random order (same signals, random timing). 6–7% of those runs did at least as well, which is suggestive, not convincing.
- **The trade counts are small** (19–30 trades), and the LSTM's k was picked from options that all lost money before the test period.
- **XGBoost never trades** in the test period: its predictions never reach the 0.75% buy threshold.

---

## Predicting tomorrow

[`predict_tomorrow.py`](src/predict_tomorrow.py) downloads the days missing since the last saved day, retrains XGBoost on all available history and predicts the next day:

```
$ python src/predict_tomorrow.py
Downloading 2026-04-02 to 2026-12-24...
...
Trained on 2990 days (2018-10-17 to 2026-12-23)
Latest complete day:  2026-12-24, close $49,212.94
Prediction for 2026-12-25: +0.06% -> $49,242.26 (up)

For context: in walk-forward validation (2021-2026) this model called the direction right 51.0% of the time - treat it as a coin flip, not as trading advice.
```

---

## Lessons learned

### 1. Tree models cannot extrapolate
The first versions predicted the **price itself** (or its log). Decision trees can only output values seen in training, and the training period's highest close was about $73k. So whenever the test-period price went above that, the predictions stayed flat:

![Early version: flat predictions](results/old_price_target_flat_line.png)

*An earlier version of the pipeline (XGBoost and Random Forest predicting tomorrow's price). Both drew a flat line around $70k whenever Bitcoin traded higher. R² on the test period was −2.5 (XGBoost) and −2.2 (Random Forest).*

The same happens at minute level, with the training maximum at $73,776:

![Experiment: minute data, full history](results/experiment_minute_full_history.png)

**Fix:** predict the **return** (a percentage change, which has the same range in 2018 and 2026) and make every feature scale-free. The predictions now follow the price.

### 2. Always compare with a naive baseline
"1.2% average error" sounds good until you see that "the next minute's price = the current price" gets 0.04%. Every result in this README is shown next to a baseline for that reason.

### 3. A single good number is not a result
In the first version of this pipeline, the LSTM had 54.9% direction accuracy on 545 test days, about two standard errors above 50%. It looked like a finding. Then I fixed some small details of the training procedure:
- retraining on the full training period after early stopping
- scoring features without the validation period
- standard RSI smoothing

The 54.9% dropped to 51.2%. Significance tests and walk-forward validation exist exactly for this: one test period can make noise look like skill.

### 4. Leakage can go both ways
To be safe, the first version shifted *every* feature one extra day back. As a result the model predicted two days ahead, while the naive baseline used today's price, an unfair comparison against the model. The correct setup:
- features use data up to the close of day *t*
- the target is day *t+1*
- a unit test locks this in

### 5. Past prices alone carry very little signal for tomorrow
- Daily returns behave almost like a random walk.
- In the early experiments, price-level features (the current price and its moving averages) dominated feature importance: the model was memorising price levels, not finding patterns.
- With scale-free features the models are honest about it: they predict returns close to zero, and SHAP shows effects of a tenth of a percent.

### 6. In trading, risk rules can matter more than the model
- The same predictions lost 17% or gained 20% depending only on where the stop-loss was placed.
- A stop tighter than normal daily noise guarantees many small losses.
- And a backtest win needs a shuffle test before anyone should believe it.

---

## Project history

The early experiments can be re-run with [`experiments/xgboost_log_price.py`](experiments/xgboost_log_price.py). They all use XGBoost with 70 trees, predicting the next candle's log price.

| Step | Setup | Test result | Naive baseline |
|---|---|---|---|
| 1. First try (`--preset minute_first_try`) | 1-minute candles, Dec 2025 – Feb 2026, 6 simple features | MAPE 1.19%, direction 50.3% (18,144 minutes) | MAPE 0.04% |
| 2. Full minute history (`--preset minute_full_history`) | 4.46M 1-minute candles, Aug 2017 – Feb 2026, 42 moving-window features | MAPE 20.7% (flat line), direction 50.0% | MAPE 0.04% |
| 3. Daily candles (`--preset daily`) | Aug 2025 – Apr 2026 (228 days), moving averages + RSI | MAPE 3.0%, direction 54.3% (46 days) | MAPE 1.9% |
| 4. Bigger daily pipeline | 2018–2026, 51 indicators, XGBoost / Random Forest / LSTM predicting the price | flat line, negative R² (chart above) | – |
| 5. Paper replication | up/down with logistic regression + XGBoost stacking, RFE, tuned on time-series CV | 49.4% accuracy (paper: 90.4%) | 49.5% (always up) |
| 6. Return target, scale-free features | the structure of `src/`, single train/test split | LSTM direction 54.9% (turned out to be luck, see lesson 3) | 49.7% |
| 7. **Current version** | + retraining after early stopping, significance tests, walk-forward, SHAP, shuffle-tested backtest | see [Results](#results) | |

Steps 4–6 were earlier versions of the code in `src/`.

---

## Trading strategy

This is the strategy design, written before the backtest:

1. **Buy signal:** buy when the model predicts a rise of at least **X = A + T** over the next interval.
   - **T** is the total trading cost of a buy and a sell: about 0.1% fee per order × 2 + about 0.05% bid-ask spread ≈ **0.25%**.
   - **A** is the minimum potential profit that is worth the risk.
2. **Position:** buy a percentage of the portfolio against USDT.
3. **Stop-loss:** at the current price minus 50% of the expected rise (or a fixed amount). The bot tracks it itself instead of placing it on the exchange, because placing an order costs a fee.
4. **Each new interval:**
   - if the predicted rise is at least **Y**, hold (Y can differ from X; Y = 0 is a natural start)
   - if the predicted rise is at least X, optionally buy more
   - otherwise, sell everything with a limit order and cancel the stop-loss
5. **Order type:** with expected change E and expected profit **U = E − T**:
   - if U < 0.5%, use a limit order priced one tick better than the best price, so it's first in the queue (saves about 0.05% spread; it's fine if it doesn't fill)
   - if U ≥ 0.5% (= 2T), use a market order
   - simplified version: only buy when U > 0.5%

**What [`backtest.py`](src/backtest.py) implements:**
- daily candles, with T = 0.25%, A = 0.5% (so it buys only when the prediction is ≥ 0.75%, i.e. U ≥ 0.5%) and Y = 0
- all-in positions and market orders at the close
- the original stop-loss rule, plus the volatility-based alternative described in the results
- every stop checked against each day's low

**Not simulated:** limit orders and queue position (daily data can't show fills), adding to a position, and partial position sizes.

---

## Ideas for future work

- **Sentiment features** from news and social media, as in Gurgul et al. (2025), or simpler daily series such as the Crypto Fear & Greed index. The hard part is collecting reliable historical data.
- **Position sizing** based on the classifier's probability or recent volatility, instead of all-in trades.
- **Error distribution:** how often the prediction lands within $100, $200, ... of the real price.
- **Shorter time frames** (minutes or hours), with literature that focuses on them.
- **LLM-based multi-agent frameworks** such as [TradingAgents](https://github.com/TauricResearch/TradingAgents), to bring in fundamental and news information.
- **An interactive dashboard** (e.g. Streamlit) to explore predictions and backtests.

---

## How to run

Tested with Python 3.12.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-lstm.txt   # or requirements.txt to skip TensorFlow (no LSTM)

python src/train_regressor.py     # XGBoost, Random Forest, LSTM vs naive, SHAP chart   (~40 s)
python src/walk_forward.py        # walk-forward validation (~2 min; --no-lstm is faster)
python src/backtest.py            # trading rules on the predictions, with shuffle test  (~25 s)
python src/train_classifier.py    # up/down classifier with hyperparameter tuning        (~30 s)
python src/predict_tomorrow.py    # update the data and predict tomorrow
pytest                            # 18 unit tests
```

Without TensorFlow, the scripts skip the LSTM and run the other models. Re-running gives identical numbers on the same setup; other hardware or library versions can differ slightly, mainly for the LSTM.

**More data** (optional):

```bash
# refresh the daily data
python src/download_data.py --start 2018-04-01 --end 2026-04-01 --interval 1d

# 1-minute data for the experiments (about 470 MB; not stored in the repository)
python src/download_data.py --start 2017-08-17 --end 2026-02-12 --interval 1m
python experiments/xgboost_log_price.py --preset minute_full_history
```

## Data and references

- **Data:** Binance spot BTC/USDT candles from [data.binance.vision](https://data.binance.vision). See also the [Binance Spot API docs](https://developers.binance.com/docs/binance-spot-api-docs/rest-api).
- F. X. Diebold, R. S. Mariano (1995). *Comparing Predictive Accuracy.* Journal of Business & Economic Statistics 13(3), 253–263.
- V. Gurgul, S. Lessmann, W. K. Härdle (2025). *Deep learning and NLP in cryptocurrency forecasting: Integrating financial, blockchain, and social media data.* International Journal of Forecasting 41, 1666–1695. [doi:10.1016/j.ijforecast.2025.02.007](https://doi.org/10.1016/j.ijforecast.2025.02.007)
- T. J. Samson, N. D. Ayebamieprete, S. E. Iheagwara, A. Ishaq (2025). *Development of Bitcoin Closing Price Prediction Model Using Machine Learning.* International Journal of Research and Innovation in Applied Science (IJRIAS), Volume X, Issue VIII. [doi:10.51584/IJRIAS.2025.100800047](https://doi.org/10.51584/IJRIAS.2025.100800047). This is the paper replicated in step 5.

*This is a learning project, not financial advice.* Licensed under the [MIT License](LICENSE).
