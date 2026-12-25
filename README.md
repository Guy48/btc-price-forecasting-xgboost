# Bitcoin Price Prediction with XGBoost, Random Forest and LSTM

An end-to-end machine learning project on Bitcoin price data:
- download 8 years of daily candles (and 4.5 million 1-minute candles) from Binance
- engineer technical-indicator features
- train XGBoost, Random Forest and LSTM models, plus a tuned XGBoost up/down classifier
- compare everything against simple baselines
- backtest a fee-aware trading strategy

**Spoiler:** no model reliably beats the naive forecast "tomorrow's price = today's price". This README explains why and what I learned on the way, which turned out to be the most valuable part of the project.

**Tech:** Python, pandas, NumPy, scikit-learn, XGBoost, TensorFlow/Keras, matplotlib, pytest

---

## What worked and what didn't

**Worked well**
- **Data pipeline:** downloads any date range of Binance candles. It retries on errors and handles the change in Binance's timestamp format (milliseconds → microseconds).
- **No look-ahead leakage:**
  - the train/test split is chronological
  - every feature uses only data available at prediction time, and a unit test checks this
  - scalers, feature selection and early stopping use training data only
- **Fixing the "flat line" problem:** early models drew a flat line whenever Bitcoin traded above its training-period high. Predicting *returns* with *scale-free* features fixed it (details [below](#1-tree-models-cannot-extrapolate)).
- **Honest evaluation:**
  - every model is compared with a naive forecast and an "always up" guess
  - fixed random seeds make every result reproducible
- **Hyperparameter tuning** with `RandomizedSearchCV` + `TimeSeriesSplit`, and **early stopping** for XGBoost and the LSTM.
- **A backtest** of the trading rules, with fees, a stop-loss, and a buy-and-hold comparison.

**Didn't work**
- **Price error:** no model beats the naive forecast. XGBoost ties it; Random Forest and the LSTM are 3–4% worse.
- **Direction:** up/down accuracy is 50–55%, close to a coin flip. The dedicated classifier gets 50.3% against 49.7% for "always up".
- **Minute-level prediction:** much worse than naive. 1.19% error against 0.04% for "no change", and 20.7% on the full history.
- **The trading strategy:** one of three models beat buy-and-hold, but its whole profit came from 2 trades. The stop-loss rule was far too tight: 37 of its 44 trades were stopped out.
- **Reproducing a paper:** I could not get anywhere near the 90.4% up/down accuracy reported in a paper I tried to replicate; I got about 50%.

---

## Project structure

```
├── data/
│   └── BTCUSDT_1d.csv          daily BTC/USDT candles, 2018-04-01 to 2026-04-01
├── src/
│   ├── download_data.py        download candles from Binance's public data site
│   ├── features.py             technical-indicator features + prediction target (shared)
│   ├── train_regressor.py      XGBoost, Random Forest and LSTM vs a naive baseline
│   ├── train_classifier.py     XGBoost up/down classifier tuned with time-series CV
│   └── backtest.py             fee-aware trading rules applied to the predictions
├── experiments/
│   └── xgboost_log_price.py    early experiments (log-price target), kept to show what failed
├── tests/
│   └── test_features.py        look-ahead leakage test and other checks
└── results/                    charts and metric tables written by the scripts
```

## How it works

**1. Data:** [`download_data.py`](src/download_data.py) downloads one zip file per day from [data.binance.vision](https://data.binance.vision). It reads the CSV inside in memory, converts the timestamps to seconds and joins the days together. The repository includes the daily file (2,923 days).

**2. Features:** [`features.py`](src/features.py) builds 31 features:
- moving averages and EMAs (5–200 days), MACD, RSI, stochastic oscillator, Bollinger bands, ATR, CCI
- candle shape, volume compared with its average, and returns over the last 1–20 days

Two rules shape them:
- **Only past data:** the features for day *t* use data up to the close of day *t*, the moment the prediction is made. `test_features.py` checks that removing future rows does not change any past feature value.
- **Scale-free:** features are ratios and returns ("price is 3% above its 50-day average"), never dollar amounts. A model trained on 2018–2024 prices then still works at 2025 price levels.

**3. Regression:** [`train_regressor.py`](src/train_regressor.py) predicts **tomorrow's log return**. The predicted price is today's close × e^(predicted return).
- **Split:** chronological, 80/20. Training covers 2018-10 to 2024-10 (2,178 days) and testing 2024-10 to 2026-03 (545 days).
- **Feature selection:** each feature is scored on the training data by averaging three measures: correlation with the target, Random Forest importance and XGBoost importance. The top 25% are kept, which is 8 of 31.
- **Models:**
  - **XGBoost:** shallow trees, early stopping on the last 20% of the training period
  - **Random Forest**
  - **LSTM:** two layers, using the last 10 days of features
- **Baselines:** the naive forecast (predicted return = 0) and "always up".

**4. Classification:** [`train_classifier.py`](src/train_classifier.py) predicts up or down directly. An XGBoost classifier is tuned with a 30-candidate randomized search over 4 time-series cross-validation folds. Each fold trains on the past and validates on the period right after it.

**5. Backtest:** [`backtest.py`](src/backtest.py) simulates the [trading rules](#trading-strategy) on the regression models' test-period predictions.

---

## Results

All numbers are for the test period, 2024-10-03 to 2026-03-31 (545 days), and come straight from the scripts.

### Next-day price prediction

| Model | MAE | MAPE | MAE vs naive | Direction accuracy |
|---|---|---|---|---|
| Naive (tomorrow = today) | $1,554 | 1.69% | – | – |
| XGBoost | $1,556 | 1.70% | +0.1% | 51.4% |
| Random Forest | $1,603 | 1.74% | +3.2% | 52.5% |
| LSTM | $1,611 | 1.76% | +3.7% | 54.9% |
| Always up | – | – | – | 49.7% |

![Regression results](results/regression_results.png)

- **XGBoost ties the naive forecast.** Early stopping kept only 19 small trees, so its predictions barely move away from "no change" (see the flat orange line in the returns chart). With so little signal in the data, staying close to zero is the best the model can do, and it learned that.
- **Random Forest and the LSTM** react more, but their extra moves add error rather than removing it.
- **The LSTM's 54.9% direction accuracy** is the best result. Still, on 545 days a coin flip's standard error is about 2.1 points, so it's only about two standard errors above 50%. With several models tested, that can easily be luck, and the same model lost money in the backtest.

![Feature importance](results/feature_importance.png)

The most useful features were recent returns (1, 5 and 14 days), the shape of the day's candle, and the stochastic oscillator: short-term momentum and mean reversion.

### Up/down classifier

| | Accuracy |
|---|---|
| Cross-validation, training period | 53.9% |
| **Test period** | **50.3%** |
| Always "up" | 49.7% |
| Test, on "confident" days only (probability ≥ 0.6 or ≤ 0.4; 191 days) | 51.3% |

<img src="results/confusion_matrix.png" width="380" alt="Confusion matrix">

- **The tuned classifier is a coin flip on unseen data.** Its 53.9% cross-validation score was optimistic: picking the best of 30 parameter sets on noisy data tends to pick a lucky one.
- **"Confident" predictions were not more accurate** in any meaningful way.

### Trading backtest

| Strategy | Total return | Trades | Winning trades | Days in market |
|---|---|---|---|---|
| Buy and hold | +12.1% | 1 | – | 100% |
| XGBoost signals | 0.0% | 0 | – | 0% |
| Random Forest signals | +13.9% | 44 | 15.9% | 13.6% |
| LSTM signals | −12.9% | 51 | 7.8% | 13.9% |

![Backtest](results/backtest.png)

- **XGBoost never trades:** its predictions never reach the 0.75% buy threshold.
- **Random Forest ends slightly ahead of buy-and-hold, but not because of skill.** 37 of its 44 trades hit the stop-loss, and its whole profit comes from two trades during the November 2024 rally (+15.3% and +11.3%). Buy-and-hold was far ahead for most of the period and only fell back in the 2025–2026 decline.
- **The stop-loss rule is the main weakness.** "Entry price minus half of the expected rise" puts it typically about 0.5% below entry (at most 1.25%), while Bitcoin's median daily range in this period was 3.2%. So random noise triggers it.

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

### 3. Leakage can go both ways
To be safe, the first version shifted *every* feature one extra day back. As a result the model predicted two days ahead, while the naive baseline used today's price, an unfair comparison against the model. The correct setup:
- features use data up to the close of day *t*
- the target is day *t+1*
- a unit test locks this in

### 4. Past prices alone carry very little signal for tomorrow
- Daily returns behave almost like a random walk.
- In the early experiments, price-level features (the current price and its moving averages) dominated feature importance: the model was memorising price levels, not finding patterns.
- With scale-free features the models are honest about it: they predict returns close to zero.

### 5. Small test sets mislead
- An early daily experiment got 54% direction accuracy, but on only 46 test days. With a standard error of about 7 points, that says almost nothing.
- The final evaluation uses 545 test days.

### 6. Trading rules need realistic testing
A stop-loss that sounds sensible on paper gets triggered constantly by normal daily price swings.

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
| 6. **Final version** (`src/`) | return target, scale-free features, leakage test, baselines, backtest | see [Results](#results) | |

Steps 4 and 5 were earlier versions of the code in `src/`.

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
- the stop-loss at entry − 50% of the expected rise, checked against each day's low

**Not simulated:** limit orders and queue position (daily data can't show fills), adding to a position, and partial position sizes.

---

## Ideas for future work

- **Sentiment features** from news and social media, as in Gurgul et al. (2025). The hard part is collecting reliable historical data.
- **A better stop-loss:** base it on the model's typical error compared with the typical daily move, instead of a fraction of the expected rise.
- **Trade only on high-confidence predictions,** using the classifier's probability, and look at the error distribution (how often the prediction lands within $100, $200, ...).
- **Walk-forward evaluation** over many test periods instead of a single 80/20 split.
- **Shorter time frames** (minutes or hours), with literature that focuses on them.
- **LLM-based multi-agent frameworks** such as [TradingAgents](https://github.com/TauricResearch/TradingAgents), to bring in fundamental and news information.

---

## How to run

Tested with Python 3.12.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/train_regressor.py     # XGBoost, Random Forest, LSTM vs naive baseline  (~40 s)
python src/train_classifier.py    # up/down classifier with hyperparameter tuning    (~30 s)
python src/backtest.py            # trading rules on the regressor's predictions
pytest                            # tests, including the look-ahead leakage test
```

TensorFlow is only needed for the LSTM. Without it, `train_regressor.py` skips the LSTM and runs the other models.

**More data** (optional):

```bash
# refresh the daily data
python src/download_data.py --start 2018-04-01 --end 2026-04-01 --interval 1d

# 1-minute data for the experiments (~3,100 files, about 470 MB; not stored in the repository)
python src/download_data.py --start 2017-08-17 --end 2026-02-12 --interval 1m
python experiments/xgboost_log_price.py --preset minute_full_history
```

## Data and references

- **Data:** Binance spot BTC/USDT candles from [data.binance.vision](https://data.binance.vision). See also the [Binance Spot API docs](https://developers.binance.com/docs/binance-spot-api-docs/rest-api).
- V. Gurgul, S. Lessmann, W. K. Härdle (2025). *Deep learning and NLP in cryptocurrency forecasting: Integrating financial, blockchain, and social media data.* International Journal of Forecasting 41, 1666–1695. [doi:10.1016/j.ijforecast.2025.02.007](https://doi.org/10.1016/j.ijforecast.2025.02.007)
- T. J. Samson, N. D. Ayebamieprete, S. E. Iheagwara, A. Ishaq (2025). *Development of Bitcoin Closing Price Prediction Model Using Machine Learning.* International Journal of Research and Innovation in Applied Science (IJRIAS), Volume X, Issue VIII. [doi:10.51584/IJRIAS.2025.100800047](https://doi.org/10.51584/IJRIAS.2025.100800047). This is the paper replicated in step 5.

*This is a learning project, not financial advice.*
