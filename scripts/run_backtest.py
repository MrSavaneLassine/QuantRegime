# scripts/run_backtest.py
import pandas as pd
from src.config import load_config
from src.allocation import regimes_to_weights, baseline_weights
from src.backtest import backtest
from src.metrics import compute_metrics

cfg = load_config()
prices = pd.read_parquet("data/processed/prices.parquet")
assets = list(prices.columns)
rule = {int(k): v for k, v in cfg["allocation_rule"].items()}

strategies = {}
for name in ["kmeans", "gmm"]:
    reg = pd.read_csv(f"data/outputs/regimes_{name}.csv",
                      parse_dates=["date"], index_col="date")["regime"]
    strategies[f"strat_{name}"] = regimes_to_weights(reg, rule, assets)
strategies["baseline"] = baseline_weights(prices.index, cfg["baseline_weights"], assets)

results, rows = {}, []
test_start = pd.Timestamp(cfg["split"]["test_start"])
for name, w in strategies.items():
    bt = backtest(prices, w, cost_bps=cfg["cost_bps"],
                  lag=cfg["lag"], freq=cfg["rebalance"])
    results[name] = bt["value"]
    for period, sl in [("dev", bt.index < test_start), ("test", bt.index >= test_start)]:
        sub = bt[sl]
        rows.append({"strategy": name, "period": period,
                     **compute_metrics(sub["net_ret"], sub["turnover"], cfg["rf_annual"])})

pd.DataFrame(results).rename_axis("date").to_csv("data/outputs/backtest_results.csv")
pd.DataFrame(rows).to_csv("data/outputs/metrics.csv", index=False)