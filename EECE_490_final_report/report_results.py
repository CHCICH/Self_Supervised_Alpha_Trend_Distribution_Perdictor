"""Rebuild the report tables and holdout figure from the repository snapshot."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "report_figures"
sys.path.insert(0, str(HERE.parent))
import stock_cross_market_forecasts as market


class SameStockAttention(market.CrossTransformer):
    """Keep the training protocol fixed and hide all other stock tokens."""

    def forward(self, x):
        embedded = self.project(x) + self.time[None, :, None] + self.stock[None, None]
        history = embedded.flatten(1, 2)
        query = embedded[:, -1]
        stocks = x.shape[2]
        ids = torch.arange(stocks, device=x.device)
        mask = ids[:, None] != ids.repeat(x.shape[1])[None, :]
        context, _ = self.attention(query, history, history, attn_mask=mask, need_weights=False)
        summary = self.attention_norm(query + context)
        output = self.block_norm(summary + self.block(summary))
        return self.head(output).reshape(len(x), stocks, market.HORIZON, 2).transpose(1, 2)


def read_javascript(path, binding):
    return json.loads(path.read_text(encoding="utf-8").strip()
                      .removeprefix(f"const {binding} = ").removesuffix(";"))


def main():
    torch.set_num_threads(2)
    snapshot = market.read_snapshot()
    dates = np.array([row[0].isoformat() for row in next(iter(snapshot.values()))])
    close = np.array([[row[4] for row in rows] for rows in snapshot.values()]).T
    train, test = np.searchsorted(dates, ["2025-01-01", "2026-01-01"])
    saved = read_javascript(market.SITE / "cross_market_data.js", "crossMarketData")
    latent = read_javascript(market.SITE / "latent_data.js", "latentData")
    assert saved["dates"] == dates.tolist() and saved["tickers"] == list(snapshot)
    issues = np.array(saved["issues"])
    epochs = saved["checkpoints"]["Transformer"]
    bounds = market.panel_envelopes(close, train)
    x, y = market.samples(bounds, market.LOOKBACK - 1, train)
    trailing = market.history(bounds, issues)
    _, predict = market.fit_model(SameStockAttention, x, y, None, epochs)
    same = market.decode(predict(market.features(trailing)), *market.normalization(trailing))

    # An unconditional, lead-specific return interval fitted through 2024.
    interval = np.empty_like(same, dtype=float)
    for lead in range(1, market.HORIZON + 1):
        returns = close[lead:train] / close[:train-lead] - 1
        quantiles = np.quantile(returns, [.1, .9], axis=0).T
        interval[:, lead-1] = close[issues, :, None] * (1 + quantiles)

    with (market.SITE / "holdout_metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))[1:]
    rows += market.metrics(close, bounds, issues, {"Same stock": same, "Historical quantiles": interval})
    specs = ["Persistence", "Historical quantiles", "Same stock", "Transformer"]
    result = {name: np.array([
        np.mean([np.array(row[4:], float) for row in rows if row[0] == name and int(row[2]) == lead], axis=0)
        for lead in range(1, market.HORIZON + 1)]) for name in specs}

    table = []
    for i in [0, 4, 9, 14, 29]:
        n = int(np.sum(issues + i + 1 < len(dates)))
        for name in specs:
            error, coverage, score = result[name][i]
            print(f"{i+1:2} {name:20} {n:3} {error:8.3f} {coverage:7.4f} {score:8.3f}")
            label = "Cross-market" if name == "Transformer" else name
            mse = "--" if name == "Historical quantiles" else f"{error:.2f}"
            table.append(f"{i+1} & {label} & {mse} & {100*coverage:.1f} & {score:.2f} \\\\")
    analysis = HERE.parent / "report_analysis"
    analysis.mkdir(exist_ok=True)
    (analysis / "holdout_rows.tex").write_text(
        "\\newcommand{\\holdoutrows}{%\n" + "\n".join(table) + "\n}\n", encoding="ascii")

    saved_diagnostics = latent["diagnostics"]
    print("Dates:", len(dates), train, test-train, len(dates)-test, "Epochs:", epochs, "Issues:", len(issues))
    print("Latent:", saved_diagnostics)
    result_fit = []
    for i, ticker in enumerate(snapshot):
        changes = np.diff(close[:train, i])
        student = stats.t.fit(changes)
        normal = stats.norm.fit(changes)
        delta = (4 - 2*stats.norm.logpdf(changes, *normal).sum()) - (6 - 2*stats.t.logpdf(changes, *student).sum())
        result_fit.append((ticker, student[0], delta))
    print("AIC N-t and df:", result_fit)
    print("Simple return pct standard deviations:",
          np.quantile(100*np.std(close[1:]/close[:-1]-1, axis=0, ddof=1), [0,.5,1]))
    with (HERE.parent / "forecast_comparison/summary_mse.csv").open(newline="", encoding="utf-8") as handle:
        spot = list(csv.DictReader(handle))
    print("Spot closes:", [tuple(d[k] for k in ("model","block_sessions","mean_stock_mse"))
                           for d in spot if d["target"] == "close" and d["block_sessions"] in ("","1","5","15","30")])

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), layout="constrained")
    leads = np.arange(1, market.HORIZON + 1)
    styles = [("#526572", "--"), ("#ad6719", "-"), ("#157567", ":"), ("#224e96", "-.")]
    for name, (color, linestyle) in zip(specs, styles):
        label = "Cross-market" if name == "Transformer" else name
        vals = result[name]
        for column, ax in enumerate(axes):
            if column == 0 and name == "Historical quantiles":
                continue
            ax.plot(leads, vals[:, column] * (100 if column == 1 else 1), label=label,
                    color=color, linestyle=linestyle, linewidth=1.65)
    for ax, title, unit in zip(axes, ("Envelope error", "Close coverage", "Interval score"),
                               ("MSE (%²)", "Coverage (%)", "Score (% of issue close)")):
        ax.set(title=title, xlabel="Lead (sessions)", ylabel=unit, xticks=[1, 10, 20, 30])
        ax.grid(axis="y", alpha=.2)
    axes[1].axhline(80, color="#777777", ls=":", lw=1)
    figure.legend(*axes[1].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / "holdout.png", dpi=300)


if __name__ == "__main__":
    main()
