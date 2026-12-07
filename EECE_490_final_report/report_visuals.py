"""Build the report's data plots from the saved project outputs."""
import csv
from datetime import date
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGURES = HERE / "report_figures"
BLUE, TEAL, PURPLE, GOLD, INK = "#225d98", "#148378", "#784698", "#b36723", "#26384a"

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": INK, "text.color": INK, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "grid.alpha": .2,
})


def distributions():
    with (ROOT / "data/yahoo_finance_daily.csv").open(newline="", encoding="utf-8") as handle:
        sample = [r for r in csv.DictReader(handle) if r["ticker"] == "AAPL" and r["date"] < "2025"]
    changes = np.array([float(r["close_change"]) for r in sample if r["close_change"]])
    ranges = np.array([float(r["high_low_range"]) for r in sample])
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.45), layout="constrained")
    for ax, values, title, label, color in [
        (axes[0], changes, "(a) Daily close changes", "Close change (USD/share)", BLUE),
        (axes[1], ranges, "(b) Intraday high–low ranges", "High–low range (USD/share)", TEAL),
    ]:
        ax.hist(values, bins=37, density=True, color=color, alpha=.28, label="Observed")
        ax.set(title=title, xlabel=label, ylabel="Density")
        ax.grid(axis="y")
    z = np.linspace(changes.min(), changes.max(), 500)
    axes[0].plot(z, stats.norm.pdf(z, *stats.norm.fit(changes)), color=GOLD, ls="--", label="Gaussian")
    axes[0].plot(z, stats.t.pdf(z, *stats.t.fit(changes)), color=BLUE, label="Student-t")
    z = np.linspace(0, ranges.max(), 500)
    axes[1].plot(z, stats.gamma.pdf(z, *stats.gamma.fit(ranges, floc=0)), color=TEAL, label="Gamma")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(FIGURES / "distributions.png", dpi=300)
    plt.close(fig)


def spot_comparison():
    def apple_rows(filename, width=None):
        with (ROOT / "forecast_comparison" / filename).open(newline="", encoding="utf-8") as handle:
            return [r for r in csv.DictReader(handle) if r["ticker"] == "AAPL"
                    and r["target"] == "close" and r["target_date"] < "2026-05-01"
                    and (width is None or r["block_sessions"] == width)]

    fixed = apple_rows("time_predictions.csv")
    rolling = apple_rows("block_predictions.csv", "5")
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.75), sharey=True, layout="constrained")
    specs = [(fixed, "(a) Fixed origin", ["Flat baseline", "Damped trend", "Shifted power curve"]),
             (rolling, "(b) Reissued every five sessions", ["Student's t close", "RNN", "LSTM"])]
    for ax, (rows, title, models) in zip(axes, specs):
        days = [date.fromisoformat(r["target_date"]) for r in rows]
        if rows is rolling:
            ax.fill_between(days, [float(r["student_t_p10"]) for r in rows],
                            [float(r["student_t_p90"]) for r in rows], color=PURPLE, alpha=.12)
        for model, color, style in zip(models, [PURPLE, TEAL, GOLD], ["-", "--", ":"]):
            ax.plot(days, [float(r[model]) for r in rows], label=model, color=color, ls=style, lw=1.15)
        ax.plot(days, [float(r["actual"]) for r in rows], label="Observed", color=INK, lw=1.2)
        ax.set_title(title)
        ax.set_xlim(date(2026, 1, 1), date(2026, 4, 30))
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.set_xlabel("Target month in 2026")
        ax.grid(axis="y")
        ax.legend(fontsize=8, frameon=False, loc="best")
    axes[0].set_ylabel("AAPL close (USD/share)")
    fig.savefig(FIGURES / "spot_comparison.png", dpi=300)
    plt.close(fig)


def read_export(filename, binding):
    source = (ROOT / "final_presentation_website" / filename).read_text(encoding="utf-8")
    return json.loads(source.strip().removeprefix(f"const {binding} = ").removesuffix(";"))


def lead_components(predicted_returns, recent_move):
    components = []
    for lead, (low, high) in enumerate(predicted_returns, start=1):
        width = max(high - low, .00002)
        position = np.floor(100 * np.clip((recent_move * lead - low) / width, 0, 1) + .5) / 100
        upper_weight = .18 + .64 * position
        mix = np.array([1 - upper_weight, upper_weight])
        locations = np.array([-.66 + .28 * position, .40 + .24 * position])
        scales = np.array([.13 + .17 * position, .30 - .17 * position])
        q10, q90 = [brentq(lambda z: np.dot(mix, stats.t.cdf((z-locations)/scales, 5)) - q,
                          -20, 20) for q in (.1, .9)]
        locations = low + width * (locations - q10) / (q90 - q10)
        scales = width * scales / (q90 - q10)
        components.append(list(zip(mix, locations, scales)))
    return components


def joint_inputs(data, stock, origin, issue):
    close = np.asarray(data["close"])[:, stock]
    paths = np.asarray(data["paths"]["Transformer"][issue])[:15, stock]
    recent_move = 100 * (close[origin] - close[origin-10]) / (10 * close[origin])
    return close, paths, lead_components(paths, recent_move)


def forecast_example(data):
    origin = data["dates"].index("2026-06-01")
    issue = data["issues"].index(origin)
    stock = data["tickers"].index("AAPL")
    close, predicted_returns, lead_parts = joint_inputs(data, stock, origin, issue)
    observed_edges = np.asarray(data["bands"])[:, stock]
    horizon = len(lead_parts)
    leads = np.arange(1, horizon + 1)
    weights = .9 ** (leads - 1)
    weights /= weights.sum()
    future = close[origin] * (1 + predicted_returns / 100)
    components = [(weight * mix, location, scale)
                  for weight, parts in zip(weights, lead_parts) for mix, location, scale in parts]
    mean = sum(weight * location for weight, location, _ in components)
    radius = max(8, 1.25 * np.abs(predicted_returns).max())
    returns = np.linspace(-radius, radius, 600)
    density = sum(weight * stats.t.pdf((returns-location)/scale, 5) / scale
                  for weight, location, scale in components)

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.72), layout="constrained",
                             gridspec_kw={"width_ratios": [1.24, 1]})
    ax = axes[0]
    past = np.arange(-44, 1)
    days = origin + past
    ax.fill_between(past, *observed_edges[days].T, color=TEAL, alpha=.20,
                    label="Observed envelope")
    ax.fill_between(leads, *future.T, color=BLUE, alpha=.21, label="Forecast envelope")
    ax.plot(past, close[days], color=INK, lw=1.35, label="Observed close")
    ax.plot(np.r_[0, leads], close[origin:origin+horizon+1], color=INK, ls="--",
            lw=1.25, label="Close after issue")
    ax.axvline(0, color="#687c8d", lw=.95)
    ax.set(title="(a) Bounds and observed closes", xlabel="Sessions from forecast issue",
           ylabel="AAPL close (USD/share)")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax = axes[1]
    ax.fill_between(returns, density, color=BLUE, alpha=.19)
    ax.plot(returns, density, color=BLUE)
    ax.axvline(mean, color=GOLD, ls="--", label=f"Mixture mean {mean:+.2f}%")
    ax.axvline(0, color="#8292a0", lw=.8)
    ax.set(title="(b) Weighted return density", xlabel="Return from issue close (%)", ylabel="Density")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y")
    fig.savefig(FIGURES / "forecast.png", dpi=300)
    plt.close(fig)


def dependence(data):
    symbols = data["tickers"]
    values = np.array(data["correlations"][14]["pearson"])
    fig, ax = plt.subplots(figsize=(4, 3.4), layout="constrained")
    img = ax.imshow(values, cmap="RdBu", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(symbols)), symbols, rotation=90, fontsize=7.3)
    ax.set_yticks(range(len(symbols)), symbols, fontsize=7.3)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    a, b = symbols.index("AAPL"), symbols.index("NVDA")
    for x, y in [(a, b), (b, a)]:
        ax.add_patch(plt.Rectangle((x-.5, y-.5), 1, 1, fill=False, color="#ffbd57", lw=1.25))
    fig.colorbar(img, ax=ax, shrink=.76, label="Pearson correlation")
    fig.savefig(FIGURES / "correlation.png", dpi=300)
    plt.close(fig)


def closing_examples(data, latent):
    origin = data["dates"].index("2026-06-01")
    issue = data["issues"].index(origin)
    tickers = ["AAPL", "NVDA"]
    stocks = [data["tickers"].index(ticker) for ticker in tickers]
    inputs = [joint_inputs(data, stock, origin, issue) for stock in stocks]
    axes = [np.linspace(-max(8, 1.5*np.max(np.abs(paths))),
                         max(8, 1.5*np.max(np.abs(paths))), 104)
            for _, paths, _ in inputs]
    x, y = np.meshgrid(*axes)
    joint = np.zeros_like(x)
    weights = .9 ** np.arange(15)
    weights /= weights.sum()

    for h, weight in enumerate(weights):
        densities, z = [], []
        for grid, (_, _, components) in zip((x, y), inputs):
            parts = components[h]
            cdf = sum(w * stats.t.cdf((grid-m)/s, 5) for w, m, s in parts)
            densities.append(sum(w * stats.t.pdf((grid-m)/s, 5) / s for w, m, s in parts))
            z.append(stats.norm.ppf(np.clip(cdf, 1e-8, 1 - 1e-8)))
        rho = data["correlations"][h]["copula"][stocks[0]][stocks[1]]
        a, b = z
        variance = 1 - rho ** 2
        copula = np.exp((2*rho*a*b - rho**2*(a*a+b*b))/(2*variance)) / np.sqrt(variance)
        joint += weight * copula * densities[0] * densities[1]

    fig = plt.figure(figsize=(4.2, 3.4))
    ax = fig.add_axes([.04, .13, .83, .81], projection="3d")
    ax.plot_surface(x, y, joint, cmap="Blues", linewidth=0, antialiased=True, rcount=50, ccount=50)
    ax.set_xlabel("AAPL return (%)", labelpad=1)
    ax.set_ylabel("NVDA return (%)", labelpad=1)
    ax.set_zlabel("Joint density", labelpad=4)
    ax.view_init(elev=29, azim=-53)
    ax.tick_params(labelsize=7)
    fig.savefig(FIGURES / "joint.png", dpi=300)
    plt.close(fig)

    observed = np.asarray(latent["observed"])
    origin_index = origin - latent["first"]
    history = observed[origin_index-30:origin_index+1, stocks, :]
    future = np.asarray(latent["forecast"]["Transformer"][issue])
    keep = np.array(latent["leads"]) <= 15
    paths = np.concatenate((history[-1:], future[keep][:, stocks, :]), axis=0)
    fig = plt.figure(figsize=(7.2, 2.62), layout="constrained")
    three = fig.add_subplot(1, 2, 1, projection="3d")
    two = fig.add_subplot(1, 2, 2)
    for i, (ticker, color) in enumerate(zip(tickers, (BLUE, TEAL))):
        track = history[:, i]
        forecast = paths[:, i]
        three.plot(*track.T, color=color, lw=1.5)
        three.plot(*forecast.T, color=color, lw=1.55, ls="--", marker=".", markersize=3)
        three.scatter(*track[-1], color=color, s=15)
        two.plot(*track[:, :2].T, color=color, label=ticker)
        two.plot(*forecast[:, :2].T, color=color, ls="--", marker=".", markersize=4)
        two.scatter(*track[-1, :2], color=color, s=14)
    three.set(title="(a) 3D latent paths", xlabel="Coordinate 1", ylabel="Coordinate 2",
              zlabel="Coord. 3")
    three.view_init(elev=26, azim=-59)
    three.tick_params(labelsize=7, pad=0)
    two.set(title="(b) Projection of the same paths", xlabel="Coordinate 1", ylabel="Coordinate 2")
    two.grid()
    two.legend(frameon=False)
    fig.savefig(FIGURES / "latent.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    distributions()
    spot_comparison()
    panel = read_export("cross_market_data.js", "crossMarketData")
    forecast_example(panel)
    dependence(panel)
    closing_examples(panel, read_export("latent_data.js", "latentData"))
