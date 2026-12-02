"""Forecast the historical Bézier and adaptive envelope knots from past OHLC."""

import csv
import json

import numpy as np
import torch
from torch import nn
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.special import ndtri
from scipy.stats import rankdata

import stock_forecast_comparison as base
from stock_distributions import ROOT, STOCKS, read_snapshot
from stock_market_envelopes import (
    DEFAULT_EPSILON, SITE, adaptive, contain, reset_band, sigmoid_smooth, tanh_smooth,
)

OUT = ROOT / "envelope_forecasts"
METHODS = ("bezier", "adaptive", "sigmoid")
MODELS = ("Linear regressive", "RNN", "LSTM", "Persistence")
DELAY = 10


def reference(prices, calibration_end):
    scale = max(.01, float(np.median(np.abs(np.diff(prices[:calibration_end])))))
    delta = 2 * scale
    margin = max(.01, .10 * delta)
    threshold, _, _ = adaptive(prices[:calibration_end], calibration_end, delta, scale, margin)
    extrema = np.array([minimum_filter1d(prices, size=21, mode="nearest") - delta,
                        maximum_filter1d(prices, size=21, mode="nearest") + delta])
    reset, _ = reset_band(prices, delta, threshold, DEFAULT_EPSILON * delta)
    bounds = np.stack([contain(prices, candidate, margin)[0].T
                       for candidate in (extrema, tanh_smooth(reset), sigmoid_smooth(reset))], axis=1)
    return bounds


def encode(bounds, anchor):
    center = bounds.mean(axis=-1) - anchor
    log_radius = np.log((bounds[..., 1] - bounds[..., 0]) / 2)
    return np.stack((center, log_radius), axis=-1)


def decode(encoded, anchor):
    center = encoded[..., 0] + anchor
    radius = np.exp(encoded[..., 1])
    return np.stack((center - radius, center + radius), axis=-1)


def windows(values, bounds, end):
    origins = np.arange(base.LOOKBACK, end - DELAY - base.FORECAST + 1)
    histories = base.inputs_at(values, origins)
    targets = encode(bounds[origins[:, None] + np.arange(base.FORECAST)],
                     histories[:, -1, 1, None, None])
    return histories, targets


def fit(values, bounds, end, cell, seed, *, validation_end=None, epochs=None):
    x, y = windows(values, bounds, end)
    # Use history relative to its final close to reduce sensitivity to level shifts.
    def features(history):
        relative = history.copy()
        relative[..., :2] -= history[:, -1, 1, None, None]
        return relative

    x = features(x)
    flat_y = y.reshape(len(y), -1)
    low, high = y[..., 1].min(axis=(0, 1)), y[..., 1].max(axis=(0, 1))

    def unpack(encoded, history):
        encoded = encoded.reshape(-1, base.FORECAST, len(METHODS), 2)
        encoded[..., 1] = np.clip(encoded[..., 1], low - np.log(4), high + np.log(4))
        return decode(encoded, history[:, -1, 1, None, None])

    if cell is None:
        predict = base.linear_fit(x.reshape(len(x), -1), flat_y)
        return lambda history: unpack(predict(features(history).reshape(len(history), -1)), history)

    mean = x.mean(axis=(0, 1))
    scale = np.maximum(x.std(axis=(0, 1)), 1e-6)
    target_mean = flat_y.mean(axis=0)
    target_scale = np.maximum(flat_y.std(axis=0), 1e-6)
    inputs = base.as_tensor((x - mean) / scale)
    targets = base.as_tensor((flat_y - target_mean) / target_scale)
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    recurrent = cell(3, base.HIDDEN, batch_first=True)
    head = nn.Linear(base.HIDDEN, flat_y.shape[1])
    optimizer = torch.optim.Adam([*recurrent.parameters(), *head.parameters()], lr=.003)

    def forward(batch):
        states, _ = recurrent(batch)
        return head(states[:, -1])

    def predict(history):
        with torch.inference_mode():
            encoded = forward(base.as_tensor((features(history) - mean) / scale)).numpy()
        return unpack(encoded * target_scale + target_mean, history)

    if validation_end is not None:
        origins = np.arange(end, validation_end - DELAY, base.FORECAST)
        validation = base.inputs_at(values, origins)
        indices = origins[:, None] + np.arange(base.FORECAST)
        available = indices < validation_end - DELAY
        truth = bounds[indices[available]]
        best = (np.inf, 0)

    for epoch in range(1, (epochs or max(base.CHECKPOINTS)) + 1):
        for indices in torch.randperm(len(inputs), generator=order).split(128):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(forward(inputs[indices]), targets[indices])
            loss.backward()
            nn.utils.clip_grad_norm_([*recurrent.parameters(), *head.parameters()], 1.0)
            optimizer.step()
        if validation_end is not None and epoch in base.CHECKPOINTS:
            mse = np.mean((predict(validation)[available] - truth) ** 2)
            best = min(best, (float(mse), epoch))
    return best[1] if validation_end is not None else predict


def write_interval_baseline():
    """Export unconditional price-change quantiles calibrated through 2024."""
    baseline = {}
    for ticker, rows in read_snapshot().items():
        close = np.asarray([row[4] for row in rows if row[0].year <= 2024])
        baseline[ticker] = [
            np.quantile(close[lead:] - close[:-lead], [.1, .9]).round(6).tolist()
            for lead in range(1, base.FORECAST + 1)
        ]
    SITE.mkdir(exist_ok=True)
    (SITE / "interval_baseline.js").write_text(
        "const intervalBaseline = " + json.dumps(baseline, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )


def write_market_dependence():
    """Fit per-lead dependence on synchronized closes through 2024."""
    snapshot = read_snapshot()
    close = np.array([[row[4] for row in rows if row[0].year <= 2024]
                      for rows in snapshot.values()]).T
    log_close = np.log(close)
    horizons = []
    for lead in range(1, base.FORECAST + 1):
        returns = log_close[lead:] - log_close[:-lead]
        ranks = rankdata(returns, axis=0)
        normal_scores = ndtri((ranks - .5) / len(returns))
        pearson = np.corrcoef(returns, rowvar=False)
        copula = .90 * np.corrcoef(normal_scores, rowvar=False) + .10 * np.eye(close.shape[1])
        np.linalg.cholesky(copula)
        horizons.append({"observations":len(returns), "pearson":pearson.round(7).tolist(),
                         "copula":copula.round(7).tolist()})
    data = {"tickers":list(snapshot), "horizons":horizons}
    (SITE / "market_dependence.js").write_text(
        "const marketDependence = " + json.dumps(data, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    gallery = {}
    distributions = {}
    metrics = []
    prediction_columns = ("ticker", "envelope", "model", "block_sessions", "lead_sessions",
                          "issued_after_close", "target_date", "close", "actual_lower",
                          "actual_upper", "forecast_lower", "forecast_upper")
    with (OUT / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(prediction_columns)
        for stock_index, (ticker, rows) in enumerate(read_snapshot().items()):
            dates = np.asarray([row[0].isoformat() for row in rows])
            values = np.asarray([(op, close, high - low) for _, op, high, low, close, _ in rows])
            val = dates.searchsorted("2024-07-01")
            train = dates.searchsorted("2025-01-01")
            test = dates.searchsorted("2026-01-01")
            validation_bounds = reference(values[:train, 1], val)
            training_bounds = reference(values[:train, 1], train)
            bounds = reference(values[:, 1], train)
            np.testing.assert_allclose(bounds[:train-DELAY], training_bounds[:train-DELAY])
            np.testing.assert_allclose(validation_bounds[:val-DELAY], reference(values[:val, 1], val)[:val-DELAY])
            issue_origins = np.arange(test, len(dates) + 1)
            origins = issue_origins[:-1]
            histories = base.inputs_at(values, issue_origins)
            assert np.all(issue_origins - 1 - DELAY >= 0)
            direct = [fit(values, training_bounds, train, None, 490 + stock_index)(histories)]
            checkpoints = {}
            for cell in (nn.RNN, nn.LSTM):
                seed = 490 + stock_index
                epochs = fit(values, validation_bounds, val, cell, seed, validation_end=train)
                direct.append(fit(values, training_bounds, train, cell, seed, epochs=epochs)(histories))
                checkpoints[cell.__name__] = epochs
            mature = issue_origins - 1 - DELAY
            carry = bounds[mature] + (values[issue_origins - 1, 1] - values[mature, 1])[:, None, None]
            direct.append(np.repeat(carry[:, None], base.FORECAST, axis=1))
            assert all(np.isfinite(item).all() and (item[..., 0] < item[..., 1]).all() for item in direct)
            trained_close = values[:train, 1]
            move = np.quantile(np.abs(trained_close[30:] - trained_close[:-30]), .95)
            axis_size = max(1., np.ceil(1.5 * move / 5) * 5)
            distributions[ticker] = {
                "first": int(test - 1), "name": STOCKS[ticker], "dates": dates.tolist(),
                "close": values[:, 1].round(4).tolist(), "change_axis": float(axis_size),
                "paths": np.stack(direct, axis=1).round(4).tolist(),
            }
            gallery[ticker] = {"name": STOCKS[ticker], "dates": dates[test:].tolist(),
                               "close": values[test:, 1].tolist(), "epochs": checkpoints,
                               "actual": bounds[test:-DELAY].round(5).tolist(), "blocks": {}}
            for width in base.HORIZONS:
                lead = np.arange(len(origins)) % width
                issue = dates[origins - lead - 1]
                forecasts = np.stack([base.assemble_blocks(item[:-1], width) for item in direct], axis=1)
                gallery[ticker]["blocks"][width] = forecasts.round(5).tolist()
                for i, origin in enumerate(origins):
                    for j, method in enumerate(METHODS):
                        mature_target = origin < len(dates) - DELAY
                        actual = bounds[origin, j] if mature_target else ("", "")
                        for k, model in enumerate(MODELS):
                            prediction = forecasts[i, k, j]
                            writer.writerow((ticker, method, model, width, int(lead[i] + 1), issue[i],
                                             dates[origin], values[origin, 1], *actual, *prediction))
                for j, method in enumerate(METHODS):
                    truth = bounds[test:-DELAY, j]
                    for k, model in enumerate(MODELS):
                        predicted = forecasts[:-DELAY, k, j]
                        loss = np.mean((predicted - truth) ** 2, axis=0)
                        closes = values[test:-DELAY, 1]
                        covered = (predicted[:, 0] <= closes) & (closes <= predicted[:, 1])
                        width_mean = np.mean(np.diff(predicted, axis=1))
                        norm = np.median(np.abs(np.diff(values[:train, 1])))
                        metrics.append((ticker, method, model, width, len(truth), *loss, loss.mean(),
                                        loss.mean() / max(.01, norm) ** 2, covered.mean(), width_mean))
            print(ticker, checkpoints, flush=True)

    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("ticker", "envelope", "model", "block_sessions", "observations",
                         "lower_mse", "upper_mse", "mean_edge_mse", "normalized_edge_mse",
                         "close_coverage", "mean_band_width"))
        writer.writerows(metrics)
    (OUT / "data.js").write_text("const results = " + json.dumps(gallery, separators=(",", ":")) +
                                ";\nconst metrics = " + json.dumps(metrics, separators=(",", ":")) +
                                ";\n", encoding="utf-8")
    SITE.mkdir(exist_ok=True)
    (SITE / "forecast_paths.js").write_text("const forecastPaths = " +
        json.dumps(distributions, separators=(",", ":")) + ";\n", encoding="utf-8")
    write_interval_baseline()
    write_market_dependence()


if __name__ == "__main__":
    main()
