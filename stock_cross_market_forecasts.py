"""Train the cross-market envelope and latent models used in the final gallery."""

import csv
import json
import sys

import numpy as np
import torch
from scipy.signal import lfilter
from scipy.spatial import cKDTree
from scipy.special import ndtri, stdtr
from scipy.stats import rankdata
from torch import nn

from stock_distributions import ROOT, STOCKS, read_snapshot
from stock_market_envelopes import reset_band

SITE = ROOT / "final_presentation_website"
LOOKBACK = 60
HORIZON = 30
WINDOW = 15
LATENT_LEADS = np.array([1, 3, 6, 10, 15, 20, 25, 30])
BINS = np.r_[-5., np.linspace(-.40, .40, 49), 5.]
WEIGHTS = .90 ** np.arange(WINDOW - 1, -1, -1)
WEIGHTS /= WEIGHTS.sum()
SLOPE_MAX = 2.5
SLOPE_MIN = .25
SLOPE_EPS = .002


def panel_envelopes(closes, train_end):
    """Trailing-only adaptive boxes with one-sided smoothing and strict clearance."""
    result = []
    for close in closes.T:
        scale = max(.01, float(np.median(np.abs(np.diff(close[:train_end])))))
        delta = 2 * scale
        epsilon = .1 * delta
        raw, _ = reset_band(close, delta, 2 * scale, epsilon)
        smoothed = np.array([lfilter([.2], [1., -.8], curve, zi=[.8 * curve[0]])[0]
                             for curve in raw])
        smoothed[0] = np.minimum(smoothed[0], close - epsilon)
        smoothed[1] = np.maximum(smoothed[1], close + epsilon)
        result.append(smoothed.T)
    return np.stack(result, axis=1)


def history(bounds, issues):
    return bounds[issues[:, None] + np.arange(1 - LOOKBACK, 1)]


def normalization(history):
    center = history[:, -1].mean(axis=-1)
    return center, np.maximum(center, 1e-4)


def encode(bounds, center, scale):
    midpoint = bounds.mean(axis=-1)
    radius = np.maximum((bounds[..., 1] - bounds[..., 0]) / 2, 1e-6)
    return np.stack((100 * (midpoint - center[:, None]) / scale[:, None],
                     np.log(100 * radius / scale[:, None])), axis=-1)


def features(histories):
    return encode(histories, *normalization(histories)).astype(np.float32)


def decode(states, center, scale):
    mid = center[:, None] + states[..., 0] * scale[:, None] / 100
    radius = np.exp(np.clip(states[..., 1], -7, 3)) * scale[:, None] / 100
    return np.stack((mid - radius, mid + radius), axis=-1)


class CrossRNN(nn.Module):
    def __init__(self, stocks):
        super().__init__()
        self.stocks = stocks
        self.rnn = nn.RNN(stocks * 2, 64, batch_first=True)
        self.head = nn.Linear(64, HORIZON * stocks * 2)

    def forward(self, x):
        states, _ = self.rnn(x.flatten(2))
        return self.head(states[:, -1]).reshape(-1, HORIZON, self.stocks, 2)


class CrossTransformer(nn.Module):
    def __init__(self, stocks):
        super().__init__()
        d = 24
        self.project = nn.Linear(2, d)
        self.time = nn.Parameter(torch.randn(LOOKBACK, d) * .15)
        self.stock = nn.Parameter(torch.randn(stocks, d) * .15)
        self.temporal = nn.MultiheadAttention(d, 4, batch_first=True)
        self.temporal_norm = nn.LayerNorm(d)
        self.cross = nn.TransformerEncoderLayer(d, 4, dim_feedforward=48,
                                               dropout=.05, batch_first=True)
        self.head = nn.Linear(d, 2 * HORIZON)

    def forward(self, x):
        batch, sessions, stocks, _ = x.shape
        embedded = self.project(x) + self.time[None, :, None] + self.stock[None, None]
        time = embedded.transpose(1, 2).reshape(batch * stocks, sessions, -1)
        query = time[:, -1:]
        context, _ = self.temporal(query, time, time, need_weights=False)
        summaries = self.temporal_norm(query + context).reshape(batch, stocks, -1)
        return self.head(self.cross(summaries)).reshape(batch, stocks, HORIZON, 2).transpose(1, 2)


def fit_model(model_type, train, target, validation, epochs):
    torch.manual_seed(490)
    model = model_type(train.shape[2])
    x = torch.as_tensor(train)
    y = torch.as_tensor(target, dtype=torch.float32)
    x_mean, x_scale = x.mean(dim=(0, 1)), x.std(dim=(0, 1)).clamp_min(.01)
    y_mean, y_scale = y.mean(dim=0), y.std(dim=0).clamp_min(.01)
    x = (x - x_mean) / x_scale
    y = (y - y_mean) / y_scale
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    best = (np.inf, 1)
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(x)).split(64):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x[ids]), y[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        if validation is not None and epoch in (2, 4, 6, 8, 12, 16):
            model.eval()
            vx, vy = validation
            with torch.inference_mode():
                score = nn.functional.mse_loss(
                    model((torch.as_tensor(vx) - x_mean) / x_scale),
                    (torch.as_tensor(vy, dtype=torch.float32) - y_mean) / y_scale,
                ).item()
            best = min(best, (score, epoch))
    if validation is not None:
        return best[1]
    model.eval()

    def predict(features_to_predict):
        with torch.inference_mode():
            data = (torch.as_tensor(features_to_predict) - x_mean) / x_scale
            return torch.cat([model(batch) * y_scale + y_mean for batch in data.split(64)]).numpy()

    return model, predict


def samples(bounds, start, stop):
    issues = np.arange(start, stop - HORIZON)
    hist = history(bounds, issues)
    return features(hist), encode(bounds[issues[:, None] + np.arange(1, HORIZON + 1)], *normalization(hist))


def copula_dependence(close, train_end):
    levels = np.log(close[:train_end])
    records = []
    for lead in range(1, HORIZON + 1):
        returns = levels[lead:] - levels[:-lead]
        ranks = rankdata(returns, axis=0)
        latent = ndtri((ranks - .5) / len(returns))
        rank_correlation = .90 * np.corrcoef(latent, rowvar=False) + .10 * np.eye(close.shape[1])
        records.append({"pearson": np.corrcoef(returns, rowvar=False).round(4).tolist(),
                        "copula": rank_correlation.round(4).tolist()})
    return records


def boundary_templates():
    p = np.linspace(0., 1., 101)
    upper = .18 + .64 * p
    weights = np.stack((1 - upper, upper), axis=1)
    location = np.stack((-.66 + .28 * p, .40 + .24 * p), axis=1)
    scale = np.stack((.13 + .17 * p, .30 - .17 * p), axis=1)
    low, high = np.full((101, 2), -5.), np.full((101, 2), 5.)
    for _ in range(27):
        middle = (low + high) / 2
        cdf = (stdtr(5, (middle[..., None] - location[:, None]) / scale[:, None]) *
               weights[:, None]).sum(axis=-1)
        low = np.where(cdf < [.1, .9], middle, low)
        high = np.where(cdf < [.1, .9], high, middle)
    q10, q90 = ((low + high) / 2).T
    return (location - q10[:, None]) / (q90 - q10)[:, None], scale / (q90 - q10)[:, None], weights


TEMPLATE = boundary_templates()


def representations(windows):
    """Flatten bin locations and mixture masses for recent causal envelope paths."""
    anchor = windows[:, 0].mean(axis=-1)
    relative = windows[:, 1:] / anchor[:, None, None] - 1
    lower, upper = relative.transpose(2, 0, 1)
    width = np.maximum(upper - lower, 1e-6)
    positions = np.rint(100 * np.clip(-lower / width, 0, 1)).astype(np.intp)
    location, scale, weight = (table[positions] for table in TEMPLATE)
    location = lower[..., None] + width[..., None] * location
    scale = width[..., None] * scale
    cdf = (stdtr(5, (BINS - location[..., None]) / scale[..., None]) *
           weight[..., None]).sum(axis=2)
    mass = np.diff((cdf * WEIGHTS[None, :, None]).sum(axis=1), axis=1)
    mass[:, 0] += (cdf[:, :, 0] * WEIGHTS).sum(axis=1)
    mass[:, -1] += 1 - (cdf[:, :, -1] * WEIGHTS).sum(axis=1)
    bin_position = np.clip((BINS[1:] + BINS[:-1]) / 2, -.42, .42) / .42
    pairs = np.stack((np.broadcast_to(bin_position, mass.shape), np.sqrt(np.maximum(0., mass))), axis=-1)
    drift = 100 * (windows[:, -1] - windows[:, -2]) / anchor[:, None]
    return pairs.reshape(len(mass), -1).astype(np.float32), drift.astype(np.float32)


def state_bank(sequences, endpoints):
    windows = sequences[endpoints[:, None] + np.arange(-WINDOW, 1)]
    flat = windows.transpose(0, 2, 1, 3).reshape(-1, WINDOW + 1, 2)
    chunks = [representations(part) for part in np.array_split(flat, max(1, len(flat) // 220))]
    return tuple(np.concatenate(values) for values in zip(*chunks))


class LatentModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 32),
                                     nn.GELU(), nn.Linear(32, 3))
        self.decoder = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 64),
                                     nn.GELU(), nn.Linear(64, width))
        self.velocity = nn.Linear(3, 2, bias=False)


def secant_slope(x, y, z, w):
    # Bin positions are constant across observations. Use the sqrt-masses only.
    a, b = x[..., 1::2], y[..., 1::2]
    size = (a.norm(dim=-1) + b.norm(dim=-1)) / 2
    distance = (a-b).norm(dim=-1) / size.clamp_min(SLOPE_EPS)
    return (z-w).norm(dim=-1) / (distance + SLOPE_EPS)


def latent_fit(X, drift, stocks):
    torch.manual_seed(491)
    model = LatentModel(X.shape[1])
    x = torch.as_tensor(X)
    scale = torch.as_tensor(drift[stocks:].std(axis=0)).clamp_min(.05)
    y = torch.as_tensor(drift) / scale
    eligible = np.arange(stocks, len(x))
    neighborhood = cKDTree(X[eligible, 1::2])
    near = torch.as_tensor(eligible[neighborhood.query(X[eligible, 1::2], k=2)[1][:, 1]])
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    for _ in range(24):
        for index in torch.randperm(len(eligible)).split(512):
            i = index + stocks
            j = near[index]
            z = model.encoder(x[i])
            prev = model.encoder(x[i - stocks])
            neighbor = model.encoder(x[j])
            v = z - prev
            vj = neighbor - model.encoder(x[j - stocks])
            reconstruction = nn.functional.mse_loss(model.decoder(z)[:, 1::2], x[i, 1::2])
            drift_loss = nn.functional.mse_loss(model.velocity(v), y[i])
            local_loss = nn.functional.mse_loss(model.velocity(v - vj), y[i] - y[j])
            local = secant_slope(x[i], x[j], z, neighbor)
            temporal = secant_slope(x[i], x[i - stocks], z, prev)
            ceiling = (local.sub(SLOPE_MAX).relu().square().mean() +
                       temporal.sub(SLOPE_MAX).relu().square().mean())
            # Only require movement when the envelope edges and histogram both move.
            active = (y[i].norm(dim=-1) > .5) & (
                (x[i, 1::2] - x[i - stocks, 1::2]).norm(dim=-1) > .01
            )
            floor = (SLOPE_MIN - temporal).relu().square().masked_fill(~active, 0).mean()
            loss = reconstruction + .025 * (drift_loss + local_loss) + .035 * ceiling + .12 * floor
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()

    def project(rows):
        with torch.inference_mode():
            return torch.cat([model.encoder(torch.as_tensor(part)) for part in np.array_split(
                rows, max(1, len(rows) // 1024))]).numpy()

    return model, project


def forecast_latent(bounds, issues, forecast, project):
    stocks = bounds.shape[1]
    initial = bounds[issues[:, None] + np.arange(1 - WINDOW, 1)]
    joined = np.concatenate((initial, forecast), axis=1)
    pieces = []
    for lead in LATENT_LEADS:
        path = joined[:, lead - 1:lead + WINDOW].transpose(0, 2, 1, 3).reshape(-1, WINDOW + 1, 2)
        features = np.concatenate([representations(chunk)[0] for chunk in np.array_split(path, 20)])
        pieces.append(project(features).reshape(len(issues), stocks, 3))
    return np.stack(pieces, axis=1)


def metrics(close, bounds, issues, predictions):
    rows = []
    for name, forecast in predictions.items():
        for lead in range(1, HORIZON + 1):
            available = issues + lead < len(close)
            actual_index = issues[available] + lead
            if not len(actual_index):
                continue
            band = forecast[available, lead - 1]
            spot = close[actual_index]
            scale = close[issues[available]]
            truth = bounds[actual_index]
            lower, upper = band.transpose(2, 0, 1)
            error = ((band - truth) / scale[..., None] * 100) ** 2
            interval = (upper - lower + 10 * (np.maximum(0, lower - spot) +
                                              np.maximum(0, spot - upper))) / scale * 100
            for i, ticker in enumerate(STOCKS):
                rows.append((name, ticker, lead, len(actual_index), float(error[:, i].mean()),
                             float(((lower[:, i] <= spot[:, i]) & (spot[:, i] <= upper[:, i])).mean()),
                             float(interval[:, i].mean())))
    return rows


def write_script(name, binding, value):
    (SITE / name).write_text(f"const {binding} = " + json.dumps(value, separators=(",", ":")) + ";\n",
                             encoding="utf-8")


def export_latent(bounds, close, train, test, issues, predictions):
    print("Building the locally smooth, drift-preserving latent space.", flush=True)
    stocks = close.shape[1]
    learned_x, drift = state_bank(bounds, np.arange(WINDOW, train))
    _, project = latent_fit(learned_x, drift, stocks)
    center = project(learned_x).mean(axis=0)
    latent_start = max(WINDOW, test - 91)
    observed_x, observed_drift = state_bank(bounds, np.arange(latent_start, len(close)))
    observed = project(observed_x) - center
    # Evaluate the regularizer on 2026 observations, in the same units as the plots.
    indices = np.arange(max(1, test - latent_start) * stocks, len(observed_x))
    x = torch.as_tensor(observed_x)
    z = torch.as_tensor(observed)
    test_x = observed_x[indices, 1::2]
    nearest = indices[cKDTree(test_x).query(test_x, k=2)[1][:, 1]]
    neighborhood = secant_slope(x[indices], x[nearest], z[indices], z[nearest]).numpy()
    temporal = secant_slope(x[indices], x[indices - stocks], z[indices], z[indices - stocks]).numpy()
    drift_scale = np.maximum(drift[stocks:].std(axis=0), .05)
    active = ((np.linalg.norm(observed_drift[indices] / drift_scale, axis=1) > .5) &
              (np.linalg.norm(observed_x[indices, 1::2] - observed_x[indices - stocks, 1::2], axis=1) > .01))
    diagnostics = {"localP95":float(np.quantile(neighborhood, .95)),
                   "temporalP95":float(np.quantile(temporal, .95)),
                   "activeMedian":float(np.median(temporal[active])),
                   "activeAboveFloor":float((temporal[active] >= SLOPE_MIN).mean())}
    latent_result = {
        "first": latent_start, "leads": LATENT_LEADS.tolist(), "diagnostics":diagnostics,
        "observed": observed.reshape(-1, stocks, 3).round(5).tolist(),
        "forecast": {name: (forecast_latent(bounds, issues, rows, project) - center).round(5).tolist()
                     for name, rows in predictions.items() if name != "Persistence"}
    }
    write_script("latent_data.js", "latentData", latent_result)


def main():
    torch.set_num_threads(2)
    SITE.mkdir(exist_ok=True)
    snapshot = read_snapshot()
    dates = np.array([row[0].isoformat() for row in next(iter(snapshot.values()))])
    close = np.array([[row[4] for row in rows] for rows in snapshot.values()]).T
    valid, train, test = (int(np.searchsorted(dates, value)) for value in
                          ("2024-07-01", "2025-01-01", "2026-01-01"))
    bounds = panel_envelopes(close, train)
    if sys.argv[1:] == ["--latent-only"]:
        text = (SITE / "cross_market_data.js").read_text(encoding="utf-8").strip()
        data = json.loads(text.removeprefix("const crossMarketData = ").removesuffix(";"))
        issues = np.asarray(data["issues"])
        predictions = {name: close[issues, None, :, None] * (1 + np.asarray(paths) / 100)
                       for name, paths in data["paths"].items()}
        export_latent(bounds, close, train, test, issues, predictions)
        return
    validation_bounds = panel_envelopes(close[:train], valid)
    np.testing.assert_allclose(bounds[:train], panel_envelopes(close[:train], train))
    validation = samples(validation_bounds, valid - 1, train)
    x, y = samples(validation_bounds, LOOKBACK - 1, valid)
    full_x, full_y = samples(bounds, LOOKBACK - 1, train)
    issues = np.arange(test - 1, len(close))
    forecast_history = history(bounds, issues)
    test_x = features(forecast_history)
    predictions = {}
    checkpoints = {}
    for name, cls in (("RNN", CrossRNN), ("Transformer", CrossTransformer)):
        epoch = fit_model(cls, x, y, validation, 12)
        _, forecast = fit_model(cls, full_x, full_y, None, epoch)
        predictions[name] = decode(forecast(test_x), *normalization(forecast_history))
        checkpoints[name] = epoch
        print(f"{name}: {epoch} epochs, cross-market forecasts complete", flush=True)
    predictions["Persistence"] = np.repeat(bounds[issues, None], HORIZON, axis=1)
    for rows in predictions.values():
        assert np.isfinite(rows).all() and np.all(rows[..., 0] < rows[..., 1])
    scores = metrics(close, bounds, issues, predictions)
    with (SITE / "holdout_metrics.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("model", "ticker", "lead", "observations", "edge_mse_percent_squared",
                         "close_coverage", "interval_score_percent"))
        writer.writerows(scores)
    project_data = {
        "tickers": list(STOCKS), "names": list(STOCKS.values()),
        "dates": dates.tolist(), "close": close.round(4).tolist(), "bands": bounds.round(4).tolist(),
        "issues": issues.tolist(), "trainEnd": str(dates[train - 1]), "checkpoints": checkpoints,
        "correlations": copula_dependence(close, train),
        "scores": [[*row[:4], *(round(x, 5) for x in row[4:])] for row in scores],
        "paths": {name: ((data / close[issues, None, :, None] - 1) * 100).round(4).tolist()
                  for name, data in predictions.items() if name != "Persistence"},
    }
    write_script("cross_market_data.js", "crossMarketData", project_data)
    export_latent(bounds, close, train, test, issues, predictions)
    # The rendered values are persisted in the gallery; weights are reproducible
    # from this script and the fixed training snapshot.
    print(f"Complete: {len(issues)} held-out issue dates and {len(STOCKS)} stocks.", flush=True)


if __name__ == "__main__":
    main()
