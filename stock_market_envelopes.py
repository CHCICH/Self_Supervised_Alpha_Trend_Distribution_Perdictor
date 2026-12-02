"""Build the historical closing-price envelope gallery from the aligned snapshot."""

import json

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
from scipy.signal import savgol_filter

from stock_distributions import ROOT, STOCKS, read_snapshot

SITE = ROOT / "market_envelopes"
THRESHOLD_FACTORS = (0.5, 1, 2, 3, 4)
DEFAULT_EPSILON = .10


def reset_band(prices, initial_delta, threshold, epsilon=0):
    clearance = epsilon + max(1e-9, epsilon * 1e-9)
    initial_delta = max(initial_delta, 2 * clearance + .01)
    center, delta = prices[0], initial_delta
    lower, upper, resets = [], [], []
    last_crossing = 0.0
    for i, price in enumerate(prices):
        previous = prices[max(0, i - 1)]
        direction = 1 if price >= previous else -1
        while direction * (price - center) >= delta - clearance:
            crossing_price = center + direction * (delta - clearance)
            crossing = i - 1 + (crossing_price - previous) / (price - previous)
            rate = delta / max(1, crossing - last_crossing)
            previous_delta = delta
            if rate > threshold:
                delta = min(initial_delta * 5, max(delta * 1.35, rate))
            else:
                delta = max(initial_delta, delta * 0.90)
            center, last_crossing = crossing_price, crossing
            resets.append([float(crossing), float(rate), float(previous_delta), float(delta),
                           "breach", float(center)])
        if i - last_crossing >= 5 and delta > initial_delta:
            smaller = max(initial_delta, delta * 0.97)
            if abs(price - center) + clearance < smaller:
                delta = smaller
        assert delta - abs(price - center) >= epsilon
        lower.append(center - delta)
        upper.append(center + delta)
    return np.array([lower, upper]), resets


def tanh_smooth(band):
    # The discrete derivative of a tanh step blends adjacent plateaus.
    edges = np.arange(-8.5, 9.0)
    weights = np.diff(np.tanh(edges / 2))
    weights /= weights.sum()
    return np.array([np.convolve(np.pad(curve, 8, mode="edge"), weights, mode="valid")
                     for curve in band])


def sigmoid_smooth(band):
    # A broader logistic transition than the existing tanh kernel.
    edges = np.arange(-9.5, 10)
    weights = np.diff(1 / (1 + np.exp(-edges / 2.5)))
    weights /= weights.sum()
    return np.array([np.convolve(np.pad(curve, 9, mode="edge"), weights, mode="valid")
                     for curve in band])


def contain(prices, band, margin):
    # Bound both inner control ordinates relative to the straight price segment.
    # Sharing a derivative at each knot keeps the displayed curves C1.
    previous = np.r_[prices[0], prices[:-1]]
    following = np.r_[prices[1:], prices[-1]]
    left = (2 * prices + previous) / 3
    right = (2 * prices + following) / 3
    midpoint = (left + right) / 2
    curves, slopes = [], []
    for direction, candidate in zip((-1, 1), band):
        # Work in signed coordinates so both sides have the same constraints.
        knots = np.maximum(direction * candidate, np.maximum(direction * prices,
                                                             direction * midpoint) + margin)
        preferred = np.gradient(knots)
        minimum_slope = 3 * (direction * right + margin - knots)
        maximum_slope = 3 * (knots - direction * left - margin)
        derivative = np.clip(preferred, minimum_slope, maximum_slope)
        assert np.all(knots > direction * prices)
        assert np.all(knots[:-1] + derivative[:-1] / 3 > direction * right[:-1])
        assert np.all(knots[1:] - derivative[1:] / 3 > direction * left[1:])
        curves.append(direction * knots)
        slopes.append(direction * derivative)
    return np.array(curves), np.array(slopes)


def adaptive(prices, training_size, delta, scale, margin):
    training = prices[:training_size]
    best = None
    for factor in THRESHOLD_FACTORS:
        raw, _ = reset_band(training, delta, factor * scale, DEFAULT_EPSILON * delta)
        band, _ = contain(training, tanh_smooth(raw), margin)
        width = np.mean(band[1] - band[0]) / scale
        roughness = np.mean(np.abs(np.diff(band, n=2, axis=1))) / scale
        score = width + 5 * roughness
        if best is None or score < best[0]:
            best = score, factor
    threshold = best[1] * scale
    return threshold, *reset_band(prices, delta, threshold, DEFAULT_EPSILON * delta)


def standard_channels(prices, high, low):
    # Trailing 20-session windows, with an expanding warm-up.
    windows = [slice(max(0, i - 19), i + 1) for i in range(len(prices))]
    average = np.array([prices[window].mean() for window in windows])
    deviation = np.array([prices[window].std() for window in windows])
    donchian = np.array([[low[window].min() for window in windows],
                         [high[window].max() for window in windows]])
    previous = np.r_[prices[0], prices[:-1]]
    true_range = np.maximum.reduce([high - low, abs(high - previous), abs(low - previous)])
    ema, atr = np.empty_like(prices), np.empty_like(prices)
    ema[0], atr[0] = prices[0], true_range[0]
    for i in range(1, len(prices)):
        ema[i] = ema[i - 1] + (prices[i] - ema[i - 1]) * (2 / 21)
        atr[i] = atr[i - 1] + (true_range[i] - atr[i - 1]) / min(i + 1, 20)
    offsets = np.array([[-2], [2]])
    return {"bollinger": average + offsets * deviation,
            "keltner": ema + offsets * atr, "donchian": donchian}


def stocks_data():
    for ticker, rows in read_snapshot().items():
        prices = np.asarray([row[4] for row in rows])
        dates = [row[0].isoformat() for row in rows]
        training_size = sum(day < "2026-01-01" for day in dates)
        scale = max(0.01, float(np.median(np.abs(np.diff(prices[:training_size])))))
        delta = 2 * scale
        margin = max(0.01, 0.10 * delta)
        offset = prices + np.array([[-delta], [delta]])
        threshold, reset, events = adaptive(prices, training_size, delta, scale, margin)
        extrema = np.array([minimum_filter1d(prices, size=21, mode="nearest") - delta,
                            maximum_filter1d(prices, size=21, mode="nearest") + delta])
        raw_and_smooth = {
            "gaussian": (offset, gaussian_filter1d(offset, sigma=5, axis=1, mode="nearest")),
            "savgol": (offset, savgol_filter(offset, window_length=21, polyorder=2, axis=1)),
            "bezier": (extrema, extrema),
            "adaptive": (reset, tanh_smooth(reset)),
        }
        high, low = np.asarray([(row[2], row[3]) for row in rows]).T
        raw_and_smooth.update({key: (channel, channel)
                               for key, channel in standard_channels(prices, high, low).items()})
        methods = {}
        for key, (raw, smooth) in raw_and_smooth.items():
            fitted, slopes = contain(prices, smooth, margin)
            methods[key] = {"raw": raw.tolist(), "smooth": smooth.tolist(), "band": fitted.tolist(),
                            "slopes": slopes.tolist(),
                            "width": float(np.mean(fitted[1] - fitted[0]))}
        yield ticker, {"name": STOCKS[ticker], "dates": dates, "prices": prices.tolist(),
                       "delta": delta, "margin": margin, "threshold": threshold,
                       "epsilon": DEFAULT_EPSILON * delta,
                       "resets": events, "methods": methods}


def main():
    SITE.mkdir(exist_ok=True)
    stocks = dict(stocks_data())
    (SITE / "data.js").write_text("const stocks = " + json.dumps(stocks, separators=(",", ":")) + ";\n",
                                  encoding="utf-8")
    print(f"{len(stocks)} stocks, {len(next(iter(stocks.values()))['dates'])} sessions per stock")


if __name__ == "__main__":
    main()
