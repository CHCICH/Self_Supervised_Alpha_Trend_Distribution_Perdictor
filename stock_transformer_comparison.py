"""Compare a causal Time2Vec Transformer with the saved recurrent forecasts."""

import csv
from collections import defaultdict
import json

import numpy as np
import torch
from torch import nn

import stock_forecast_comparison as base
from stock_distributions import ROOT, STOCKS

OUTPUT = ROOT / "transformer_comparison"
NAME = "Transformer + Time2Vec"
MODELS = ("RNN", "LSTM", NAME)


class Time2Vec(nn.Module):
    """Learn one affine component and periodic components of position."""

    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(1, 12, width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, time):
        values = time[:, None] * self.weight + self.bias
        return torch.cat((values[:, :1], values[:, 1:].sin()), dim=-1)


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        width = base.HIDDEN
        self.time = Time2Vec(width)
        self.input = nn.Linear(len(base.TARGETS), width)
        self.encoder = nn.TransformerEncoderLayer(
            width, nhead=4, dim_feedforward=48, dropout=0.1, batch_first=True
        )
        self.output = nn.Linear(width, base.FORECAST * len(base.TARGETS))
        self.register_buffer("positions", torch.linspace(-1, 0, base.LOOKBACK))
        self.register_buffer(
            "causal_mask", torch.ones(base.LOOKBACK, base.LOOKBACK, dtype=torch.bool).triu(1)
        )

    def forward(self, history):
        embeddings = self.input(history) + self.time(self.positions)
        encoded = self.encoder(embeddings, src_mask=self.causal_mask, is_causal=True)
        return self.output(encoded[:, -1]).reshape(-1, base.FORECAST, len(base.TARGETS))


def write_gallery():
    data = {}
    with (OUTPUT / "block_predictions.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            ticker = row["ticker"]
            stock = data.setdefault(ticker, {"name": STOCKS[ticker], "blocks": {}})
            block = stock["blocks"].setdefault(row["block_sessions"], {})
            target = block.setdefault(row["target"], [])
            target.append([row["target_date"], row["issued_after_close"], int(row["lead_sessions"]),
                           *(float(row[key]) for key in ("actual", *MODELS))])
    with (OUTPUT / "test_mse.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["ticker"] != "ALL":
                continue
            group = data.setdefault("ALL", {})
            group.setdefault(row["block_sessions"], {}).setdefault(row["target"], {}).setdefault(
                row["lead_sessions"], {})[row["model"]] = float(row["mse_usd_per_share_squared"])
    (OUTPUT / "data.js").write_text("const forecasts = " + json.dumps(data, separators=(",", ":")) + ";\n",
                                    encoding="utf-8")


def main():
    torch.set_num_threads(1)
    dataset = torch.load(base.DATA.with_suffix(".pt"), map_location="cpu", weights_only=True)
    dates = np.asarray(dataset["dates"], dtype="datetime64[D]")
    fields = [dataset["features"].index(name) for name in base.TARGETS]
    val = dates.searchsorted(np.datetime64("2025-07-01"))
    split = dates.searchsorted(np.datetime64("2026-01-01"))
    assert tuple(dataset["tickers"]) == tuple(STOCKS) and dataset["observed"].all()
    OUTPUT.mkdir(exist_ok=True)
    selections = []
    predictions = {}
    for index, ticker in enumerate(STOCKS):
        values = dataset["values"][:, index, fields].numpy()
        seed = 490 + index
        epochs = base.neural_fit(values[:val], None, seed, max(base.CHECKPOINTS),
                                 validation_values=values[:split], model_factory=Transformer)
        predict = base.neural_fit(values[:split], None, seed, epochs, model_factory=Transformer)
        blocks = base.rolling_blocks(values, split, predict)
        predictions[ticker] = blocks, values[split:]
        selections.append((ticker, epochs))
        print(f"{ticker} completed, {epochs} epochs", flush=True)

    totals = defaultdict(lambda: [0, 0.0])
    index_by_day = {str(day): i for i, day in enumerate(dates[split:])}
    columns = ("ticker", "issued_after_close", "target_date", "block_sessions",
               "lead_sessions", "target", "actual", *MODELS)
    with (base.OUTPUT / "block_predictions.csv").open(encoding="utf-8-sig", newline="") as source, \
            (OUTPUT / "block_predictions.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, columns, extrasaction="ignore")
        writer.writeheader()
        for row in csv.DictReader(source):
            ticker, target = row["ticker"], row["target"]
            blocks, actual = predictions[ticker]
            day = row["target_date"]
            width, lead = int(row["block_sessions"]), int(row["lead_sessions"])
            i, j = index_by_day[day], base.TARGETS.index(target)
            assert lead == i % width + 1
            assert row["issued_after_close"] == str(dates[split + i - lead])
            assert np.isclose(float(row["actual"]), actual[i, j], rtol=1e-6)
            row[NAME] = float(blocks[width][i, j])
            writer.writerow(row)
            for model in MODELS:
                error = (float(row[model]) - float(row["actual"])) ** 2
                for group in (ticker, "ALL"):
                    for step in (0, lead):
                        result = totals[group, model, target, width, step]
                        result[0] += 1
                        result[1] += error

    with (OUTPUT / "test_mse.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("ticker", "model", "target", "block_sessions", "lead_sessions",
                         "observations", "mse_usd_per_share_squared"))
        for key, (count, total) in sorted(totals.items()):
            writer.writerow((*key, count, total / count))
    with (OUTPUT / "model_selection.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("ticker", "epochs"))
        writer.writerows(selections)
    write_gallery()


if __name__ == "__main__":
    main()
