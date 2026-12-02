"use strict";

const intervalScoreCache = new Map();

function scoreIntervals(data, horizon, bandAt) {
  let inside = 0, below = 0, above = 0, width = 0, score = 0;
  const count = Math.min(data.paths.length, data.close.length - data.first - horizon);
  for (let day = 0; day < count; day++) {
    const [low, high] = bandAt(day);
    const realized = data.close[data.first + day + horizon];
    const spread = high - low;
    width += spread;
    score += spread;
    if (realized < low) {
      below++;
      score += 10 * (low - realized);
    } else if (realized > high) {
      above++;
      score += 10 * (realized - high);
    } else {
      inside++;
    }
  }
  return {count, inside, below, above, width:width / count, score:score / count};
}

function drawBenchmark(ticker, data, day, horizon, series) {
  const quantiles = intervalBaseline[ticker][horizon - 1];
  const baseline = {id:"baseline", label:"Historical price-change baseline"};
  const realizedIndex = data.first + day + horizon;
  const realized = data.close[realizedIndex];
  const lastIndex = Math.min(data.close.length - 1, data.first + data.paths.length - 1 + horizon);
  const count = lastIndex - data.first - horizon + 1;
  $("coverage-period").textContent = ticker + " · Lead " + horizon + " · " + count +
    " held-out closes · " + data.dates[data.first + horizon] + " to " + data.dates[lastIndex];
  $("coverage-realized").textContent = realized === undefined ? "Selected issue · Target close not observed in the snapshot" :
    "Selected issue · Realized close on " + data.dates[realizedIndex] + " · " + currency.format(realized);
  const rows = [baseline, ...series].map(method => {
    const bandAt = method === baseline
      ? i => quantiles.map(change => data.close[data.first + i] + change)
      : i => data.paths[i][method.predictor][horizon - 1][method.envelope];
    const key = ticker + ":" + horizon + ":" + method.id;
    if (!intervalScoreCache.has(key)) intervalScoreCache.set(key, scoreIntervals(data, horizon, bandAt));
    const result = intervalScoreCache.get(key);
    const [lo, hi] = bandAt(day);
    const verdict = realized === undefined ? "" : realized < lo ? "Below" : realized > hi ? "Above" : "Inside";
    const row = document.createElement("tr");
    const name = document.createElement("th");
    name.scope = "row";
    if (method !== baseline) name.append(methodMark(method));
    name.append(method.label);
    row.append(name);
    const rate = n => percent.format(n / result.count);
    const values = [rate(result.inside) + " (" + result.inside + "/" + result.count + ")",
      rate(result.below), rate(result.above), currency.format(result.width), currency.format(result.score),
      currency.format(lo) + " to " + currency.format(hi) + (verdict ? " · " + verdict : "")];
    values.forEach((value, i) => {
      const cell = document.createElement("td");
      cell.textContent = value;
      if (i === values.length - 1 && verdict) cell.className = verdict === "Inside" ? "coverage-hit" : "coverage-miss";
      row.append(cell);
    });
    return row;
  });
  $("coverage-rows").replaceChildren(...rows);
}
