"use strict";

const joint = id => document.getElementById(id);
const heatCanvas = joint("joint-heatmap"), jointCanvas = joint("joint-histogram");
const JOINT_SAMPLES = 2048;
const jointQuantileCache = new WeakMap();
let jointState, jointResult, heatArea;

function cholesky(matrix) {
  const result = matrix.map(row => row.map(() => 0));
  for (let i = 0; i < matrix.length; i++) {
    for (let j = 0; j <= i; j++) {
      let residual = matrix[i][j];
      for (let k = 0; k < j; k++) residual -= result[i][k] * result[j][k];
      if (i === j && !(residual > 0)) throw new Error("Dependence matrix is singular");
      result[i][j] = i === j ? Math.sqrt(residual) : residual / result[j][j];
    }
  }
  return result;
}

function normalCDF(z) {
  if (z === 0) return .5;
  const t = 1 / (1 + .2316419 * Math.abs(z));
  const tail = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI) * t *
    (.31938153 + t * (-.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return z < 0 ? tail : 1 - tail;
}

function normalQuantile(p) {
  let lo = -8, hi = 8;
  for (let i = 0; i < 28; i++) {
    const mid = (lo + hi) / 2;
    if (normalCDF(mid) < p) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

function mixtureQuantile(parts, p, student) {
  let low = -1, high = 2;
  while (mixtureCDF(parts, low, student.tail) > p) low *= 2;
  while (mixtureCDF(parts, high, student.tail) < p) high *= 2;
  for (let i = 0; i < 39; i++) {
    const mid = (low + high) / 2;
    if (mixtureCDF(parts, mid, student.tail) < p) low = mid;
    else high = mid;
  }
  return (low + high) / 2;
}

function jointQuantiles(position, student) {
  let known = jointQuantileCache.get(student);
  if (!known) {
    known = new Map();
    jointQuantileCache.set(student, known);
  }
  if (!known.has(position)) {
    const parts = boundaryLead(0, 1, 0, student, position);
    known.set(position, Array.from({length:81}, (_, i) => mixtureQuantile(parts, normalCDF((i - 40) / 8), student)));
  }
  return known.get(position);
}

function jointMarginal(data, day, lead, method, student) {
  const issue = data.first + day, close = data.close[issue];
  const trend = (close - data.close[issue - TREND_LOOKBACK]) / TREND_LOOKBACK;
  const [low, high] = data.paths[day][method.predictor][lead - 1][method.envelope];
  const width = Math.max(high - low, .00002);
  const position = Math.round(100 * Math.max(0, Math.min(1, (close + trend * lead - low) / width))) / 100;
  const parts = boundaryLead(0, 1, 0, student, position);
  return {close, low, width, parts, quantiles:jointQuantiles(position, student), student};
}

function scenarioPlan(state, method, condition) {
  const student = getStudent(state.degrees, .1);
  const conditional = condition !== null;
  return Array.from({length:state.horizon}, (_, i) => {
    const lead = i + 1;
    const correlation = marketDependence.horizons[i].copula;
    const ordered = state.order;
    const rows = ordered.map(a => ordered.map(b => correlation[a][b]));
    const marginals = ordered.map(j => jointMarginal(forecastPaths[marketDependence.tickers[j]], state.day, lead, method, student));
    const weight = state.retention ** i;
    if (!conditional) return {weight, marginals, factor:cholesky(rows), offset:null};

    // A shared lead is latent. Conditioning on the anchor also updates its lead weight.
    const first = marginals[0], value = (first.close * (1 + condition) - first.low) / first.width;
    const density = first.parts.reduce((total, c) => total + c.weight *
      student.density((value - c.location) / c.scale) / c.scale, 0) / first.width;
    const z = normalQuantile(mixtureCDF(first.parts, value, student.tail));
    const r = rows[0].slice(1);
    const covariance = rows.slice(1).map((row, j) => row.slice(1).map((x, k) => x - r[j] * r[k]));
    return {weight:weight * density, marginals, factor:cholesky(covariance), offset:r.map(x => x * z)};
  });
}

function simulateJoint(state, method, condition) {
  const plans = scenarioPlan(state, method, condition);
  const total = plans.reduce((sum, item) => sum + item.weight, 0);
  if (!(total > 0)) throw new Error("The selected move has negligible probability. Try a move closer to zero.");
  const sample = randomFrom([state.ticker, state.day, method.id, state.horizon].join(":"));
  const stocks = state.order.map(() => []);
  const portfolio = [];
  for (let k = 0; k < JOINT_SAMPLES; k++) {
    let pick = sample() * total;
    const plan = plans.find(item => item.weight > 0 && (pick -= item.weight) <= 0) || plans.filter(p => p.weight > 0).at(-1);
    const noise = plan.factor.map(() => Math.sqrt(-2 * Math.log(sample())) * Math.cos(2 * Math.PI * sample()));
    let sum = 0;
    for (const [i, margin] of plan.marginals.entries()) {
      let value;
      if (condition !== null && i === 0) {
        value = condition;
      } else {
        const j = condition === null ? i : i - 1;
        const z = plan.factor[j].reduce((acc, x, index) => acc + x * noise[index], plan.offset?.[j] ?? 0);
        const q = Math.max(0, Math.min(80, 40 + 8 * z));
        const start = Math.floor(q), end = Math.min(80, start + 1);
        const probability = Math.max(1e-15, Math.min(1 - 1e-15, normalCDF(z)));
        const standardized = Math.abs(z) > 5
          ? mixtureQuantile(margin.parts, probability, margin.student)
          : margin.quantiles[start] + (q - start) * (margin.quantiles[end] - margin.quantiles[start]);
        value = (margin.low + margin.width * standardized - margin.close) / margin.close;
      }
      stocks[i].push(value);
      sum += value;
    }
    portfolio.push(sum / stocks.length);
  }
  const summary = observations => {
    const sorted = observations.slice().sort((a, b) => a - b);
    const q = p => sorted[Math.round((sorted.length - 1) * p)];
    return {lo:q(.1), median:q(.5), hi:q(.9), up:observations.filter(x => x > 0).length / observations.length};
  };
  return {state, method, condition, portfolio, summary:summary(portfolio), stocks:stocks.map(summary)};
}

function updateJointControls(ticker, day, horizon, retention, degrees) {
  const key = [ticker, day, horizon, retention, degrees, ...added.keys()].join("|");
  if (jointState?.key === key) return;
  const center = marketDependence.tickers.indexOf(ticker), model = marketDependence.horizons[horizon - 1];
  const order = [center, ...marketDependence.tickers.map((_, i) => i).filter(i => i !== center)
    .sort((a, b) => Math.abs(model.pearson[center][b]) - Math.abs(model.pearson[center][a]))].slice(0, 20);
  const redraw = !jointState || jointState.ticker !== ticker || jointState.horizon !== horizon;
  jointState = {key, ticker, day, horizon, retention, degrees, order, model};
  const current = joint("joint-method").value;
  joint("joint-method").replaceChildren(...[...added.values()].map(item => new Option(item.label, item.id)));
  if (added.has(current)) joint("joint-method").value = current;
  joint("joint-run").disabled = !added.size;
  const date = forecastPaths[ticker].dates[forecastPaths[ticker].first + day];
  joint("joint-context").textContent = date + " · " + ticker + " anchor · " + horizon + "-session mixture";
  joint("correlation-context").textContent = horizon + "-session log returns · " +
    model.observations + " overlapping observations through 2024 · Ranked by absolute correlation with " + ticker;
  if (redraw) {
    const best = order[1], label = marketDependence.tickers[best];
    joint("correlation-selection").textContent = "Closest to " + ticker + " · " + label + " " + model.pearson[center][best].toFixed(2);
    drawHeatmap();
  }
  clearJointResult();
}

function drawHeatmap() {
  if (!jointState) return;
  const {ctx, width, height} = drawing(heatCanvas);
  const {order, model} = jointState;
  const tickers = marketDependence.tickers;
  const count = order.length, left = 43, top = 43;
  const cell = Math.min((width - left - 5) / count, (height - top - 22) / count);
  if (cell <= 0) return;
  heatArea = {left, top, cell, count};
  ctx.fillStyle = "#b5c0ce";
  ctx.textAlign = "right";
  for (const [i, index] of order.entries()) {
    ctx.fillText(tickers[index], left - 5, top + (i + .5) * cell);
    ctx.save();
    ctx.translate(left + (i + .5) * cell, top - 5);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "left";
    ctx.fillText(tickers[index], 0, 0);
    ctx.restore();
  }
  for (const [row, a] of order.entries()) {
    for (const [col, b] of order.entries()) {
      const r = model.pearson[a][b];
      const color = r < 0 ? [244, 143, 165] : [87, 220, 202];
      ctx.fillStyle = "rgba(" + color.join(",") + "," + (.07 + .85 * Math.abs(r)) + ")";
      ctx.fillRect(left + col * cell, top + row * cell, cell - .6, cell - .6);
    }
  }
  ctx.textAlign = "left";
  ctx.fillStyle = "#b5c0ce";
  ctx.fillText("Pink −1     Dark 0     Teal +1", left, top + cell * count + 13);
}

function clearJointResult() {
  jointResult = null;
  joint("joint-table").hidden = true;
  joint("joint-status").textContent = added.size ? "Run the joint forecast for this issue." : "Add a method above to run scenarios.";
  drawJointHistogram();
}

function drawJointHistogram() {
  if (!jointState) return;
  const {ctx, width, height} = drawing(jointCanvas);
  if (!jointResult || !width) return;
  const {portfolio, summary} = jointResult;
  const sorted = portfolio.slice().sort((a, b) => a - b), bins = 35;
  const low = Math.min(0, sorted[Math.floor(sorted.length * .01)]);
  const high = Math.max(0, sorted[Math.floor(sorted.length * .99)]);
  const span = Math.max(.00001, high - low);
  const counts = Array(bins).fill(0);
  for (const value of portfolio) {
    if (value < low || value > high) continue;
    counts[Math.min(bins - 1, Math.floor(bins * (value - low) / span))]++;
  }
  const left = 46, right = width - 12, top = 14, bottom = height - 28;
  const x = n => left + (right - left) * (n - low) / span;
  const maximum = Math.max(1, ...counts);
  const y = count => bottom - (bottom - top) * count / maximum;
  ctx.fillStyle = "#b5c0ce";
  ctx.textAlign = "right";
  for (let i = 0; i <= 4; i++) {
    const n = i / 4 * maximum;
    line(ctx, [[left,y(n)],[right,y(n)]], "#384659", 1);
    ctx.fillText(percent.format(n / portfolio.length), left - 5, y(n));
  }
  ctx.fillStyle = "#71e3d2";
  counts.forEach((count, i) => ctx.fillRect(x(low + span * i / bins), y(count),
    Math.max(.2, (right - left) / bins - 1), bottom - y(count)));
  line(ctx, [[x(summary.median),top],[x(summary.median),bottom]], "#f3e197", 1.5, [4,4]);
  ctx.fillStyle = "#b5c0ce";
  for (let i = 0; i <= 4; i++) {
    const value = low + span * i / 4;
    ctx.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center";
    ctx.fillText(percent.format(value), x(value), bottom + 13);
  }
}

function renderJointResult() {
  const {state, condition, summary, stocks, portfolio} = jointResult;
  const scenario = condition === null ? "Unconditional" : state.ticker + " fixed at " + percent.format(condition);
  joint("joint-status").textContent = scenario + " · " + portfolio.length.toLocaleString() +
    " scenarios · Portfolio median " + percent.format(summary.median) + " · 80% range " +
    percent.format(summary.lo) + " to " + percent.format(summary.hi);
  const rows = state.order.map((ticker, i) => {
    const tr = document.createElement("tr"), name = document.createElement("th");
    name.scope = "row";
    name.textContent = marketDependence.tickers[ticker];
    tr.append(name);
    const s = stocks[i];
    for (const value of [state.model.pearson[state.order[0]][ticker].toFixed(2), percent.format(s.median),
      percent.format(s.lo) + " to " + percent.format(s.hi), percent.format(s.up)]) {
      const td = document.createElement("td");
      td.textContent = value;
      tr.append(td);
    }
    return tr;
  });
  joint("joint-rows").replaceChildren(...rows);
  joint("joint-table").hidden = false;
  drawJointHistogram();
}

heatCanvas.addEventListener("pointermove", event => {
  if (!heatArea) return;
  const {left, top, cell, count} = heatArea;
  const rect = heatCanvas.getBoundingClientRect(), x = event.clientX - rect.left, y = event.clientY - rect.top;
  const row = Math.floor((y - top) / cell), col = Math.floor((x - left) / cell);
  const tooltip = joint("joint-heat-tip");
  if (row < 0 || row >= count || col < 0 || col >= count) { tooltip.hidden = true; return; }
  const a = jointState.order[row], b = jointState.order[col];
  tooltip.textContent = marketDependence.tickers[a] + " / " + marketDependence.tickers[b] + " · " +
    jointState.model.pearson[a][b].toFixed(2);
  tooltip.hidden = false;
  tooltip.style.left = Math.max(0, Math.min(x + 7, rect.width - tooltip.offsetWidth)) + "px";
});
heatCanvas.addEventListener("pointerleave", () => { joint("joint-heat-tip").hidden = true; });
joint("joint-method").addEventListener("change", clearJointResult);
joint("joint-conditional").addEventListener("change", () => {
  joint("joint-scenario-label").hidden = !joint("joint-conditional").checked;
  clearJointResult();
});
joint("joint-scenario").addEventListener("input", clearJointResult);
joint("joint-run").addEventListener("click", () => {
  const method = added.get(joint("joint-method").value);
  if (!method) return;
  const condition = joint("joint-conditional").checked ? setting("joint-scenario", 5) / 100 : null;
  const state = jointState;
  joint("joint-status").textContent = "Simulating joint scenarios…";
  joint("joint-run").disabled = true;
  setTimeout(() => {
    if (jointState !== state) return;
    try {
      jointResult = simulateJoint(state, method, condition);
      renderJointResult();
    } catch (error) {
      joint("joint-status").textContent = error.message;
    } finally {
      joint("joint-run").disabled = false;
    }
  }, 25);
});
new ResizeObserver(drawHeatmap).observe(heatCanvas);
new ResizeObserver(drawJointHistogram).observe(jointCanvas);
