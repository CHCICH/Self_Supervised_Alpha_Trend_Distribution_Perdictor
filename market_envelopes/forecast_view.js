"use strict";

const $ = id => document.getElementById(id);
const envelopes = ["Rolling extrema + Bézier", "Adaptive + tanh", "Adaptive + sigmoid"];
const predictors = ["Linear regression", "RNN", "LSTM", "Persistence"];
const palette = ["#71e3d2", "#f499bd", "#f8c270", "#a3b3ff", "#b3dc84", "#fc9778", "#d4a7f8", "#7bc5f8", "#f0e88a"];
const stock = $("stock"), timeline = $("timeline");
const priceChart = $("price-chart"), histogram = $("distribution-chart");
const currency = new Intl.NumberFormat("en-US", {style:"currency", currency:"USD", maximumFractionDigits:2});
const percent = new Intl.NumberFormat("en-US", {style:"percent", maximumFractionDigits:1});
const number = new Intl.NumberFormat("en-US", {maximumFractionDigits:2});
const added = new Map();
const HISTORY = 63;
const TREND_LOOKBACK = 10;
let binCount = 96;
let timer = null, revision = 0, priceArea, histogramArea;

for (const [ticker, data] of Object.entries(forecastPaths)) {
  stock.add(new Option(ticker + " · " + data.name, ticker));
}
stock.value = "AAPL";

function addMethod(event) {
  event.preventDefault();
  const envelope = Number($("envelope").value), predictor = Number($("predictor").value);
  const id = envelope + ":" + predictor;
  const label = envelopes[envelope] + " · " + predictors[predictor];
  if (added.has(id)) {
    $("method-status").textContent = label + " is already added.";
    return;
  }
  const taken = new Set([...added.values()].map(method => method.color));
  added.set(id, {id, label, envelope, predictor, color:palette.find(color => !taken.has(color))});
  $("method-status").textContent = "";
  renderMethods();
}

function methodMark(method) {
  const mark = document.createElement("span");
  mark.className = "method-mark";
  mark.style.setProperty("--method", method.color);
  mark.setAttribute("aria-hidden", "true");
  return mark;
}

function renderMethods() {
  const rows = [...added.values()].map(method => {
    const li = document.createElement("li"), remove = document.createElement("button");
    li.className = "method-chip";
    remove.type = "button";
    remove.textContent = "×";
    remove.setAttribute("aria-label", "Remove " + method.label);
    remove.addEventListener("click", () => {
      added.delete(method.id);
      $("method-status").textContent = "";
      renderMethods();
    });
    li.append(methodMark(method), method.label, remove);
    return li;
  });
  $("methods").replaceChildren(...rows);
  $("methods").hidden = !rows.length;
  draw();
}

function setting(id, fallback) {
  const input = $(id);
  const value = input.value === "" ? fallback : Number(input.value);
  return Math.min(Number(input.max), Math.max(Number(input.min), value));
}

function randomFrom(seed) {
  let state = 2166136261;
  for (const char of seed) state = Math.imul(state ^ char.charCodeAt(0), 16777619);
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) | 0;
    return ((state >>> 0) + .5) / 4294967296;
  };
}

function sampledPath(leads, close, retention, student, stride, seed) {
  const random = randomFrom(seed);
  const points = [[0, close]];
  for (let start = 0; start < leads.length; start += stride) {
    const end = Math.min(start + stride, leads.length);
    const group = mixBoundaryLeads(leads.slice(start, end), retention);
    let selection = random();
    const component = group.find(item => (selection -= item.weight) <= 0) || group.at(-1);
    const probability = random();
    const z = Math.sign(probability - .5) * studentQuantile(student.tail, Math.min(probability, 1 - probability));
    points.push([end, close + component.location + component.scale * z]);
  }
  return points;
}

function drawing(canvas) {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const pixelRatio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * pixelRatio);
  canvas.height = Math.round(height * pixelRatio);
  const ctx = canvas.getContext("2d");
  ctx.scale(pixelRatio, pixelRatio);
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.textBaseline = "middle";
  return {ctx, width, height};
}

function line(ctx, points, color, width, dash = []) {
  if (!points.length) return;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(...points[0]);
  for (const point of points.slice(1)) ctx.lineTo(...point);
  ctx.stroke();
  ctx.setLineDash([]);
}

function draw() {
  const ticker = stock.value, data = forecastPaths[ticker];
  const day = Number(timeline.value), issue = data.first + day, close = data.close[issue];
  const averageChange = (close - data.close[issue - TREND_LOOKBACK]) / TREND_LOOKBACK;
  const horizon = Math.round(setting("horizon", 15)), stride = Math.round(setting("sample-step", 5));
  const degrees = Math.round(setting("degrees", 5));
  const retention = setting("retention", .9), student = getStudent(degrees, .1);
  const series = [...added.values()].map(method => {
    const path = data.paths[day][method.predictor].slice(0, horizon).map(lead => lead[method.envelope]);
    const leads = path.map(([lower, upper], i) =>
      boundaryLead(lower, upper, close, student, close + (i + 1) * averageChange));
    const components = mixBoundaryLeads(leads, retention);
    const trend = sampledPath(leads, close, retention, student, stride,
      [ticker, issue, method.id, revision].join(":"));
    const center = components.reduce((mean, c) => mean + c.weight * c.location, 0);
    return {...method, path, trend, components, center, centerLabel:degrees > 1 ? "Mean" : "Weighted center",
      up:1 - mixtureCDF(components, 0, student.tail)};
  });
  const low = -data.change_axis, high = data.change_axis;
  const step = (high - low) / binCount;
  const edges = Array.from({length:binCount + 1}, (_, i) => low + step * i);
  for (const method of series) {
    const cdf = edges.map(edge => mixtureCDF(method.components, edge, student.tail));
    method.masses = cdf.slice(1).map((probability, i) => Math.max(0, probability - cdf[i]));
    method.outside = Math.max(0, 1 - cdf.at(-1) + cdf[0]);
    method.density = Array.from({length:301}, (_, i) => {
      const value = low + (high - low) * i / 300;
      return [value, step * method.components.reduce((sum, c) =>
        sum + c.weight * student.density((value - c.location) / c.scale) / c.scale, 0)];
    });
  }
  $("issue-date").textContent = ticker + " · Issued after close on " + data.dates[issue] + " · " + currency.format(close);
  $("distribution-date").textContent = "Change from " + data.dates[issue] + " close · 10-session average move " +
    currency.format(averageChange) + "/session";
  timeline.setAttribute("aria-valuetext", data.dates[issue]);
  $("resample").disabled = !series.length;
  drawPrice(data, issue, close, horizon, edges, series);
  drawHistogram(edges, series);
  drawBenchmark(ticker, data, day, horizon, series);
  updateJointControls(ticker, day, horizon, retention, degrees);
}

function drawPrice(data, issue, close, horizon, edges, series) {
  const {ctx, width, height} = drawing(priceChart);
  const {left, top, right, bottom} = {left:58, top:22, right:width - 13, bottom:height - 35};
  const split = left + (right - left) * .69;
  const start = issue - HISTORY;
  const observed = data.close.slice(start, issue + 1);
  const shown = observed.concat(series.flatMap(method =>
    method.path.flat().concat(method.trend.map(point => point[1]))));
  for (const method of series) {
    method.masses.forEach((mass, i) => {
      if (mass >= .005) shown.push(close + edges[i], close + edges[i + 1]);
    });
  }
  const min = Math.min(...shown), max = Math.max(...shown), pad = Math.max(.05, (max - min) * .08);
  const y = v => top + (bottom - top) * (max + pad - v) / (max - min + 2 * pad);
  const priorX = i => left + (split - left) * (i - start) / HISTORY;
  const nextX = lead => split + (right - split) * lead / horizon;
  priceArea = {left, right, split, start, issue, horizon, series, data};
  $("price-tip").hidden = true;
  ctx.fillStyle = "#202c39";
  ctx.fillRect(split, top, right - split, bottom - top);
  ctx.textAlign = "right";
  ctx.fillStyle = "#b5c0ce";
  for (let i = 0; i <= 5; i++) {
    const value = min - pad + (max - min + 2 * pad) * i / 5;
    line(ctx, [[left,y(value)],[right,y(value)]], "#384659", 1);
    ctx.fillText(number.format(value), left - 6, y(value));
  }
  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, right - left, bottom - top);
  ctx.clip();
  const spread = Math.min(105, (split - left) * .31);
  for (const method of series) {
    ctx.fillStyle = method.color;
    ctx.globalAlpha = .16;
    method.masses.forEach((mass, i) => {
      const w = spread * Math.sqrt(mass);
      if (w < .2) return;
      const h = y(close + edges[i]) - y(close + edges[i + 1]);
      ctx.fillRect(split - w, y(close + edges[i + 1]), w, h);
    });
    ctx.globalAlpha = .8;
    const profile = method.masses.flatMap((mass, i) => {
      const x = split - spread * Math.sqrt(mass);
      return [[x, y(close + edges[i])], [x, y(close + edges[i + 1])]];
    });
    line(ctx, profile, method.color, 1.25);
    ctx.globalAlpha = 1;
    ctx.fillStyle = method.color;
    ctx.globalAlpha = .075;
    const upper = method.path.map((pair, i) => [nextX(i + 1), y(pair[1])]);
    const lower = method.path.map((pair, i) => [nextX(i + 1), y(pair[0])]);
    ctx.beginPath();
    [...upper, ...lower.slice().reverse()].forEach(point => ctx.lineTo(...point));
    ctx.closePath();
    ctx.fill();
    ctx.globalAlpha = 1;
    for (const edge of [upper, lower]) {
      line(ctx, edge.length === 1 ? [[edge[0][0] - 6, edge[0][1]], edge[0]] : edge, method.color, 1.5, [5,3]);
    }
    const trend = method.trend.map(([lead, value]) => [nextX(lead), y(value)]);
    line(ctx, trend, method.color, 2);
    for (const point of trend.slice(1)) {
      ctx.beginPath();
      ctx.arc(...point, 2.8, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  line(ctx, [[split,top],[split,bottom]], "#a1adbb", 1, [4,4]);
  line(ctx, observed.map((value, i) => [priorX(start + i), y(value)]), "#f2f5fa", 1.9);
  ctx.restore();
  ctx.fillStyle = "#b5c0ce";
  ctx.textAlign = "left";
  ctx.fillText(data.dates[start], left, bottom + 15);
  ctx.textAlign = "center";
  ctx.fillText("Issue date", split, bottom + 15);
  ctx.textAlign = "right";
  ctx.fillText("+" + horizon + (horizon === 1 ? " session" : " sessions"), right, bottom + 15);
  if (!series.length) {
    ctx.fillStyle = "#d4dbe4";
    ctx.textAlign = "right";
    ctx.fillText("Add a method to see forecasts", right, top + 15);
  }
}

function drawHistogram(edges, series) {
  const {ctx, width, height} = drawing(histogram);
  const {left, top, right, bottom} = {left:49, top:20, right:width - 13, bottom:height - 35};
  const low = edges[0], high = edges.at(-1);
  const x = value => left + (right - left) * (value - low) / (high - low);
  const y = p => bottom - (bottom - top) * Math.sqrt(p);
  histogramArea = {left, right, edges, series};
  $("mixture-tip").hidden = true;
  ctx.textAlign = "right";
  ctx.fillStyle = "#b5c0ce";
  const ticks = [0,.01,.05,.10,.25,.50,1];
  for (const tick of ticks) {
    line(ctx, [[left,y(tick)],[right,y(tick)]], "#384659", 1);
    ctx.fillText(percent.format(tick), left - 5, y(tick));
  }
  for (let i = 0; i <= 4; i++) {
    ctx.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center";
    const value = low + (high - low) * i / 4;
    ctx.fillText(number.format(value), x(value), bottom + 14);
  }
  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, right - left, bottom - top);
  ctx.clip();
  if (low <= 0 && high >= 0) line(ctx, [[x(0), top],[x(0), bottom]], "#b5c0ce", 1, [4,4]);
  for (const method of series) {
    ctx.fillStyle = method.color;
    ctx.globalAlpha = .18;
    method.masses.forEach((mass, i) => {
      ctx.fillRect(x(edges[i]), y(mass), Math.max(.2, x(edges[i + 1]) - x(edges[i]) - .6), bottom - y(mass));
    });
    ctx.globalAlpha = 1;
    line(ctx, method.density.map(([value, density]) => [x(value), y(density)]), method.color, 1.65);
    const meanX = x(method.center);
    line(ctx, [[meanX, top], [meanX, bottom]], method.color, 1, [2,5]);
    ctx.beginPath();
    ctx.arc(meanX, bottom - 4, 3, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.restore();
  $("histogram-scale").textContent = "Two boundary modes per lead · Fixed axes · Square-root probability scale";
  $("bin-count").value = binCount + " bins";
  $("fewer-bins").disabled = binCount <= 24;
  $("more-bins").disabled = binCount >= 192;
  const rows = series.map(method => {
    const item = document.createElement("li");
    const tail = method.outside >= .01 ? " · " + percent.format(method.outside) + " outside chart" : "";
    item.append(methodMark(method), method.label + " · " + percent.format(method.up) + " chance of rising · " +
      method.centerLabel + " " + currency.format(method.center) + tail);
    return item;
  });
  $("probabilities").replaceChildren(...rows);
}

function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "▶ Play";
  $("play").setAttribute("aria-pressed", "false");
}

function schedule() {
  clearInterval(timer);
  timer = setInterval(() => {
    timeline.value = Number(timeline.value) + 1;
    draw();
    if (timeline.value === timeline.max) stop();
  }, 1000 / Number($("playback-speed").value));
}

function setStock() {
  stop();
  timeline.max = forecastPaths[stock.value].paths.length - 1;
  timeline.value = timeline.max;
  draw();
}

$("add-form").addEventListener("submit", addMethod);
stock.addEventListener("change", setStock);
timeline.addEventListener("input", () => { stop(); draw(); });
$("play").addEventListener("click", () => {
  if (timer !== null) return stop();
  if (timeline.value === timeline.max) {
    timeline.value = Math.max(0, Number(timeline.max) - HISTORY);
    draw();
  }
  $("play").textContent = "Ⅱ Pause";
  $("play").setAttribute("aria-pressed", "true");
  schedule();
});
$("playback-speed").addEventListener("change", () => { if (timer !== null) schedule(); });
for (const id of ["horizon","retention","degrees","sample-step"]) {
  $(id).addEventListener("input", draw);
}
$("resample").addEventListener("click", () => { revision++; draw(); });
$("more-bins").addEventListener("click", () => { binCount = Math.min(192, binCount + 24); draw(); });
$("fewer-bins").addEventListener("click", () => { binCount = Math.max(24, binCount - 24); draw(); });
priceChart.addEventListener("click", event => {
  if (!priceArea) return;
  const {left, split, start, issue} = priceArea;
  const px = event.clientX - priceChart.getBoundingClientRect().left;
  if (px < left || px > split) return;
  const index = Math.round(start + (issue - start) * (px - left) / (split - left));
  stop();
  timeline.value = Math.max(0, index - forecastPaths[stock.value].first);
  draw();
});
priceChart.addEventListener("pointermove", event => {
  if (!priceArea) return;
  const {left, right, split, start, issue, horizon, series, data} = priceArea;
  const px = event.clientX - priceChart.getBoundingClientRect().left;
  const tip = $("price-tip");
  if (px < left || px > right || (px > split && !series.length)) {
    tip.hidden = true;
    return;
  }
  const rows = [];
  if (px <= split) {
    const i = Math.round(start + (issue - start) * (px - left) / (split - left));
    rows.push(data.dates[i] + " · Close " + currency.format(data.close[i]));
  } else {
    const lead = Math.max(1, Math.round(horizon * (px - split) / (right - split)));
    rows.push("Lead " + lead + " · 80% intervals");
    for (const method of series) {
      const [low, high] = method.path[lead - 1];
      rows.push(method.label + " · " + currency.format(low) + " to " + currency.format(high));
    }
  }
  tip.replaceChildren(...rows.map(text => {
    const row = document.createElement("div");
    row.textContent = text;
    return row;
  }));
  tip.hidden = false;
  tip.style.left = Math.max(0, Math.min(px + 6, priceChart.clientWidth - tip.offsetWidth)) + "px";
});
priceChart.addEventListener("pointerleave", () => { $("price-tip").hidden = true; });
histogram.addEventListener("pointermove", event => {
  if (!histogramArea) return;
  const {left, right, edges, series} = histogramArea;
  const px = event.clientX - histogram.getBoundingClientRect().left;
  const tip = $("mixture-tip");
  if (!series.length || px < left || px > right) { tip.hidden = true; return; }
  const count = edges.length - 1;
  const i = Math.min(count - 1, Math.floor(count * (px - left) / (right - left)));
  tip.replaceChildren(...[currency.format(edges[i]) + " to " + currency.format(edges[i + 1]),
    ...series.map(method => method.label + " · " + percent.format(method.masses[i]))].map(text => {
    const row = document.createElement("div");
    row.textContent = text;
    return row;
  }));
  tip.hidden = false;
  tip.style.left = Math.max(0, Math.min(px + 6, histogram.clientWidth - tip.offsetWidth)) + "px";
});
histogram.addEventListener("pointerleave", () => { $("mixture-tip").hidden = true; });
new ResizeObserver(draw).observe(priceChart);
new ResizeObserver(draw).observe(histogram);
setStock();
