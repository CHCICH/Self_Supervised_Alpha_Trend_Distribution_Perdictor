"use strict";

const methods = {
  gaussian: ["Gaussian offset", "#5ddbd1"],
  savgol: ["Local polynomial", "#f6c06c"],
  bezier: ["Rolling extrema + Bézier", "#bf9fff"],
  adaptive: ["Adaptive reset + tanh", "#fa90a9"],
  bollinger: ["Bollinger", "#91cf7a"],
  keltner: ["Keltner", "#7db8ff"],
  donchian: ["Donchian", "#e9e483"]
};
const $ = id => document.getElementById(id);
const select = $("stock"), timeline = $("timeline"), canvas = $("chart");
const ctx = canvas.getContext("2d");
const active = new Set(["adaptive", "bezier"]);
const custom = ["adaptive", "bezier"];
const currency = new Intl.NumberFormat("en-US", {style:"currency", currency:"USD"});
let timer = null, chartArea = null;

for (const [ticker, stock] of Object.entries(stocks)) {
  select.add(new Option(ticker + " · " + stock.name, ticker));
}
select.value = "AAPL";
for (const [key, [name, color]] of Object.entries(methods)) {
  const label = document.createElement("label");
  label.style.setProperty("--color", color);
  const check = document.createElement("input");
  check.type = "checkbox";
  check.checked = active.has(key);
  check.addEventListener("change", () => {
    if (check.checked) active.add(key);
    else active.delete(key);
    draw();
  });
  const swatch = document.createElement("span");
  swatch.className = "swatch";
  label.append(check, swatch, name);
  $("methods").append(label);
}

function drawCurve(values, first, end, x, y, interpolation, slopes) {
  ctx.moveTo(x(first), y(values[first]));
  for (let i = first + 1; i <= end; i++) {
    const a = x(i - 1), b = x(i), c = y(values[i - 1]), d = y(values[i]);
    if (interpolation === "bezier") {
      const controlA = slopes ? y(values[i - 1] + slopes[i - 1] / 3) : c;
      const controlB = slopes ? y(values[i] - slopes[i] / 3) : d;
      ctx.bezierCurveTo(a + (b - a) / 3, controlA, b - (b - a) / 3, controlB, b, d);
    } else {
      ctx.lineTo(b, d);
    }
  }
}

function resetAdaptive(prices, initial, threshold, epsilon = 0) {
  const clearance = epsilon + Math.max(1e-9, epsilon * 1e-9);
  initial = Math.max(initial, 2 * clearance + .01);
  let center = prices[0], delta = initial, lastCrossing = 0;
  const raw = [[], []], events = [];
  for (const [i, price] of prices.entries()) {
    const previous = prices[Math.max(0, i - 1)];
    const direction = price >= previous ? 1 : -1;
    while (direction * (price - center) >= delta - clearance) {
      const crossingPrice = center + direction * (delta - clearance);
      const time = i - 1 + (crossingPrice - previous) / (price - previous);
      const rate = delta / Math.max(1, time - lastCrossing);
      const previousDelta = delta;
      delta = rate > threshold ? Math.min(initial * 5, Math.max(delta * 1.35, rate))
        : Math.max(initial, delta * .90);
      center = crossingPrice;
      lastCrossing = time;
      events.push([time, rate, previousDelta, delta, "breach", center]);
    }
    if (i - lastCrossing >= 5 && delta > initial) {
      const smaller = Math.max(initial, delta * .97);
      if (Math.abs(price - center) + clearance < smaller) delta = smaller;
    }
    raw[0].push(center - delta);
    raw[1].push(center + delta);
  }
  const weights = Array.from({length:17}, (_, i) =>
    Math.tanh((i - 7.5) / 2) - Math.tanh((i - 8.5) / 2));
  const sum = weights.reduce((a, b) => a + b, 0);
  const smooth = raw.map(curve => curve.map((_, i) => weights.reduce((total, weight, j) =>
    total + weight * curve[Math.min(curve.length - 1, Math.max(0, i + j - 8))], 0) / sum));
  return {raw, smooth, events};
}

function drawResetEdge(curve, side, events, first, end, x, y) {
  const direction = 2 * side - 1;
  let value = curve[first];
  let next = events.findIndex(event => event[0] > first);
  if (next < 0) next = events.length;
  ctx.moveTo(x(first), y(value));
  for (let i = first + 1; i <= end; i++) {
    for (; next < events.length && events[next][0] <= i; next++) {
      const [time, , , delta, , center] = events[next];
      ctx.lineTo(x(time), y(value));
      value = center + direction * delta;
      ctx.lineTo(x(time), y(value));
    }
    ctx.lineTo(x(i), y(value));
    value = curve[i];
    ctx.lineTo(x(i), y(value));
  }
}

function paddedMethod(data, key, padding, epsilon = data.epsilon, threshold = data.threshold) {
  const original = data.methods[key];
  if (!padding && epsilon === data.epsilon && threshold === data.threshold) {
    return key === "adaptive" ? {...original, events:data.resets} : original;
  }
  const shift = pair => pair.map((values, side) => values.map(value => value + (2 * side - 1) * padding));
  const {raw, smooth, events} = key === "adaptive"
    ? resetAdaptive(data.prices, data.delta + padding, threshold, epsilon)
    : {raw:shift(original.raw), smooth:shift(original.smooth)};
  const price = data.prices;
  const left = price.map((p, i) => (2 * p + price[Math.max(0, i - 1)]) / 3);
  const right = price.map((p, i) => (2 * p + price[Math.min(price.length - 1, i + 1)]) / 3);
  const band = [], slopes = [];
  const margin = Math.max(data.margin, epsilon);
  smooth.forEach((curve, side) => {
    const direction = 2 * side - 1;
    const knots = curve.map((value, i) => Math.max(direction * value,
      Math.max(direction * price[i], direction * (left[i] + right[i]) / 2) + margin));
    const derivative = knots.map((value, i) => {
      const before = Math.max(0, i - 1), after = Math.min(knots.length - 1, i + 1);
      const preferred = (knots[after] - knots[before]) / (after - before);
      const min = 3 * (direction * right[i] + margin - value);
      const max = 3 * (value - direction * left[i] - margin);
      return direction * Math.min(max, Math.max(min, preferred));
    });
    band.push(knots.map(value => direction * value));
    slopes.push(derivative);
  });
  return {raw, smooth, band, slopes, events};
}

let cachedStock, cachedPadding, adjusted;
function draw() {
  const ticker = select.value, data = stocks[ticker], stage = $("stage").value;
  const showRaw = $("overlay").checked && stage !== "raw";
  $("overlay").disabled = stage === "raw";
  const levels = custom.map(key => Number($(key + "-padding").value) / 100);
  const epsilon = data.delta * Number($("epsilon").value) / 100;
  const threshold = data.threshold * Number($("reset-threshold").value) / 100;
  const tuning = [...levels, epsilon, threshold].join();
  if (cachedStock !== ticker || cachedPadding !== tuning) {
    adjusted = {...data.methods};
    custom.forEach((key, i) => {
      const offset = data.delta * levels[i];
      adjusted[key] = paddedMethod(data, key, offset, epsilon, threshold);
      const label = (offset === 0 ? "" : offset < 0 ? "−" : "+") + currency.format(Math.abs(offset));
      $(key + "-tolerance").value = label;
      $(key + "-padding").setAttribute("aria-valuetext", label + " per edge");
    });
    cachedStock = ticker;
    cachedPadding = tuning;
  }
  $("epsilon-value").value = currency.format(epsilon);
  $("reset-threshold-value").value = currency.format(threshold) + "/session";
  const end = Number(timeline.value);
  const shown = $("span").value === "all" ? data.dates.length : Number($("span").value);
  const first = Math.max(0, end - shown + 1);
  const bounds = data.prices.slice(first, end + 1);
  for (const key of active) {
    if (showRaw) {
      for (const curve of adjusted[key].raw) bounds.push(...curve.slice(first, end + 1));
    }
    if (key === "adaptive" && (stage === "raw" || showRaw)) {
      for (const [time, , , delta, , center] of adjusted.adaptive.events) {
        if (time > first && time <= end) bounds.push(center - delta, center + delta);
      }
    }
    for (const [side, curve] of adjusted[key][stage].entries()) {
      bounds.push(...curve.slice(first, end + 1));
      if (stage !== "band") continue;
      const slopes = adjusted[key].slopes[side];
      for (let i = first; i < end; i++) {
        bounds.push(curve[i] + slopes[i] / 3, curve[i + 1] - slopes[i + 1] / 3);
      }
    }
  }
  let min = Infinity, max = -Infinity;
  for (const value of bounds) {
    min = Math.min(min, value);
    max = Math.max(max, value);
  }
  const padding = Math.max((max - min) * .08, .02);
  const lo = min - padding, hi = max + padding;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const pixelRatio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * pixelRatio);
  canvas.height = Math.round(height * pixelRatio);
  ctx.scale(pixelRatio, pixelRatio);
  const left = 55, right = width - 14, top = 12, bottom = height - 37;
  const x = i => left + (right - left) * (i - first) / Math.max(1, end - first);
  const y = price => bottom - (bottom - top) * (price - lo) / (hi - lo);
  chartArea = {first, end, left, right, data};
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#b5c0ce";
  for (let tick = 0; tick <= 5; tick++) {
    const value = lo + tick * (hi - lo) / 5;
    const py = y(value);
    ctx.strokeStyle = "#303c4c";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(left, py);
    ctx.lineTo(right, py);
    ctx.stroke();
    ctx.fillText(value.toFixed(hi - lo >= 12 ? 0 : 2), left - 7, py);
  }
  const ticks = Math.min(end - first, width < 500 ? 3 : 6);
  for (let tick = 0; tick <= ticks; tick++) {
    const index = Math.round(first + (end - first) * tick / Math.max(1, ticks));
    ctx.textAlign = tick === 0 ? "left" : tick === ticks ? "right" : "center";
    ctx.fillText(data.dates[index], x(index), bottom + 17);
  }
  for (const key of active) {
    ctx.strokeStyle = methods[key][1];
    if (showRaw) {
      ctx.setLineDash([4, 3]);
      ctx.globalAlpha = .6;
      ctx.lineWidth = 1;
      for (const [side, curve] of adjusted[key].raw.entries()) {
        ctx.beginPath();
        if (key === "adaptive") drawResetEdge(curve, side, adjusted.adaptive.events, first, end, x, y);
        else drawCurve(curve, first, end, x, y, "linear");
        ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }
    ctx.lineWidth = 1.45;
    const style = stage === "band" || (key === "bezier" && stage === "smooth") ? "bezier" : "linear";
    for (const [side, curve] of adjusted[key][stage].entries()) {
      ctx.beginPath();
      if (key === "adaptive" && stage === "raw") {
        drawResetEdge(curve, side, adjusted.adaptive.events, first, end, x, y);
      } else {
        drawCurve(curve, first, end, x, y, style, stage === "band" ? adjusted[key].slopes[side] : null);
      }
      ctx.stroke();
    }
  }
  ctx.strokeStyle = "#f2f5fa";
  ctx.fillStyle = "#f2f5fa";
  ctx.lineWidth = 1.7;
  ctx.beginPath();
  if (first === end) {
    ctx.arc(x(end), y(data.prices[end]), 3, 0, 2 * Math.PI);
    ctx.fill();
  } else {
    drawCurve(data.prices, first, end, x, y, "linear");
    ctx.stroke();
  }
  if (active.has("adaptive") && stage === "raw") {
    ctx.fillStyle = methods.adaptive[1];
    for (const [index, , , , , price] of adjusted.adaptive.events) {
      if (index < first || index > end) continue;
      ctx.beginPath();
      ctx.arc(x(index), y(price), 2.4, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  $("chart-title").textContent = ticker + " · " + data.name;
  $("dates").textContent = data.dates[first] + " to " + data.dates[end];
  $("day").value = data.dates[end];
  timeline.setAttribute("aria-valuetext", data.dates[end]);
  const widths = [...active].map(key => {
    const [lower, upper] = adjusted[key][stage];
    const width = upper.slice(first, end + 1).reduce((sum, value, index) =>
      sum + value - lower[first + index], 0) / (end - first + 1);
    return methods[key][0] + " " + currency.format(width);
  });
  const calibration = "Base δ " + currency.format(data.delta) + " · Reset threshold " +
    currency.format(threshold) + "/session";
  $("details").textContent = widths.length
    ? calibration + " · Mean visible band width — " + widths.join(" · ") : calibration;
  $("tooltip").hidden = true;
  drawDistribution({ticker, data, adjusted, end, epsilon, levels});
}

const playbackSpeed = $("playback-speed");
let startFromVisibleWindow = false;

function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "▶ Play";
  $("play").setAttribute("aria-pressed", "false");
}

function setStock() {
  stop();
  timeline.max = stocks[select.value].dates.length - 1;
  const paths = typeof forecastPaths === "undefined" ? null : forecastPaths[select.value];
  timeline.value = paths ? paths.first + paths.paths.length - 1 : timeline.max;
  startFromVisibleWindow = true;
  draw();
}

function schedulePlayback() {
  clearInterval(timer);
  timer = setInterval(() => {
    const next = Math.min(Number(timeline.max), Number(timeline.value) + 1);
    timeline.value = next;
    draw();
    if (timeline.value === timeline.max) stop();
  }, 1000 / Number(playbackSpeed.value));
}

$("play").addEventListener("click", () => {
  if (timer !== null) return stop();
  if (startFromVisibleWindow || timeline.value === timeline.max) {
    const span = $("span").value;
    timeline.value = span === "all" ? 0 : Math.max(0, Number(timeline.value) - Number(span) + 1);
  }
  startFromVisibleWindow = false;
  $("play").textContent = "Ⅱ Pause";
  $("play").setAttribute("aria-pressed", "true");
  draw();
  schedulePlayback();
});
playbackSpeed.addEventListener("change", () => {
  if (timer !== null) schedulePlayback();
});
select.addEventListener("change", setStock);
$("span").addEventListener("change", draw);
$("stage").addEventListener("change", draw);
$("overlay").addEventListener("change", draw);
for (const key of custom) $(key + "-padding").addEventListener("input", draw);
for (const id of ["epsilon", "reset-threshold"]) $(id).addEventListener("input", draw);
for (const id of ["source", "model", "leads"]) $("mixture-" + id).addEventListener("change", draw);
for (const id of ["horizon", "retention", "df", "tail", "bins"]) $("mixture-" + id).addEventListener("input", draw);
$("latest-forecast").addEventListener("click", setStock);
timeline.addEventListener("input", () => {
  stop();
  startFromVisibleWindow = false;
  draw();
});
canvas.addEventListener("click", event => {
  if (!chartArea) return;
  const {first, end, left, right} = chartArea;
  const px = event.clientX - canvas.getBoundingClientRect().left;
  if (px < left || px > right) return;
  stop();
  startFromVisibleWindow = false;
  timeline.value = Math.round(first + (end - first) * (px - left) / (right - left));
  draw();
});
canvas.addEventListener("pointermove", event => {
  if (!chartArea) return;
  const {first, end, left, right, data} = chartArea;
  const px = event.clientX - canvas.getBoundingClientRect().left;
  const ratio = Math.max(0, Math.min(1, (px - left) / (right - left)));
  const index = Math.round(first + ratio * (end - first));
  const tip = $("tooltip");
  tip.textContent = data.dates[index] + " · " + currency.format(data.prices[index]);
  const position = first + ratio * (end - first);
  const reset = ($("stage").value === "raw" || $("overlay").checked) && active.has("adaptive")
    ? adjusted.adaptive.events.find(event =>
      Math.abs(event[0] - position) <= Math.min(.5, 5 * (end - first) / (right - left))) : null;
  if (reset) {
    tip.textContent += " · Reset rate " + currency.format(reset[1]) + "/session · δ " +
      currency.format(reset[2]) + " → " + currency.format(reset[3]);
  }
  tip.style.whiteSpace = "normal";
  tip.hidden = false;
  tip.style.left = Math.max(0, Math.min(px + 10, canvas.clientWidth - tip.offsetWidth)) + "px";
});
canvas.addEventListener("pointerleave", () => { $("tooltip").hidden = true; });
new ResizeObserver(draw).observe(canvas);
setStock();
