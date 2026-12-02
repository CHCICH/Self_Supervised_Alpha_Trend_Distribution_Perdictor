"use strict";

const $ = id => document.getElementById(id);
const models = ["Linear regressive", "RNN", "LSTM", "Persistence"];
const colors = ["#f6c06c", "#bf9fff", "#5ddbd1", "#8c9eaf", "#f791aa"];
const active = new Set([0, 1, 2, 4]);
const canvas = $("chart"), ctx = canvas.getContext("2d");
const fmt = new Intl.NumberFormat("en-US", {maximumFractionDigits: 2});
const options = $("stock"), blockSelect = $("block");
let chartArea;

for (const [ticker, result] of Object.entries(results)) {
  options.add(new Option(ticker + " · " + result.name, ticker));
}
options.value = "AAPL";
for (const n of Object.keys(results.AAPL.blocks)) {
  blockSelect.add(new Option(n + (n === "1" ? " session" : " sessions"), n));
}
blockSelect.value = "5";
for (const [i, name] of [...models, "Reference envelope"].entries()) {
  const label = document.createElement("label"), toggle = document.createElement("input");
  const swatch = document.createElement("span");
  label.style.setProperty("--color", colors[i]);
  toggle.type = "checkbox";
  toggle.checked = active.has(i);
  swatch.className = "swatch";
  label.append(toggle, swatch, name);
  $("forecast-key").append(label);
  toggle.addEventListener("change", () => {
    if (toggle.checked) active.add(i);
    else active.delete(i);
    refresh();
  });
}

function scores(ticker, envelope, block, scoredThrough) {
  const pooled = $("scope").value === "all";
  const table = $("scores");
  $("lower-label").hidden = pooled;
  $("upper-label").hidden = pooled;
  $("mse-label").textContent = pooled ? "Normalized edge MSE" : "Mean edge MSE";
  const selection = metrics.filter(row => row[1] === envelope && row[3] === block &&
    (pooled || row[0] === ticker));
  const rows = models.map(model => {
    const group = selection.filter(row => row[2] === model);
    const mean = i => group.reduce((n, row) => n + row[i], 0) / group.length;
    return [model, mean(5), mean(6), mean(pooled ? 8 : 7), mean(9), mean(10)];
  });
  const min = Math.min(...rows.map(row => row[3]));
  table.replaceChildren();
  for (const [name, lower, upper, mse, coverage, width] of rows) {
    const tr = document.createElement("tr"), nameCell = document.createElement("th");
    nameCell.scope = "row";
    nameCell.textContent = name;
    tr.append(nameCell);
    if (mse === min) tr.className = "best";
    const values = pooled ? [mse, coverage, width] : [lower, upper, mse, coverage, width];
    values.forEach((value, index) => {
      const td = document.createElement("td");
      td.textContent = index === values.length - 2 ? fmt.format(value * 100) + "%" : fmt.format(value);
      tr.append(td);
    });
    table.append(tr);
  }
  $("score-caption").textContent = (pooled ? "All 20 stocks" : ticker + " · MSE in USD² per share²") +
    " · " + block + "-session blocks · Scored through " + scoredThrough + " · Width in USD per share";
}

function refresh() {
  const ticker = options.value, stock = results[ticker], envelope = $("envelope").value;
  const which = ["bezier", "adaptive", "sigmoid"].indexOf(envelope), block = Number(blockSelect.value);
  const view = $("view").value, last = stock.dates.length;
  const start = view === "last" ? last - 60 : 0, end = view === "first" ? 60 : last;
  const maturity = stock.actual.length;
  const predictions = stock.blocks[block];
  const values = stock.close.slice(start, end);
  for (let i = start; i < end; i++) {
    for (const model of active) {
      const pair = model === 4 ? stock.actual[i]?.[which] : predictions[i][model][which];
      if (pair) values.push(...pair);
    }
  }
  $("chart-title").textContent = ticker + " · " + stock.name;
  $("dates").textContent = stock.dates[start] + " to " + stock.dates[end - 1];
  scores(ticker, envelope, block, stock.dates[maturity - 1]);
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  ctx.scale(ratio, ratio);
  const low = Math.min(...values), high = Math.max(...values);
  const pad = Math.max(.06 * (high - low), .01);
  const left = 54, right = width - 15, top = 13, bottom = height - 35;
  const x = i => left + (right - left) * (i - start) / (end - start - 1);
  const y = value => bottom - (bottom - top) * (value - low + pad) / (high - low + 2 * pad);
  chartArea = {stock, block, start, end, left, right, which};
  if (end > maturity) {
    const marker = x(Math.max(start, maturity));
    ctx.fillStyle = "#273445";
    ctx.fillRect(marker, top, right - marker, bottom - top);
  }
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  ctx.fillStyle = "#b5c0ce";
  ctx.strokeStyle = "#384659";
  for (let i = 0; i <= 5; i++) {
    const value = low - pad + (high - low + 2 * pad) * i / 5;
    ctx.beginPath();
    ctx.moveTo(left, y(value));
    ctx.lineTo(right, y(value));
    ctx.stroke();
    ctx.fillText(fmt.format(value), left - 6, y(value));
  }
  const ticks = width < 500 ? 3 : 6;
  for (let i = 0; i <= ticks; i++) {
    const index = Math.round(start + (end - start - 1) * i / ticks);
    ctx.textAlign = i === 0 ? "left" : i === ticks ? "right" : "center";
    ctx.fillText(stock.dates[index], x(index), bottom + 16);
  }

  function trace(lastIndex, series) {
    ctx.beginPath();
    for (let i = start; i < lastIndex; i++) ctx.lineTo(x(i), y(series(i)));
    ctx.stroke();
  }
  if (active.has(4)) {
    const stop = Math.min(end, maturity);
    ctx.fillStyle = "#f791aa28";
    ctx.beginPath();
    for (let i = start; i < stop; i++) ctx.lineTo(x(i), y(stock.actual[i][which][1]));
    for (let i = stop - 1; i >= start; i--) ctx.lineTo(x(i), y(stock.actual[i][which][0]));
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = colors[4];
    for (const edge of [0, 1]) trace(stop, i => stock.actual[i][which][edge]);
  }
  for (const model of active) {
    if (model === 4) continue;
    ctx.strokeStyle = colors[model];
    ctx.lineWidth = model === 2 ? 1.7 : 1.3;
    ctx.setLineDash([[], [5, 3], [], [2, 3]][model]);
    for (const edge of [0, 1]) trace(end, i => predictions[i][model][which][edge]);
  }
  ctx.strokeStyle = "#f2f5fa";
  ctx.lineWidth = 1.4;
  ctx.setLineDash([]);
  trace(end, i => stock.close[i]);
  $("tooltip").hidden = true;
}

canvas.addEventListener("pointermove", event => {
  if (!chartArea) return;
  const {stock, start, end, left, right, block, which} = chartArea;
  const px = event.clientX - canvas.getBoundingClientRect().left;
  const portion = Math.max(0, Math.min(1, (px - left) / (right - left)));
  const i = Math.round(start + portion * (end - start - 1));
  const tooltip = $("tooltip");
  const lines = [stock.dates[i] + " · Lead " + (i % block + 1) + " · Close $" + fmt.format(stock.close[i])];
  const values = stock.blocks[block][i];
  for (const model of active) {
    const pair = model === 4 ? stock.actual[i]?.[which] : values[model][which];
    if (pair) lines.push((models[model] || "Reference") + " · $" + fmt.format(pair[0]) + " to $" + fmt.format(pair[1]));
  }
  tooltip.replaceChildren(...lines.map(text => {
    const div = document.createElement("div");
    div.textContent = text;
    return div;
  }));
  tooltip.hidden = false;
  tooltip.style.left = Math.max(0, Math.min(px + 10, canvas.clientWidth - tooltip.offsetWidth)) + "px";
});
canvas.addEventListener("pointerleave", () => { $("tooltip").hidden = true; });
for (const id of ["stock", "envelope", "block", "view", "scope"]) $(id).addEventListener("change", refresh);
new ResizeObserver(refresh).observe(canvas);
refresh();
