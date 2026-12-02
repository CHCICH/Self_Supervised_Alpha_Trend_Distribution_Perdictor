"use strict";

const $ = id => document.getElementById(id);
const names = ["Actual", "RNN", "LSTM", "Transformer + Time2Vec"];
const colors = ["#f0f3f7", "#f6c06c", "#bf9fff", "#5ddbd1"];
const seriesDashes = [[], [5, 3], [2, 3], []];
const canvas = $("chart"), ctx = canvas.getContext("2d");
let chartArea;
for (const [ticker, item] of Object.entries(forecasts)) {
  if (ticker !== "ALL") $("stock").add(new Option(ticker + " · " + item.name, ticker));
}
$("stock").value = "AAPL";
for (const n of Object.keys(forecasts.AAPL.blocks)) {
  $("block").add(new Option(n + (n === "1" ? " session" : " sessions"), n));
}
$("block").value = "5";
for (let i = 0; i < names.length; i++) {
  const item = document.createElement("span");
  item.style.setProperty("--color", colors[i]);
  const swatch = document.createElement("i");
  swatch.className = "swatch";
  item.append(swatch, names[i]);
  $("legend").append(item);
}
const read = id => $(id).value;
const number = new Intl.NumberFormat("en-US", {maximumFractionDigits: 4, minimumFractionDigits: 2});

function drawLoss(losses) {
  const svg = $("loss-plot");
  const maximum = Math.max(0.0001, ...losses.flat());
  const x = index => losses.length === 1 ? 329 : 57 + 547 * index / (losses.length - 1);
  const y = value => 127 - 108 * value / maximum;
  svg.replaceChildren();
  function add(tag, attrs, text) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text) node.textContent = text;
    svg.append(node);
  }
  for (let tick = 0; tick <= 3; tick++) {
    const value = maximum * tick / 3, py = y(value);
    add("line", {x1:57, x2:604, y1:py, y2:py, stroke:"#303c4c"});
    add("text", {x:51, y:py + 4, fill:"#b5c0ce", "font-size":12, "text-anchor":"end"}, number.format(value));
  }
  const ticks = new Set([0, Math.round((losses.length - 1) / 2), losses.length - 1]);
  for (const index of ticks) {
    add("text", {x:x(index), y:149, fill:"#b5c0ce", "font-size":12,
      "text-anchor":losses.length === 1 ? "middle" : index === 0 ? "start" : index === losses.length - 1 ? "end" : "middle"},
      "Lead " + (index + 1));
  }
  names.slice(1).forEach((name, column) => {
    const color = colors[column + 1];
    if (losses.length === 1) {
      add("circle", {cx:x(0) + (column - 1) * 6, cy:y(losses[0][column]), r:3.5, fill:color});
      return;
    }
    add("polyline", {points:losses.map((row, index) => x(index) + "," + y(row[column])).join(" "),
      fill:"none", stroke:color, "stroke-width":2, "stroke-dasharray":seriesDashes[column + 1].join(" ")});
  });
}

function refresh() {
  const ticker = read("stock"), block = read("block"), target = read("target");
  const stock = forecasts[ticker], rows = stock.blocks[block][target];
  const scope = read("scope");
  $("chart-title").textContent = ticker + " · " + $("target").selectedOptions[0].text;
  $("loss-caption").textContent = (scope === "stock" ? ticker : "All 20 stocks") +
    " · " + block + "-session blocks · Full 2026 holdout · USD² per share²";
  const all = forecasts.ALL[block][target];
  const body = $("losses");
  body.replaceChildren();
  const perLead = [];
  for (let lead = 0; lead <= Number(block); lead++) {
    const included = lead === 0 ? rows : rows.filter(row => row[2] === lead);
    const mse = names.slice(1).map((name, i) => scope === "all" ? all[lead][name] :
      included.reduce((sum, row) => sum + (row[4 + i] - row[3]) ** 2, 0) / included.length);
    if (lead > 0) perLead.push(mse);
    const tr = document.createElement("tr"), label = document.createElement("th");
    label.scope = "row";
    label.textContent = lead === 0 ? "All leads" : "Lead " + lead;
    tr.append(label);
    for (const value of mse) {
      const td = document.createElement("td");
      td.textContent = number.format(value);
      if (value === Math.min(...mse)) td.className = "best";
      tr.append(td);
    }
    body.append(tr);
  }
  drawLoss(perLead);
  const period = read("period");
  draw(rows.filter(row => period === "all" || (period === "first" ? row[0] < "2026-05-01" :
    row[0] >= "2026-10-13")));
}

function draw(rows) {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  ctx.scale(ratio, ratio);
  const values = rows.flatMap(row => row.slice(3));
  const lo = Math.min(...values), hi = Math.max(...values);
  const pad = Math.max(.07 * (hi - lo), .01);
  const left = 56, right = width - 15, top = 13, bottom = height - 36;
  const x = i => left + (right - left) * i / (rows.length - 1);
  const y = v => bottom - (bottom - top) * (v - lo + pad) / (hi - lo + 2 * pad);
  chartArea = {rows, left, right};
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.fillStyle = "#b5c0ce";
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  ctx.strokeStyle = "#303c4c";
  for (let i = 0; i <= 5; i++) {
    const value = lo - pad + (hi - lo + 2 * pad) * i / 5;
    ctx.beginPath();
    ctx.moveTo(left, y(value));
    ctx.lineTo(right, y(value));
    ctx.stroke();
    ctx.fillText(value.toFixed(hi - lo >= 12 ? 0 : 2), left - 6, y(value));
  }
  const ticks = width < 500 ? 3 : 6;
  for (let i = 0; i <= ticks; i++) {
    const index = Math.round((rows.length - 1) * i / ticks);
    ctx.textAlign = i === 0 ? "left" : i === ticks ? "right" : "center";
    ctx.fillText(rows[index][0], x(index), bottom + 17);
  }
  if (Number(read("block")) > 1 && rows.length / Number(read("block")) <= 50) {
    for (const [i, row] of rows.entries()) {
      if (i === 0 || row[2] !== 1) continue;
      ctx.beginPath();
      ctx.moveTo(x(i), top);
      ctx.lineTo(x(i), bottom);
      ctx.stroke();
    }
  }
  for (const j of [1, 2, 3, 0]) {
    ctx.strokeStyle = colors[j];
    ctx.lineWidth = j === 0 || j === 3 ? 1.8 : 1.25;
    ctx.setLineDash(seriesDashes[j]);
    ctx.beginPath();
    for (const [i, row] of rows.entries()) ctx.lineTo(x(i), y(row[3 + j]));
    ctx.stroke();
  }
  ctx.setLineDash([]);
  $("tooltip").hidden = true;
}
canvas.addEventListener("pointermove", event => {
  if (!chartArea) return;
  const {rows, left, right} = chartArea;
  const px = event.clientX - canvas.getBoundingClientRect().left;
  const fraction = Math.max(0, Math.min(1, (px - left) / (right - left)));
  const row = rows[Math.round(fraction * (rows.length - 1))];
  const tooltip = $("tooltip");
  tooltip.textContent = row[0] + " · Issued " + row[1] + " · Lead " + row[2] +
    " · Actual $" + number.format(row[3]) + " · Transformer $" + number.format(row[6]);
  tooltip.style.whiteSpace = "normal";
  tooltip.hidden = false;
  tooltip.style.left = Math.max(0, Math.min(px + 10, canvas.clientWidth - tooltip.offsetWidth)) + "px";
});
canvas.addEventListener("pointerleave", () => { $("tooltip").hidden = true; });
for (const key of ["stock", "block", "target", "scope", "period"]) $(key).addEventListener("change", refresh);
new ResizeObserver(refresh).observe(canvas);
refresh();
