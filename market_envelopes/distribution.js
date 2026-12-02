"use strict";

const mix = id => document.getElementById(id);
const mixChart = mix("distribution-chart");
const mixCtx = mixChart.getContext("2d");
const mixPercent = new Intl.NumberFormat("en-US", {style:"percent", maximumFractionDigits:2});
const mixNumber = new Intl.NumberFormat("en-US", {maximumFractionDigits:2});
const mixtureColors = ["#fa90a9", "#bf9fff"];
let distributionArea;

function drawDistribution({ticker, data, adjusted, end, epsilon, levels}) {
  const historical = mix("mixture-source").value === "historical";
  const horizon = Number(mix("mixture-horizon").value);
  const retention = Number(mix("mixture-retention").value);
  const df = Number(mix("mixture-df").value);
  const tailProbability = Number(mix("mixture-tail").value) / 100;
  const count = Number(mix("mixture-bins").value);
  const terminal = mix("mixture-leads").value === "terminal";
  const model = Number(mix("mixture-model").value);
  const paths = typeof forecastPaths === "undefined" ? null : forecastPaths[ticker];
  const close = data.prices[end];
  mix("mixture-date").textContent = data.dates[end] + " · Starting close " + currency.format(close);
  mix("mixture-model").disabled = historical;
  mix("mixture-retention").disabled = terminal;
  mix("latest-forecast").hidden = historical || !paths || end === paths.first + paths.paths.length - 1;
  const labels = {horizon:horizon + (horizon === 1 ? " session" : " sessions"),
    retention:mixPercent.format(retention), df, tail:mixPercent.format(tailProbability), bins:count};
  for (const [id, value] of Object.entries(labels)) {
    mix("mixture-" + id + "-value").value = value;
    mix("mixture-" + id).setAttribute("aria-valuetext", value);
  }

  const width = mixChart.clientWidth, height = mixChart.clientHeight;
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  mixChart.width = Math.round(width * ratio);
  mixChart.height = Math.round(height * ratio);
  mixCtx.scale(ratio, ratio);
  mix("mixture-tip").hidden = true;
  distributionArea = null;

  const direct = paths?.paths[end - paths.first]?.[model];
  if (!historical && !direct) {
    mix("distribution-summary").textContent = paths ?
      "Choose a forecast issue date from " + data.dates[paths.first] + " through " +
      data.dates[paths.first + paths.paths.length - 1] + " using the date slider." :
      "Forecast paths are unavailable.";
    return;
  }
  const available = historical ? Math.min(horizon, data.dates.length - end - 1) : horizon;
  if (!available || (terminal && available < horizon)) {
    mix("distribution-summary").textContent = "Move the date slider earlier to see the requested historical leads.";
    return;
  }
  const {tail, anchor, extent} = getStudent(df, tailProbability);
  const components = ["adaptive","bezier"].map((key, index) => {
    const pairs = Array.from({length:available}, (_, j) => {
      if (historical) return adjusted[key].band.map(edge => edge[end + j + 1]);
      // Forecast output remains as issued. Apply a width scenario around its center.
      const [low, high] = direct[j][1 - index];
      const center = (low + high) / 2;
      const change = data.delta * levels[custom.indexOf(key)] + epsilon - data.epsilon;
      const radius = Math.max(.01, epsilon, (high - low) / 2 + change);
      return [center - radius, center + radius];
    });
    return pathMixture(pairs, close, retention, anchor, terminal);
  });
  const all = components.flat();
  const lo = Math.min(0, ...all.map(item => item.location - extent * item.scale));
  const hi = Math.max(0, ...all.map(item => item.location + extent * item.scale));
  const edges = Array.from({length:count + 1}, (_, i) => lo + (hi - lo) * i / count);
  const masses = components.map(group => {
    const cdf = edges.map(edge => mixtureCDF(group, edge, tail));
    return cdf.slice(1).map((v, i) => Math.max(0, v - cdf[i]));
  });
  const max = Math.max(...masses.flat()) * 1.10;
  const left = 52, right = width - 13, top = 18, bottom = height - 44;
  const x = v => left + (right - left) * (v - lo) / (hi - lo);
  const y = v => bottom - (bottom - top) * v / max;
  const column = (right - left) / count;
  mixCtx.font = "11px Segoe UI, sans-serif";
  mixCtx.textBaseline = "middle";
  mixCtx.fillStyle = "#b5c0ce";
  for (let i = 0; i <= 4; i++) {
    const value = max * i / 4;
    mixCtx.strokeStyle = "#384659";
    mixCtx.beginPath();
    mixCtx.moveTo(left, y(value));
    mixCtx.lineTo(right, y(value));
    mixCtx.stroke();
    mixCtx.textAlign = "right";
    mixCtx.fillText(mixPercent.format(value), left - 5, y(value));
    const change = lo + (hi - lo) * i / 4;
    mixCtx.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center";
    mixCtx.fillText(mixNumber.format(change), x(change), bottom + 13);
  }
  for (const [series, bins] of masses.entries()) {
    mixCtx.fillStyle = mixtureColors[series];
    bins.forEach((mass, i) => {
      const bar = Math.max(.2, column * .45);
      mixCtx.fillRect(x(edges[i]) + (series ? bar : 0), y(mass), bar, bottom - y(mass));
    });
  }
  mixCtx.strokeStyle = "#f0f3f7";
  mixCtx.setLineDash([3, 4]);
  mixCtx.beginPath();
  mixCtx.moveTo(x(0), top);
  mixCtx.lineTo(x(0), bottom);
  mixCtx.stroke();
  mixCtx.setLineDash([]);
  mixCtx.textAlign = "center";
  mixCtx.fillStyle = "#b5c0ce";
  mixCtx.fillText("Change from starting close (USD per share)", (left + right) / 2, height - 8);
  const up = components.map(group => mixPercent.format(1 - mixtureCDF(group, 0, tail)));
  const scope = terminal ? "Lead " + horizon : available + " of " + horizon + " leads";
  mix("distribution-summary").textContent = scope + " · P(change > 0) · Adaptive " + up[0] + " · Bézier " + up[1];
  distributionArea = {left, right, edges, masses};
}

mixChart.addEventListener("pointermove", event => {
  if (!distributionArea) return;
  const {left, right, edges, masses} = distributionArea;
  const px = event.clientX - mixChart.getBoundingClientRect().left;
  const tip = mix("mixture-tip");
  if (px < left || px > right) { tip.hidden = true; return; }
  const i = Math.min(edges.length - 2, Math.floor((px - left) / (right - left) * (edges.length - 1)));
  tip.textContent = "$" + mixNumber.format(edges[i]) + " to $" + mixNumber.format(edges[i+1]) +
    " · Adaptive " + mixPercent.format(masses[0][i]) + " · Bézier " + mixPercent.format(masses[1][i]);
  tip.hidden = false;
  tip.style.left = Math.max(0, Math.min(px + 7, mixChart.clientWidth - tip.offsetWidth)) + "px";
});
mixChart.addEventListener("pointerleave", () => { mix("mixture-tip").hidden = true; });
