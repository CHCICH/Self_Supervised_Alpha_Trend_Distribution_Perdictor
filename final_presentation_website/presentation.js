"use strict";

const $ = id => document.getElementById(id);
const D = crossMarketData, L = latentData;
const slides = Array.from(document.querySelectorAll(".slide"));
const ticker = $("ticker"), issue = $("issue"), pair = $("pair");
const playbackSpeed = $("playback-speed");
const colors = ["#225ec7","#a34889","#067a71","#b95729","#6b4db3","#157baf","#987018","#7a4e35","#474ec6","#257e32"];
const darkColors = ["#87b7ff","#f391cd","#62d5c4","#fda676","#b99aff","#76ccff","#f6d26b","#dcb198","#a3a9ff","#a6dc8c"];
const darkChart = {
  "#e7f0ff":"#1f3351", "#5f6f89":"#b6c7df", "#d9e3f4":"#3f506a",
  "#2f8c90":"#69d8d3", "#2165ce":"#86b7ff", "#aabbd5":"#8da2c4",
  "#203755":"#f0f4fb", "#a85d16":"#ffca77", "#52627b":"#b6c7df",
  "#2a72d98f":"#71adffac", "#637995":"#98aeca", "#9d315e":"#ff9ec7",
  "#53627a":"#b6c7df", "#a6b7d4":"#657d9e", "#5a6d89":"#b6c7df",
};
const themeButton = $("theme");
let dark = false;
try { dark = localStorage.getItem("eece-presentation-theme") === "dark"; } catch {}
const chartColor = color => dark ? darkChart[color] ?? color : color;
function applyTheme() {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  themeButton.setAttribute("aria-pressed", String(dark));
  themeButton.textContent = dark ? "Light" : "Dark";
}
applyTheme();
themeButton.addEventListener("click", () => {
  dark = !dark;
  applyTheme();
  try { localStorage.setItem("eece-presentation-theme", dark ? "dark" : "light"); } catch {}
  requestRender();
});
const formatter = new Intl.NumberFormat("en-US",{maximumFractionDigits:2});
const usd = new Intl.NumberFormat("en-US",{style:"currency",currency:"USD",maximumFractionDigits:2});
const percent = new Intl.NumberFormat("en-US",{style:"percent",maximumFractionDigits:1});
const prices = [];
let slide = 0, playback = null, phase = 0, pending = false, pairAnchor = -1, heatRegions = [];
const rangeCache = new Map();
const scoreIndex = new Map(D.scores.map(row => [row.slice(0,3).join(":"),row]));
const palette = rank => (dark ? darkColors : colors)[rank % colors.length];
const historyPlot = new ProjectionView($("latent-history"), $("latent-history-tip"));
const forecastPlot = new ProjectionView($("latent-forecast"), $("latent-forecast-tip"));
const surfacePlot = new ProjectionView($("joint-surface"), $("joint-surface-tip"));

D.tickers.forEach((symbol, i) => {
  ticker.add(new Option(symbol + " · " + D.names[i], i));
  const button = document.createElement("button"), small = document.createElement("small"), canvas = document.createElement("canvas");
  button.className = "stock-card";
  button.type = "button";
  button.textContent = symbol;
  button.setAttribute("aria-pressed", "false");
  small.textContent = D.names[i];
  canvas.setAttribute("aria-label", symbol + " closing price and forecast band");
  button.append(small,canvas);
  button.addEventListener("click", () => { ticker.value = i; requestRender(); });
  $("market-grid").append(button);
  prices.push({button,canvas});
});
issue.max = D.issues.length - 1;
issue.value = Math.max(0, Number(issue.max) - 45);

function route() {
  const index = slides.findIndex(page => "#" + page.id === location.hash);
  slide = Math.max(0,index);
  slides.forEach((page,i) => { page.hidden = i !== slide; });
  const current = slides[slide];
  document.title = current.dataset.title + " · EECE 490";
  $("slide-number").textContent = (slide + 1) + " / " + slides.length;
  $("prev").disabled = slide === 0;
  $("next").disabled = slide === slides.length - 1;
  window.scrollTo(0,0);
  requestRender();
}

function navigate(offset) {
  const target = slides[slide + offset];
  if (target) location.hash = target.id;
}
$("prev").addEventListener("click", () => navigate(-1));
$("next").addEventListener("click", () => navigate(1));
window.addEventListener("hashchange", route);
document.addEventListener("keydown", event => {
  if (event.target !== document.body && event.target !== document.documentElement) return;
  if (event.key === "ArrowLeft") navigate(-1);
  if (event.key === "ArrowRight") navigate(1);
});
for (const id of ["ticker","horizon","retention","pair","all-latent","latent-view","projection"]) {
  $(id).addEventListener("input", requestRender);
}
issue.addEventListener("input", () => { stop(); requestRender(); });
window.addEventListener("resize", requestRender);

function stop() {
  if (playback !== null) cancelAnimationFrame(playback.frame);
  playback = null;
  phase = 0;
  $("play").textContent = "Play";
  $("play").setAttribute("aria-pressed","false");
}
function advance(now) {
  if (!playback) return;
  const elapsed = Math.max(0, now - playback.lastTime) / 1000;
  playback.lastTime = now;
  const position = Math.min(Number(issue.max), playback.position + elapsed * Number(playbackSpeed.value));
  playback.position = position;
  const index = Math.floor(position), changed = index !== Number(issue.value);
  phase = position - index;
  issue.value = index;
  const smooth = slides[slide].id === "latent" && now - playback.lastDraw >= 28;
  if (changed || smooth) {
    playback.lastDraw = now;
    requestRender();
  }
  if (position >= Number(issue.max)) { stop(); requestRender(); }
  else playback.frame = requestAnimationFrame(advance);
}
$("play").addEventListener("click", () => {
  if (playback !== null) { stop(); requestRender(); return; }
  if (issue.value === issue.max) issue.value = Math.max(0, Number(issue.max) - 49);
  $("play").textContent = "Pause";
  $("play").setAttribute("aria-pressed","true");
  playback = {position:Number(issue.value),lastTime:performance.now(),lastDraw:0};
  playback.frame = requestAnimationFrame(advance);
  requestRender();
});

function number(id, fallback) {
  const input = $(id), value = input.value ? Number(input.value) : fallback;
  return Math.min(Number(input.max),Math.max(Number(input.min),value));
}
function tickValue(value) { return formatter.format(value); }
function requestRender() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => { pending = false; render(); });
}
function state() {
  const index = Number(issue.value), market = Number(ticker.value), session = D.issues[index];
  const horizon = Math.round(number("horizon",15)), dependence = D.correlations[horizon-1];
  const ranks = D.tickers.map((_, i) => i).filter(i => i !== market);
  ranks.sort((a,b) => Math.abs(dependence.pearson[market][b]) - Math.abs(dependence.pearson[market][a]));
  return {index,market,session,horizon,dependence,order:[market,...ranks],
    model:"Transformer",retention:number("retention",.9),phase};
}
function render() {
  const s = state();
  $("issue-label").value = D.dates[s.session];
  issue.setAttribute("aria-valuetext", D.dates[s.session]);
  switch (slides[slide].id) {
    case "prior": {
      $("cover-title").textContent = D.tickers[s.market] + " · Adaptive tanh";
      $("box-parameters").textContent = "Starting half-width: " + D.boxScale +
        " × median daily move. Minimum clearance ε: " + percent.format(D.epsilonFraction) + " of that half-width.";
      drawPrices($("cover-chart"),s,s.market,false,true);
      break;
    }
    case "markets": drawMarkets(s); drawMetrics(s); break;
    case "latent": drawLatent(s); break;
    case "joint": drawJoint(s); drawMatrix(s); break;
  }
}

function canvasFrame(canvas) {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const pixel = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * pixel);
  canvas.height = Math.round(height * pixel);
  const ctx = canvas.getContext("2d");
  ctx.scale(pixel,pixel);
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.textBaseline = "middle";
  return {ctx,width,height};
}
function stroke(ctx, points, color, width, dash = []) {
  if (!points.length) return;
  ctx.strokeStyle = chartColor(color);
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(points[0][0],points[0][1]);
  for (const [x,y] of points.slice(1)) ctx.lineTo(x,y);
  ctx.stroke();
  ctx.setLineDash([]);
}
function region(ctx, upper, lower, color) {
  const points = [...upper,...lower.slice().reverse()];
  if (!points.length) return;
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(...points[0]);
  for (const p of points.slice(1)) ctx.lineTo(...p);
  ctx.closePath();
  ctx.fill();
}

function drawPrices(canvas, s, market, showFuture, detailed = false, mean = null) {
  const {ctx,width,height} = canvasFrame(canvas);
  if (!width || !height) return;
  const history = detailed ? 62 : 33;
  const start = Math.max(0,s.session-history);
  const close = D.close.slice(start,s.session+1).map(row => row[market]);
  const limits = D.bands.slice(start,s.session+1).map(row => row[market]);
  const predictions = showFuture ? D.paths[s.model][s.index].slice(0,s.horizon).map(row =>
    row[market].map(change => D.close[s.session][market] * (1 + change/100))) : [];
  const meanPrice = mean === null ? null : close.at(-1)*(1+mean/100);
  const all = close.concat(limits.flat(),predictions.flat(),meanPrice === null ? [] : [meanPrice]);
  const lo = Math.min(...all), hi = Math.max(...all), pad = Math.max(.04,(hi-lo)*.08);
  const left = detailed ? 51 : 4, right = width - 8, top = 11, bottom = height - (detailed ? 28 : 6);
  const split = showFuture ? left + (right-left)*.69 : right;
  const y = value => top + (bottom-top)*(hi+pad-value)/(hi-lo+2*pad);
  const x = index => left + (split-left)*index/(close.length-1);
  const future = lead => split + (right-split)*lead/s.horizon;
  if (showFuture) {
    ctx.fillStyle = chartColor("#e7f0ff");
    ctx.fillRect(split,top,right-split,bottom-top);
  }
  if (detailed) {
    ctx.textAlign = "right";
    ctx.fillStyle = chartColor("#5f6f89");
    for (let j = 0;j<=4;j++) {
      const v = lo-pad + (hi-lo+2*pad)*j/4;
      stroke(ctx,[[left,y(v)],[right,y(v)]],"#d9e3f4",1);
      ctx.fillText(tickValue(v),left-7,y(v));
    }
  }
  const edges = side => limits.map((row,i) => [x(i),y(row[side])]);
  region(ctx,edges(1),edges(0),"#66aaa92b");
  for (const side of [0,1]) stroke(ctx,edges(side),"#2f8c90",detailed ? 1.2 : .9);
  if (showFuture) {
    const edge = side => [[split,y(limits.at(-1)[side])],...predictions.map((row,i) => [future(i+1),y(row[side])])];
    region(ctx,edge(1),edge(0),"#3376e129");
    for (const side of [0,1]) stroke(ctx,edge(side),"#2165ce",detailed ? 1.5 : 1,[4,3]);
    stroke(ctx,[[split,top],[split,bottom]],"#aabbd5",1,[3,4]);
  }
  stroke(ctx,close.map((price,i) => [x(i),y(price)]),"#203755",detailed ? 2.05 : 1.35);
  if (meanPrice !== null) {
    stroke(ctx,[[split,y(close.at(-1))],[right,y(meanPrice)]],"#a85d16",2.1);
  }
  if (detailed) {
    ctx.fillStyle = chartColor("#52627b");
    ctx.textAlign = "left";
    ctx.fillText(D.dates[start],left,bottom+14);
    ctx.textAlign = "right";
    ctx.fillText(showFuture ? "+" + s.horizon + " sessions" : D.dates[s.session],right,bottom+14);
  }
}

function drawMatrix(s) {
  const {ctx,width,height} = canvasFrame($("matrix"));
  if (!width || !height) return;
  const left = 45, top = 37;
  const cell = Math.min((width-left-9)/20,(height-top-19)/20);
  heatRegions = [];
  ctx.textAlign = "right";
  ctx.fillStyle = chartColor("#52627b");
  ctx.font = "10px Segoe UI";
  for (const [i,a] of s.order.entries()) {
    ctx.fillText(D.tickers[a],left-4,top+(i+.5)*cell);
    ctx.save();
    ctx.translate(left+(i+.5)*cell,top-4);
    ctx.rotate(-Math.PI/2);
    ctx.textAlign = "left";
    ctx.fillText(D.tickers[a],0,0);
    ctx.restore();
  }
  for (const [i,a] of s.order.entries()) {
    for (const [j,b] of s.order.entries()) {
      const r = s.dependence.pearson[a][b];
      const x = left+j*cell,y = top+i*cell;
      ctx.fillStyle = r < 0 ? "rgba(204,60,113," + Math.abs(r) + ")" :
        "rgba(25,103,205," + Math.abs(r) + ")";
      ctx.fillRect(x,y,cell-.55,cell-.55);
      heatRegions.push({x,y,cell,label:D.tickers[a]+" / "+D.tickers[b]+" · "+r.toFixed(2)});
    }
  }
  $("matrix-context").textContent = s.horizon + "-session returns through " + D.trainEnd +
    " · Full fixed 20-stock cohort, ranked against " + D.tickers[s.market];
}
$("matrix").addEventListener("pointermove",event => {
  const rect = event.target.getBoundingClientRect(), x = event.clientX-rect.left,y = event.clientY-rect.top;
  const hit = heatRegions.find(c => x>=c.x && x<c.x+c.cell && y>=c.y && y<c.y+c.cell),tip=$("matrix-tip");
  tip.hidden = !hit;
  if (hit) tip.textContent = hit.label;
});
$("matrix").addEventListener("pointerleave",()=> { $("matrix-tip").hidden=true; });

function drawMetrics(s) {
  const symbol = D.tickers[s.market];
  const names = ["Persistence","Transformer"];
  $("metrics-caption").textContent = symbol + " · Lead " + s.horizon + " · 2026 holdout";
  $("metric-rows").replaceChildren(...names.map(name => {
    const score = scoreIndex.get([name,symbol,s.horizon].join(":"));
    const row = document.createElement("tr");
    for (const entry of [name,percent.format(score[5]),tickValue(score[4])+" pp²",tickValue(score[6])+" pp"]) {
      const cell = document.createElement("td"); cell.textContent = entry; row.append(cell);
    }
    return row;
  }));
}

function marginal(s, market) {
  const rows = D.paths[s.model][s.index].slice(0,s.horizon).map(row => row[market]);
  const close = D.close[s.session][market];
  const drift = 100*(close - D.close[s.session - 10][market])/close/10;
  const student = getStudent(5,.1);
  const leads = rows.map(([lo,hi], i) => boundaryLead(lo,hi,0,student,drift*(i+1)));
  return {leads, student, mixture:mixBoundaryLeads(leads,s.retention)};
}

function plotRange(market, horizon) {
  const key = market+":"+horizon;
  if (!rangeCache.has(key)) {
    const trainingEnd = D.dates.indexOf(D.trainEnd);
    const moves = [];
    for (let i=horizon;i<=trainingEnd;i++) moves.push(Math.abs(100*(D.close[i][market]/D.close[i-horizon][market]-1)));
    moves.sort((a,b)=>a-b);
    rangeCache.set(key,Math.max(1.2,1.05*moves[Math.floor(moves.length*.91)]));
  }
  return rangeCache.get(key);
}
function density(parts,value,student) {
  return parts.reduce((sum,c) => sum+c.weight*student.density((value-c.location)/c.scale)/c.scale,0);
}

function drawMarkets(s) {
  $("price-title").textContent = D.tickers[s.market] + " · " + D.names[s.market];
  const {mixture,student} = marginal(s,s.market);
  const mean = mixture.reduce((total,c)=>total+c.location*c.weight,0);
  const factor = (1+mean/100).toFixed(4);
  drawPrices($("detail-price"),s,s.market,true,true,mean);
  $("mean-direction").textContent = "Gold line · Mixture mean multiplier " + factor +
    " · " + (mean > 0 ? "up" : mean < 0 ? "down" : "flat");
  prices.forEach(({button,canvas},i) => {
    button.setAttribute("aria-pressed", i === s.market);
    drawPrices(canvas,s,i,true);
  });
  const {ctx,width,height} = canvasFrame($("marginal"));
  if (!width || !height) return;
  const range = plotRange(s.market,s.horizon), bins = 82;
  const values = Array.from({length:bins},(_,i) => range*(2*i/(bins-1)-1));
  const cdf = values.map(p => mixtureCDF(mixture,p,student.tail));
  const mass = cdf.slice(1).map((p,i)=>Math.max(0,p-cdf[i]));
  const ceiling = Math.max(.002,...mass)*1.15;
  const left = 44,right = width-13,top = 15,bottom = height-32;
  const x = p => left+(right-left)*(p+range)/(2*range);
  const y = p => bottom-(bottom-top)*p/ceiling;
  ctx.textAlign = "right"; ctx.fillStyle = chartColor("#52627b");
  for (let i=0;i<=4;i++) {
    const p = ceiling*i/4;
    stroke(ctx,[[left,y(p)],[right,y(p)]],"#d9e3f4",1);
    ctx.fillText(percent.format(p),left-6,y(p));
  }
  ctx.fillStyle = chartColor("#2a72d98f");
  mass.forEach((p,i)=>ctx.fillRect(x(values[i]),y(p),Math.max(.2,x(values[i+1])-x(values[i])-.55),bottom-y(p)));
  stroke(ctx,[[x(0),top],[x(0),bottom]],"#637995",1,[3,3]);
  if (Math.abs(mean)<range) stroke(ctx,[[x(mean),top],[x(mean),bottom]],"#9d315e",1.4,[5,3]);
  ctx.fillStyle = chartColor("#52627b");
  for (let i=0;i<=4;i++) {
    const p = range*(i/2-1);
    ctx.textAlign = i===0 ? "left" : i===4 ? "right" : "center";
    ctx.fillText(tickValue(p)+"%",x(p),bottom+14);
  }
  const up = 1-mixtureCDF(mixture,0,student.tail);
  $("marginal-summary").textContent = s.model+" · P(ΔS > 0) "+percent.format(up)+
    " · Mean "+tickValue(mean)+"% · Fixed horizontal scale for this stock and horizon";
}

function blendSegment(points, times, fraction) {
  const gap = times[2] - times[1], f2 = fraction * fraction, f3 = f2 * fraction;
  function tangent(a,b) { return a*b > 0 ? 2*a*b/(a+b) : 0; }
  return points[1].map((a,i) => {
    const b = points[2][i], d = (b-a)/gap;
    const left = tangent((a-points[0][i])/Math.max(.01,times[1]-times[0]),d);
    const right = tangent(d,(points[3][i]-b)/Math.max(.01,times[3]-times[2]));
    return (2*f3-3*f2+1)*a+(f3-2*f2+fraction)*gap*left+(-2*f3+3*f2)*b+(f3-f2)*gap*right;
  });
}

function sampleTrack(get, index, fraction) {
  if (!fraction) return get(index);
  return blendSegment([get(index-1),get(index),get(index+1),get(index+2)],[-1,0,1,2],fraction);
}

function detailPath(xyz, label) { return {xyz,label}; }

function observedTrack(s, stock, rank) {
  const get = day => L.observed[Math.min(L.observed.length-1,Math.max(0,day-L.first))][stock];
  const name = D.tickers[stock], points = [];
  for (let day=Math.max(L.first,s.session-37);day<s.session;day++) {
    points.push(detailPath(get(day),name+" · "+D.dates[day]));
    points.push(detailPath(sampleTrack(get,day,.5),name+" · between trading sessions"));
  }
  points.push(detailPath(get(s.session),name+" · "+D.dates[s.session]));
  if (s.phase) points.push(detailPath(sampleTrack(get,s.session,s.phase),name+" · between trading sessions"));
  const sample = s.phase > .035 ? [s.session,s.phase-.035] : [s.session-1,Math.min(.999,.965+s.phase)];
  return {points,tangentStart:sampleTrack(get,...sample),color:palette(rank),primary:stock===s.market,name};
}

function futureTrack(s, stock, rank, observed) {
  const name = D.tickers[stock], knots = [observed.points.at(-1).xyz], leads = [0];
  L.leads.forEach((lead,i) => {
    if (lead > s.horizon) return;
    const data = L.forecast[s.model];
    const get = issue => data[Math.max(0,Math.min(data.length-1,issue))][i][stock];
    knots.push(sampleTrack(get,s.index,s.phase));
    leads.push(lead);
  });
  const points = [detailPath(knots[0],name+" · issue")];
  for (let i=0;i<knots.length-1;i++) {
    const a = Math.max(0,i-1), d = Math.min(knots.length-1,i+2);
    const segment = [knots[a],knots[i],knots[i+1],knots[d]];
    const times = [leads[a],leads[i],leads[i+1],leads[d]];
    for (const fraction of [.25,.5,.75]) {
      const lead = leads[i]+fraction*(leads[i+1]-leads[i]);
      points.push(detailPath(blendSegment(segment,times,fraction),name+" · interpolated lead "+tickValue(lead)));
    }
    points.push(detailPath(knots[i+1],name+" · lead "+leads[i+1]+" · "+s.model));
  }
  return {points,color:palette(rank),primary:stock===s.market,name};
}

const projectionHits = [];
const latentSpan = (() => {
  let maximum = .12;
  const sets = [L.observed,...Object.values(L.forecast).flat()];
  for (const rows of sets) for (const row of rows) for (const point of row) {
    maximum = Math.max(maximum, Math.abs(point[0]), Math.abs(point[1]), Math.abs(point[2]));
  }
  return maximum*1.05;
})();

function drawProjection(items, dimensions, span) {
  const canvas = $("latent-projection"), {ctx,width,height} = canvasFrame(canvas);
  if (!width || !height) return;
  projectionHits.length = 0;
  const scale = .4*Math.min(width,height)/span;
  const [a,b] = dimensions;
  const project = xyz => [width/2+xyz[a]*scale,height/2-xyz[b]*scale];
  ctx.fillStyle = chartColor("#53627a");
  ctx.textAlign = "left";
  stroke(ctx,[[25,height/2],[width-22,height/2]],"#a6b7d4",1);
  stroke(ctx,[[width/2,21],[width/2,height-24]],"#a6b7d4",1);
  ctx.fillText("Latent "+(a+1),width-60,height/2-11);
  ctx.fillText("Latent "+(b+1),width/2+9,20);
  const ordered = items.slice().sort((a,b)=>Number(a.primary)-Number(b.primary));
  for (const item of ordered) {
    const points = item.points.map(p=>project(p.xyz));
    stroke(ctx,points,item.color,item.primary ? 2.25 : 1.25,item.dashed ? [4,4] : []);
    if (item.hover !== false) points.forEach((p,i)=>projectionHits.push({p,label:item.points[i].label}));
    if (points.length > 1 && item.arrow !== false) {
      const [x,y]=points.at(-1), [a,b]=item.tangentStart ? project(item.tangentStart) : points.at(-2);
      const length=Math.hypot(x-a,y-b);
      if (length>.25) {
        const u=(x-a)/length,v=(y-b)/length,d=item.primary ? 9 : 6;
        ctx.fillStyle=item.color;
        ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x-d*u+d*.45*v,y-d*v-d*.45*u);
        ctx.lineTo(x-d*u-d*.45*v,y-d*v+d*.45*u);ctx.closePath();ctx.fill();
      }
    }
    if (points.length && item.primary) {
      const [x,y]=points.at(-1);
      ctx.fillStyle=item.color;ctx.beginPath();ctx.arc(x,y,3.6,0,2*Math.PI);ctx.fill();
      ctx.fillText(item.name,x+7,y-8);
    }
  }
}

$("latent-projection").addEventListener("pointermove",event=>{
  const rect=event.target.getBoundingClientRect(),x=event.clientX-rect.left,y=event.clientY-rect.top;
  let point=null, distance=13;
  for (const hit of projectionHits) {
    const d=Math.hypot(hit.p[0]-x,hit.p[1]-y);
    if (d<distance) { distance=d;point=hit; }
  }
  const tip=$("latent-projection-tip");
  tip.hidden=!point;
  if (point) tip.textContent=point.label;
});
$("latent-projection").addEventListener("pointerleave",()=> { $("latent-projection-tip").hidden=true; });

function drawLatent(s) {
  const picks = $("all-latent").checked ? s.order : s.order.slice(0,4);
  const actual = picks.map((stock,rank) => observedTrack(s,stock,rank));
  const showForecast = $("latent-view").value === "forecast";
  $("history-frame").hidden = showForecast;
  $("forecast-frame").hidden = !showForecast;
  let items = actual;
  if (showForecast) {
    const context = actual.map(item=>({...item,color:"#a9b8cc",primary:false,dashed:true,arrow:false,hover:false}));
    items = context.concat(picks.map((stock,rank)=>futureTrack(s,stock,rank,actual[rank])));
  }
  (showForecast ? forecastPlot : historyPlot).frame(items,["Latent 1","Latent 2","Latent 3"],{span:latentSpan});
  drawProjection(items,$("projection").value.split(",").map(Number),latentSpan);
  $("latent-forecast-caption").textContent = (showForecast ? s.model+" forecasts" : "Observed envelopes")+" · "+D.dates[s.session];
}


function normalQuantile(p) {
  const limited = Math.max(1e-8,Math.min(1-1e-8,p));
  const w = -Math.log((1-limited)*limited), z = w<5 ? w-2.5 : Math.sqrt(w)-3;
  const terms = w<5 ? [2.81022636e-8,3.43273939e-7,-3.5233877e-6,-4.39150654e-6,
    .00021858087,-.00125372503,-.00417768164,.246640727,1.50140941] :
    [-.000200214257,.000100950558,.00134934322,-.00367342844,.00573950773,
      -.0076224613,.00943887047,1.00167406,2.83297682];
  return Math.SQRT2 * (2*limited-1) * terms.reduce((v,c)=>v*z+c,0);
}
function copulaValue(a,b,rho) {
  const variance = 1-rho*rho;
  return Math.exp((2*rho*a*b-rho*rho*(a*a+b*b))/(2*variance))/Math.sqrt(variance);
}

function drawJoint(s) {
  if (pairAnchor !== s.market || pair.options.length !== 19 || pair.dataset.horizon !== String(s.horizon)) {
    const previous = pairAnchor === s.market && pair.dataset.manual ? pair.value : null;
    pair.replaceChildren(...s.order.slice(1).map(i=>new Option(D.tickers[i]+" · "+D.names[i],i)));
    if (previous !== null) pair.value = previous;
    else delete pair.dataset.manual;
    pairAnchor = s.market;
    pair.dataset.horizon = s.horizon;
  }
  const other = Number(pair.value), a = marginal(s,s.market), b = marginal(s,other);
  const ra = plotRange(s.market,s.horizon), rb = plotRange(other,s.horizon), count = 45;
  const axis = radius => Array.from({length:count},(_,i)=>radius*(2*i/(count-1)-1));
  const xa=axis(ra), xb=axis(rb);
  const sample = (leads,axis,student) => leads.map(parts => axis.map(value =>
    [density(parts,value,student),normalQuantile(mixtureCDF(parts,value,student.tail))]));
  const fa=sample(a.leads,xa,a.student),fb=sample(b.leads,xb,b.student);
  const weights = Array.from({length:s.horizon},(_,i)=>s.retention**i);
  const norm = weights.reduce((a,b)=>a+b,0);
  const grid = xa.map((x,i)=>xb.map((y,j)=>{
    let value=0;
    for(let h=0;h<s.horizon;h++) {
      const rho=D.correlations[h].copula[s.market][other];
      const [dx,u]=fa[h][i],[dy,v]=fb[h][j];
      value+=weights[h]/norm*dx*dy*copulaValue(u,v,rho);
    }
    return {p:[x/ra,y/rb,value],label:D.tickers[s.market]+" "+tickValue(x)+"% · "+
      D.tickers[other]+" "+tickValue(y)+"% · density "+value.toPrecision(3)};
  }));
  const peak=Math.max(1e-8,...grid.flatMap(row=>row.map(cell=>cell.p[2])));
  for(const row of grid)for(const cell of row)cell.p[2]/=peak;
  $("pair-title").textContent=D.tickers[s.market]+" × "+D.tickers[other];
  $("pair-summary").textContent=D.dates[s.session]+" · "+s.model+" · Training return correlation "+
    s.dependence.pearson[s.market][other].toFixed(2)+" at lead "+s.horizon;
  surfacePlot.frame(grid,[D.tickers[s.market]+" Δ (%)",D.tickers[other]+" Δ (%)","Density"],{surface:true,span:1});
}
pair.addEventListener("change",()=> { pair.dataset.manual="true";requestRender(); });
route();
