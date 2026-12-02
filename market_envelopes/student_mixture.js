"use strict";

let studentKey, studentQuantiles;

// The regularized beta function gives exact bin probabilities up to numerical
// tolerance, even for heavy-tailed components or narrow scales.
function logGamma(z) {
  const coefficients = [676.5203681218851, -1259.1392167224028, 771.3234287776531,
    -176.6150291621406, 12.507343278686905, -.13857109526572012,
    9.984369578019572e-6, 1.5056327351493116e-7];
  z -= 1;
  let sum = .9999999999998099;
  coefficients.forEach((value, i) => { sum += value / (z + i + 1); });
  const t = z + 7.5;
  return .5 * Math.log(2 * Math.PI) + (z + .5) * Math.log(t) - t + Math.log(sum);
}

function betaFraction(a, b, x) {
  const avoidZero = v => Math.abs(v) < 1e-30 ? 1e-30 : v;
  let c = 1, d = 1 / avoidZero(1 - (a + b) * x / (a + 1)), result = d;
  for (let m = 1; m <= 150; m++) {
    let step = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m));
    d = 1 / avoidZero(1 + step * d);
    c = avoidZero(1 + step / c);
    result *= d * c;
    step = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1));
    d = 1 / avoidZero(1 + step * d);
    c = avoidZero(1 + step / c);
    const update = d * c;
    result *= update;
    if (Math.abs(update - 1) < 1e-12) break;
  }
  return result;
}

function studentTail(df) {
  const a = df / 2, b = .5;
  const logBeta = logGamma(a) + logGamma(b) - logGamma(a + b);
  return absoluteX => {
    if (absoluteX === 0) return .5;
    const x = df / (df + absoluteX ** 2);
    if (x === 0) return 0;
    if (x === 1) return .5;
    const factor = Math.exp(a * Math.log(x) + b * Math.log1p(-x) - logBeta);
    return .5 * (x < (a + 1) / (a + b + 2) ? factor * betaFraction(a, b, x) / a
      : 1 - factor * betaFraction(b, a, 1 - x) / b);
  };
}

function studentQuantile(tail, probability) {
  let lo = 0, hi = 1;
  while (tail(hi) > probability) hi *= 2;
  for (let i = 0; i < 45; i++) {
    const mid = (lo + hi) / 2;
    if (tail(mid) > probability) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

function getStudent(df, tailProbability) {
  const key = df + ":" + tailProbability;
  if (studentKey !== key) {
    const tail = studentTail(df);
    const logNormalizer = logGamma((df + 1) / 2) - logGamma(df / 2) - .5 * Math.log(df * Math.PI);
    studentQuantiles = {tail, anchor:studentQuantile(tail, tailProbability),
      extent:studentQuantile(tail, .005),
      density:x => Math.exp(logNormalizer - (df + 1) / 2 * Math.log1p(x * x / df))};
    studentKey = key;
  }
  return studentQuantiles;
}

function pathMixture(path, close, retention, anchor, terminal) {
  const leads = terminal ? [path.length - 1] : Array.from(path.keys());
  const weights = leads.map((_, i) => retention ** i);
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  return leads.flatMap((j, i) => {
    if (!weights[i]) return [];
    const [lower, upper] = path[j];
    return [{location:(lower + upper) / 2 - close,
      scale:Math.max(.00001, (upper - lower) / 2 / anchor), weight:weights[i] / total}];
  });
}

function mixtureCDF(components, x, tail) {
  return components.reduce((sum, component) => {
    const z = (x - component.location) / component.scale;
    const p = tail(Math.abs(z));
    return sum + component.weight * (z < 0 ? p : 1 - p);
  }, 0);
}

const boundaryTemplates = new WeakMap();

function boundaryLead(lower, upper, close, student, reference = close) {
  const width = Math.max(upper - lower, .00002);
  const position = Math.round(100 * Math.max(0, Math.min(1, (reference - lower) / width))) / 100;
  let templates = boundaryTemplates.get(student);
  if (!templates) {
    templates = new Map();
    boundaryTemplates.set(student, templates);
  }
  if (!templates.has(position)) {
    const upperWeight = .18 + .64 * position;
    const modes = [
      {location:-.66 + .28 * position, scale:.13 + .17 * position, weight:1 - upperWeight},
      {location:.40 + .24 * position, scale:.30 - .17 * position, weight:upperWeight}
    ];
    const quantile = p => {
      let lo = -1 - student.extent, hi = 1 + student.extent;
      for (let i = 0; i < 38; i++) {
        const mid = (lo + hi) / 2;
        if (mixtureCDF(modes, mid, student.tail) < p) lo = mid;
        else hi = mid;
      }
      return (lo + hi) / 2;
    };
    // Rescale the two-mode distribution as a whole to the forecast's 80% band.
    const q10 = quantile(.1), span = quantile(.9) - q10;
    templates.set(position, modes.map(mode => ({
      location:(mode.location - q10) / span, scale:mode.scale / span, weight:mode.weight
    })));
  }
  return templates.get(position).map(mode => ({
    location:lower - close + width * mode.location, scale:width * mode.scale, weight:mode.weight
  }));
}

function mixBoundaryLeads(leads, retention) {
  const weights = leads.map((_, i) => retention ** i);
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  return leads.flatMap((parts, i) => weights[i] ? parts.map(part => ({
    ...part, weight:part.weight * weights[i] / total
  })) : []);
}

