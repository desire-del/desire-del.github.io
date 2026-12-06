// Interactive demonstrations for the article, all on the short corridor (implementations/corridor.mjs).
import {mean, random} from './math.mjs';
import {P0, THETA0, P_STAR, STATES, sigmoid, logit, exact, sampleBatch, sampleEpisode, reinforceSample, reinforceBatch, gae, learnValues, logWeight, surrogate, trustStep, frozenOptimize, train} from '../implementations/corridor.mjs';

// Colour roles: one accent (blue) for the method being explained, red for naive or failing rules,
// dark ink for exact answers, grey for references.
const C = {exact: 'var(--pg-ink)', naive: 'var(--pg-red)', fixed: 'var(--pg-blue)', ref: 'var(--pg-muted)', muted: 'var(--pg-muted)', right: 'var(--pg-blue)', left: 'var(--pg-muted)'};
const fmt = x => Number.isFinite(x) ? Number(x.toFixed(3)).toString() : 'not defined';
const f1 = x => Number.isFinite(x) ? x.toFixed(1) : 'not defined';
const range = (name, label, min, max, step, value) => ({name, label, min, max, step, value});
const choice = (name, label, options, value, labels = {}) => ({name, label, options, value, labels});
const table = (head, rows) => `<div class="pg-table"><table><thead><tr>${head.map(s => `<th scope="col">${s}</th>`).join('')}</tr></thead><tbody>${rows.map(r => `<tr>${r.map(v => `<td>${typeof v === 'number' ? fmt(v) : v}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const line = (name, points, color, dashed = false, width = 3) => ({name, points, color, dashed, width});
const clampJ = j => Math.max(j, -80);
const cache = new Map(), memo = (key, fn) => { if (!cache.has(key)) cache.set(key, fn()); return cache.get(key); };
const sub = s => s.replace(/s(\d)/, 's<sub>$1</sub>');

// ---------- Charts ----------
function niceScale(lo, hi, count = 5) {
  if (!(hi > lo)) hi = lo + 1;
  const raw = (hi - lo) / count, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= raw - 1e-12);
  const min = Math.floor(lo / step + 1e-9) * step, max = Math.ceil(hi / step - 1e-9) * step, ticks = [];
  for (let v = min; v <= max + step / 1e6; v += step) ticks.push(Math.abs(v) < step / 1e6 ? 0 : +v.toPrecision(12));
  return {min, max, ticks};
}
const tick = v => fmt(v).replace('-', '−');
const W = 600, H = 336, L = 66, R = 578, T = 44, B = 278;
function frame(xlabel, ylabel, sx, sy, ytick = tick) {
  const X = x => L + (x - sx.min) / (sx.max - sx.min) * (R - L), Y = y => B - (Math.max(sy.min, Math.min(sy.max, y)) - sy.min) / (sy.max - sy.min) * (B - T);
  let svg = `<svg class="pg-plot" viewBox="0 0 ${W} ${H}" role="img" aria-label="${ylabel} against ${xlabel}"><title>${ylabel} against ${xlabel}</title>`;
  for (const y of sy.ticks) svg += `<path class="grid${y === 0 ? ' zero' : ''}" d="M${L} ${Y(y)}H${R}"/><text class="tick" x="${L - 8}" y="${Y(y) + 5}" text-anchor="end">${ytick(y)}</text>`;
  for (const x of sx.ticks) svg += `<path class="grid${x === 0 ? ' zero' : ''}" d="M${X(x)} ${T}V${B}"/><text class="tick" x="${X(x)}" y="${B + 22}" text-anchor="middle">${tick(x)}</text>`;
  svg += `<text class="axis-label" x="${(L + R) / 2}" y="${H - 6}" text-anchor="middle">${xlabel}</text><text class="axis-label" x="${L}" y="${T - 22}">${ylabel}</text>`;
  return {X, Y, svg};
}
const vline = (f, x, color, label, dy = 0) => `<path d="M${f.X(x)} ${T}V${B}" stroke="${color}" stroke-width="2" stroke-dasharray="5 4"/>${label ? `<text class="annot" x="${f.X(x) + 6}" y="${T + 14 + dy}" fill="${color}">${label}</text>` : ''}`;
const hline = (f, y, color, label, left = false) => `<path d="M${L} ${f.Y(y)}H${R}" stroke="${color}" stroke-width="1.6" stroke-dasharray="5 4"/>${label ? `<text class="annot" x="${left ? L + 6 : R - 4}" y="${f.Y(y) - 6}" text-anchor="${left ? 'start' : 'end'}" fill="${color}">${label}</text>` : ''}`;
const shadeX = (f, a, b, color, label) => `<rect x="${f.X(Math.min(a, b))}" y="${T}" width="${Math.abs(f.X(b) - f.X(a))}" height="${B - T}" fill="${color}" opacity=".13"/>${label ? `<text class="annot" x="${(f.X(a) + f.X(b)) / 2}" y="${B - 10}" text-anchor="middle" fill="${color}">${label}</text>` : ''}`;
const dot = (f, x, y, color, r = 6) => `<circle cx="${f.X(x)}" cy="${f.Y(y)}" r="${r}" fill="${color}" stroke="var(--bs-body-bg)" stroke-width="2"/>`;
const path = (f, pts, color, dashed, width = 3) => `<path fill="none" stroke="${color}" stroke-width="${width}" stroke-linejoin="round" ${dashed ? 'stroke-dasharray="7 5"' : ''} d="${pts.map((p, i) => `${i ? 'L' : 'M'}${f.X(p[0]).toFixed(1)},${f.Y(p[1]).toFixed(1)}`).join(' ')}"/>`;
function legend(items) {
  return `<div class="pg-legend">${items.map(({name, color, dashed, kind}) => `<span><svg width="26" height="12" aria-hidden="true">${kind === 'bar' ? `<rect x="3" y="1" width="20" height="10" rx="2" fill="${color}" opacity=".6"/>` : kind === 'dot' ? `<circle cx="13" cy="6" r="4.5" fill="${color}"/>` : `<path d="M2 6H24" stroke="${color}" stroke-width="3" ${dashed ? 'stroke-dasharray="5 3"' : ''}/>`}</svg>${name}</span>`).join('')}</div>`;
}
const chart = (svg, items = []) => `<div class="pg-chart">${svg}</svg></div>${items.length ? legend(items) : ''}`;
const layers = (under = '', over = '') => ({under, over});
function plot(lines, xlabel, ylabel, {xscale, yscale, extra, ytick} = {}) {
  const pts = lines.flatMap(l => l.points);
  const sx = xscale ?? niceScale(Math.min(...pts.map(p => p[0])), Math.max(...pts.map(p => p[0])));
  const sy = yscale ?? niceScale(Math.min(...pts.map(p => p[1])), Math.max(...pts.map(p => p[1])));
  const f = frame(xlabel, ylabel, sx, sy, ytick), body = extra ? extra(f) : layers();
  return chart(f.svg + body.under + lines.map(l => path(f, l.points, l.color, l.dashed, l.width)).join('') + body.over, lines.map(l => ({name: l.name, color: l.color, dashed: l.dashed})));
}
function histogram(series, names, colors, truth, xlabel, {lo, hi} = {}) {
  const all = series.flat(), sx = niceScale(lo ?? Math.min(...all, truth), hi ?? Math.max(...all, truth), 6), bins = 32, w = (sx.max - sx.min) / bins;
  const freq = series.map(xs => { const c = Array(bins).fill(0); xs.forEach(x => c[Math.min(bins - 1, Math.max(0, Math.floor((x - sx.min) / w)))]++); return c.map(n => n / xs.length); });
  const f = frame(xlabel, 'Share of batches', sx, niceScale(0, Math.max(...freq.flat()), 4));
  let svg = f.svg + shadeX(f, sx.min, 0, C.naive, 'wrong sign');
  freq.forEach((c, k) => c.forEach((v, i) => { if (v > 0) svg += `<rect x="${f.X(sx.min + i * w) + .5}" y="${f.Y(v)}" width="${Math.max(f.X(sx.min + w) - f.X(sx.min) - 1, 1)}" height="${B - f.Y(v)}" fill="${colors[k]}" opacity=".6"/>`; }));
  svg += vline(f, truth, C.exact, `exact ${fmt(truth)}`);
  return chart(svg, names.map((name, k) => ({name, color: colors[k], kind: 'bar'})));
}
const stat = xs => { const m = mean(xs); return {m, sd: Math.sqrt(mean(xs.map(x => (x - m) ** 2)))}; };

// ---------- The corridor as an SVG ----------
function corridor(p, {values, visits = true, trace} = {}) {
  const e = exact(p), cells = [['s1', 40], ['s2', 180], ['s3', 320], ['G', 460]], maxN = Math.max(...STATES.map(s => e.visits[s]));
  let svg = `<svg class="pg-corridor" viewBox="0 0 600 236" role="img" aria-label="Corridor with cells s1, s2 (actions swapped), s3 and the goal. Right is chosen with probability ${fmt(p)} in every cell."><title>The short corridor</title>`;
  svg += `<defs><marker id="pg-head-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.5" markerHeight="4.5" orient="auto"><path d="M0 0L10 5L0 10z" fill="${C.right}"/></marker><marker id="pg-head-l" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.5" markerHeight="4.5" orient="auto"><path d="M0 0L10 5L0 10z" fill="${C.left}"/></marker></defs>`;
  for (const [s, x] of cells) {
    const goal = s === 'G', n = goal ? 0 : e.visits[s];
    const fill = goal ? 'color-mix(in srgb,var(--pg-ink) 10%,var(--bs-body-bg))' : visits ? `color-mix(in srgb,var(--pg-blue) ${Math.round(4 + 30 * n / maxN)}%,var(--bs-body-bg))` : 'var(--bs-body-bg)';
    svg += `<rect class="cell" x="${x}" y="62" width="110" height="86" rx="12" fill="${fill}"/>`;
    svg += `<text class="cell-label" x="${x + 55}" y="100" text-anchor="middle">${goal ? 'Goal' : `s<tspan font-size="70%" dy="5">${s[1]}</tspan>`}</text>`;
    if (!goal) svg += `<text class="cell-note" x="${x + 55}" y="130" text-anchor="middle">${values ? `V = ${f1(values[s])}` : visits ? `${f1(n)} visits` : ''}</text>`;
  }
  svg += `<text class="cell-swap" x="235" y="50" text-anchor="middle">⇄ actions swapped here</text><path class="wall" d="M33 58V152"/>`;
  const arrow = (x1, x2, y, color, label, w) => `<path d="M${x1} ${y}H${x2}" stroke="${color}" stroke-width="${(1.6 + 5 * w).toFixed(1)}" stroke-linecap="round" marker-end="url(#pg-head-${color === C.right ? 'r' : 'l'})"/><text class="arrow-label" x="${(x1 + x2) / 2}" y="${y + 20}" text-anchor="middle" fill="${color}">${label}</text>`;
  svg += arrow(124, 174, 170, C.right, `right ${fmt(p)}`, p) + arrow(206, 316, 170, C.left, `left ${fmt(1 - p)}`, 1 - p) + arrow(256, 154, 206, C.right, `right ${fmt(p)}`, p) + arrow(404, 456, 170, C.right, `right ${fmt(p)}`, p);
  svg += `<text class="arrow-label" x="78" y="190" text-anchor="middle" fill="${C.left}">left: wall</text></svg>`;
  let out = `<div class="pg-chart">${svg}</div>`;
  if (trace) {
    const shown = trace.states.slice(0, 36);
    out += `<div class="pg-trace" aria-label="Sampled episode">${shown.map((s, t) => `<span class="pg-step ${trace.actions[t] ? 'r' : 'l'}">${sub(s)} ${trace.actions[t] ? '→' : '←'}</span>`).join('')}${trace.states.length > 36 ? `<span class="pg-step more">+${trace.states.length - 36} steps</span>` : ''}<span class="pg-step goal">${trace.truncated ? 'cut' : 'Goal'}</span></div>`;
  }
  return out;
}

// ---------- Cached samples ----------
const big = () => memo('big', () => sampleBatch(P0, 4000, 3));
const perEpisodeVar = opts => memo(JSON.stringify(opts), () => stat(big().map(ep => reinforceSample(ep, P0, opts))).sd ** 2);
const batches = (n, seed, opts) => memo(`b${n}|${seed}|${JSON.stringify(opts)}`, () => Array.from({length: 200}, (_, i) => reinforceBatch(sampleBatch(P0, n, seed * 1000 + i), P0, opts)));
const g0 = exact(P0).gradient;
const J_STAR = exact(P_STAR).J;

export const demonstrations = {
  corridor: {
    title: 'Meet the corridor', try: 'Drag θ to the far left, then to the far right, then look for the top of the curve.',
    controls: [range('theta', 'Policy parameter θ', -4, 4, 0.001, +THETA0.toFixed(3))], resample: 'Sample an episode',
    notice: 'Both deterministic extremes are disasters: always-left never leaves s₁, and always-right bounces between s₁ and s₂ forever. The best policy is random, with p = 0.586. Darker cells are visited more often.',
    render(c, seed) {
      const p = sigmoid(c.theta), e = exact(p), ep = sampleEpisode(p, random(seed), 200);
      const grid = Array.from({length: 161}, (_, i) => -4 + i * 0.05);
      return corridor(p, {trace: ep}) + plot([line('Expected return J(θ)', grid.map(t => [t, clampJ(exact(sigmoid(t)).J)]), C.exact)], 'Policy parameter θ', 'Expected return J(θ)', {yscale: niceScale(-80, 0, 4),
        extra: f => layers(vline(f, logit(P_STAR), C.exact, 'best θ = 0.35'), dot(f, c.theta, clampJ(e.J), C.fixed, 7))}) +
        `<p class="pg-result">θ = ${fmt(c.theta)} gives p = σ(θ) = <strong>${fmt(p)}</strong> and expected return <strong>${f1(e.J)}</strong>: an episode lasts ${f1(e.length)} steps on average. The sampled episode above took ${ep.states.length}${ep.truncated ? '+ (cut at 200)' : ''} steps.</p>`;
    }},
  reinforce: {
    title: 'An unbiased estimate that often points the wrong way', try: 'Start with 1 episode per batch, then slide up to 64.',
    controls: [range('n', 'Episodes per batch N', 1, 64, 1, 4)], resample: 'Resample',
    notice: 'The histogram stays centred on the exact gradient 15.5, but its spread shrinks only like 1/√N. With few episodes, a large share of batches says “make right less likely”.',
    render(c, seed) {
      const xs = batches(c.n, seed, {weight: 'full'}), s = stat(xs), wrong = xs.filter(x => x < 0).length / xs.length;
      return histogram([xs], ['Batch estimate of dJ/dθ'], [C.naive], g0, `dJ/dθ estimated from ${c.n} episode${c.n > 1 ? 's' : ''}`, {lo: -250, hi: 250}) +
        `<p class="pg-result">200 batches: mean ${f1(s.m)}, standard deviation ${f1(s.sd)}. <strong>${Math.round(100 * wrong)}%</strong> of them have the wrong sign.</p>`;
    }},
  rtg: {
    title: 'Past costs are pure noise', try: 'Compare the two histograms at N = 1, then at N = 16.',
    controls: [range('n', 'Episodes per batch N', 1, 64, 1, 4)], resample: 'Resample',
    notice: 'Both estimators are centred on 15.5. Reward-to-go drops the −1 costs paid before each decision, which that decision cannot have caused, and the spread shrinks.',
    render(c, seed) {
      const full = batches(c.n, seed, {weight: 'full'}), togo = batches(c.n, seed, {weight: 'togo'});
      return histogram([full, togo], ['Full return G₀', 'Reward-to-go Gₜ'], [C.naive, C.fixed], g0, `dJ/dθ estimated from ${c.n} episode${c.n > 1 ? 's' : ''}`, {lo: -250, hi: 250}) +
        `<p class="pg-result">Variance of a one-episode estimate: <strong>${Math.round(perEpisodeVar({weight: 'full'}))}</strong> with the full return, <strong>${Math.round(perEpisodeVar({weight: 'togo'}))}</strong> with reward-to-go (4000 episodes).</p>`;
    }},
  baseline: {
    title: 'Subtract a baseline', try: 'Move b from 0 down to −40 and watch the curve; then switch to the state-value baseline.',
    controls: [choice('kind', 'Baseline', ['constant', 'value'], 'constant', {constant: 'Constant b', value: 'State value V(sₜ)'}), range('b', 'Constant b', -60, 10, 1, 0)],
    notice: 'Every return in the corridor is negative, so without a baseline every sampled action is pushed down. Subtracting a level near −24 leaves the mean at 15.5 and divides the variance by about 2.5.',
    render(c) {
      const sample = () => big().slice(0, 2000), vb = b => memo(`vb${b}`, () => stat(sample().map(ep => reinforceSample(ep, P0, {baseline: b}))).sd ** 2);
      const vv = memo('vv', () => stat(sample().map(ep => reinforceSample(ep, P0, {baseline: 'value'}))).sd ** 2);
      const opt = c.kind === 'value' ? 'value' : c.b, cur = c.kind === 'value' ? vv : vb(c.b);
      const wrong = memo(`w${opt}`, () => sample().filter(ep => reinforceSample(ep, P0, {baseline: opt}) < 0).length / 2000);
      const grid = Array.from({length: 36}, (_, i) => -60 + 2 * i);
      return plot([line('Variance with a constant b', grid.map(b => [b, vb(b)]), C.fixed)], 'Constant baseline b', 'Variance of a one-episode estimate', {yscale: niceScale(0, 4000, 4), xscale: niceScale(-60, 10, 7),
        extra: f => layers(hline(f, vb(0), C.naive, 'no baseline', true) + hline(f, vv, C.exact, 'state value V(s)'), c.kind === 'constant' ? dot(f, c.b, vb(c.b), C.fixed, 7) : '')}) +
        `<p class="pg-result">${c.kind === 'value' ? 'Baseline V(sₜ)' : `Baseline b = ${c.b}`}: variance <strong>${Math.round(cur)}</strong>, mean still 15.5. One-episode estimates with the wrong sign: <strong>${Math.round(100 * wrong)}%</strong>.</p>`;
    }},
  credit: {
    title: 'Where the gradient comes from', try: 'Move p from 0.2 to 0.586 and watch the s₂ bar cancel the others.',
    controls: [range('p', 'Probability of right p', 0.05, 0.95, 0.001, P0)],
    notice: 'Right is the better action in s₁ and s₃ but the worse one in s₂. One parameter serves all three cells, so their contributions pull against each other; the gradient vanishes exactly where they balance.',
    render(c) {
      const e = exact(c.p), parts = STATES.map(s => ({s, n: e.visits[s], d: e.A[s][1] - e.A[s][0], g: c.p * (1 - c.p) * e.visits[s] * (e.A[s][1] - e.A[s][0])})), total = parts.reduce((a, b) => a + b.g, 0);
      const maxAbs = Math.max(20, ...parts.map(x => Math.abs(x.g)), Math.abs(total));
      const bar = (label, v, color) => `<div class="pg-bar-row"><span>${label}</span><span class="pg-bar-track"><i style="left:${v < 0 ? 50 - Math.abs(v) / maxAbs * 50 : 50}%;width:${Math.abs(v) / maxAbs * 50}%;background:${color}"></i></span><span>${f1(v)}</span></div>`;
      return `<div class="pg-bars">${parts.map(x => bar(`from ${sub(x.s)}`, x.g, x.g < 0 ? C.naive : C.fixed)).join('')}${bar('<b>dJ/dθ</b>', total, C.exact)}</div>` +
        table(['Cell', 'Visits n(s)', 'A(s, right) − A(s, left)', 'p(1−p)·n(s)·ΔA'], parts.map(x => [sub(x.s), x.n, x.d, x.g])) +
        `<p class="pg-result">dJ/dθ = <strong>${f1(total)}</strong> at p = ${fmt(c.p)}.${Math.abs(c.p - P_STAR) < 0.006 ? ' This is the optimum: the contributions cancel.' : ''}</p>`;
    }},
  values: {
    title: 'Learn the values of the three cells', try: 'Press “Next episode” a few times, then jump to 200 episodes and change α.',
    controls: [range('episodes', 'Episodes observed', 0, 200, 1, 10), range('alpha', 'Step size α', 0.02, 0.3, 0.02, 0.1)], next: 'episodes',
    notice: 'Monte Carlo moves each value towards the return actually observed. TD moves it towards −1 plus the current estimate of the next cell, so the remaining cost builds up one step at a time: TD is slower to get going but much less jumpy. A large α keeps both estimates jittering.',
    render(c) {
      const h = learnValues(P0, c.episodes, 7, c.alpha), last = h.at(-1), V = exact(P0).V;
      return corridor(P0, {values: last.td, visits: false}) + plot([line('Monte Carlo V(s₁)', h.map(x => [x.episode, x.mc.s1]), C.naive, true), line('TD(0) V(s₁)', h.map(x => [x.episode, x.td.s1]), C.fixed)], 'Episodes observed', 'Estimate of V(s₁)', {yscale: niceScale(-35, 0, 7), xscale: niceScale(0, Math.max(10, c.episodes), 5),
        extra: f => layers(hline(f, V.s1, C.exact, 'exact −22.5', true))}) +
        table(['Cell', 'Monte Carlo', 'TD(0)', 'Exact'], STATES.map(s => [sub(s), last.mc[s], last.td[s], V[s]])) +
        `<p class="pg-result">${c.episodes ? `The last episode lasted ${last.length} steps.` : 'Both estimates start at zero.'} The corridor shows the TD values.</p>`;
    }},
  gae: {
    title: 'Choose how far to look ahead', try: 'Keep the error on V(s₂) and sweep λ; then set both errors to 0.',
    controls: [range('e2', 'Critic error on V(s₂)', -10, 10, 1, 6), range('e3', 'Critic error on V(s₃)', -10, 10, 1, 0), range('lambda', 'Trace λ', 0, 1, 0.05, 0.9)],
    notice: 'λ = 0 trusts the critic after one step: little variance, but critic errors leak straight into the advantage. λ = 1 waits for the whole return: unbiased, but noisy. Where the best λ lies depends on how wrong the critic is.',
    render(c) {
      const res = memo(`gae${c.e2}|${c.e3}`, () => {
        const eps = big().slice(0, 1500), V = exact(P0).V, A = exact(P0).A, crit = {s1: V.s1, s2: V.s2 + c.e2, s3: V.s3 + c.e3};
        return Array.from({length: 21}, (_, i) => i / 20).map(l => { const err = eps.map(ep => gae(ep, s => crit[s], l).adv[0] - A.s1[ep.actions[0]]); const s = stat(err); return {l, bias2: s.m ** 2, v: s.sd ** 2, mse: s.m ** 2 + s.sd ** 2}; });
      });
      const at = res[Math.round(c.lambda * 20)], best = res.reduce((a, b) => b.mse < a.mse ? b : a), lg = x => Math.log10(Math.max(x, 0.01));
      return plot([line('Squared bias', res.map(r => [r.l, lg(r.bias2)]), C.naive, true), line('Variance', res.map(r => [r.l, lg(r.v)]), C.ref, true), line('Mean squared error', res.map(r => [r.l, lg(r.mse)]), C.fixed, false, 3.5)], 'Trace parameter λ', 'Error of the advantage estimate at s₁ (log scale)', {xscale: niceScale(0, 1, 5), yscale: {min: -2, max: 3, ticks: [-2, -1, 0, 1, 2, 3]}, ytick: y => ({'-2': '0.01', '-1': '0.1', 0: '1', 1: '10', 2: '100', 3: '1000'})[y],
        extra: f => layers(vline(f, c.lambda, C.muted, `λ = ${fmt(c.lambda)}`) + vline(f, best.l, C.exact, `best λ = ${fmt(best.l)}`, 18), dot(f, c.lambda, lg(at.mse), C.fixed, 7))}) +
        `<p class="pg-result">At λ = ${fmt(c.lambda)}: squared bias ${f1(at.bias2)}, variance ${f1(at.v)}, <strong>mean squared error ${f1(at.mse)}</strong>. Lowest error at λ = ${fmt(best.l)}.</p>`;
    }},
  importance: {
    title: 'Reweight old episodes for a new policy', try: 'Move the new p′ from 0.2 to 0.3, then to 0.5, and watch the long episodes.',
    controls: [range('p', 'New probability of right p′', 0.05, 0.95, 0.01, 0.3)], resample: 'Resample old episodes',
    notice: 'An episode’s weight multiplies one ratio per step. Short episodes keep weights near 1; long ones multiply dozens of ratios and end up near 10⁵ or 10⁻⁵, so a handful of episodes decides the estimate.',
    render(c, seed) {
      const eps = sampleBatch(P0, 300, seed + 50), lw = eps.map(ep => logWeight(ep, P0, c.p)), w = lw.map(Math.exp), G = eps.map(ep => -ep.states.length);
      const ess = w.reduce((a, b) => a + b, 0) ** 2 / w.reduce((a, b) => a + b * b, 0), est = mean(w.map((x, i) => x * G[i]));
      const ext = Math.max(2, ...lw.map(x => Math.abs(x) / Math.LN10)), sx = niceScale(0, 100, 5), sy = niceScale(-ext, ext, 6), f = frame('Episode length (steps)', 'log₁₀ of the episode weight', sx, sy);
      let svg = f.svg + hline(f, 0, C.muted, 'weight 1');
      eps.forEach((ep, i) => { svg += `<circle cx="${f.X(Math.min(100, ep.states.length))}" cy="${f.Y(lw[i] / Math.LN10)}" r="3.8" fill="${Math.abs(lw[i]) > Math.log(100) ? C.naive : C.fixed}" opacity=".55"/>`; });
      return chart(svg, [{name: 'Weight between 0.01 and 100', color: C.fixed, kind: 'dot'}, {name: 'Weight beyond 100× either way', color: C.naive, kind: 'dot'}]) +
        `<p class="pg-result">300 episodes collected with p = 0.2. Effective sample size <strong>${f1(ess)}</strong> of 300. Reweighted estimate of J(p′): <strong>${f1(est)}</strong>; exact value ${f1(exact(c.p).J)}.</p>`;
    }},
  surrogate: {
    title: 'The surrogate keeps promising improvement', try: 'Move p′ from 0.2 to 0.586, then towards 0.95.',
    controls: [range('p', 'New probability of right p′', 0.05, 0.95, 0.001, 0.586)],
    notice: 'With visits frozen at their old values, the surrogate is a straight line: it predicts a positive return at the optimum and keeps rising. The true return bends down, because a new policy also changes how long episodes last.',
    render(c) {
      const grid = Array.from({length: 91}, (_, i) => 0.05 + i * 0.01), s = surrogate(P0, c.p);
      return plot([line('True return J(p′)', grid.map(p => [p, clampJ(exact(p).J)]), C.exact), line('Surrogate with frozen visits', grid.map(p => [p, Math.min(60, surrogate(P0, p).S)]), C.naive, true)], 'New probability of right p′', 'Expected return', {yscale: niceScale(-80, 60, 7), xscale: niceScale(0, 1, 5),
        extra: f => layers(vline(f, P0, C.muted, 'old p = 0.2', 18), dot(f, c.p, clampJ(s.J), C.exact, 7) + dot(f, c.p, Math.min(60, s.S), C.naive, 7))}) +
        `<p class="pg-result">At p′ = ${fmt(c.p)}: surrogate <strong>${f1(s.S)}</strong>, true return <strong>${f1(s.J)}</strong>. Mean episode length ${f1(exact(c.p).length)} steps instead of 22.5.</p>`;
    }},
  trust: {
    title: 'A KL budget decides how far to move', try: 'Start at κ = 0.01, then open the budget to 1.',
    controls: [range('kl', 'KL budget κ', 0.002, 1, 0.002, 0.05)],
    notice: 'A small budget stays where the surrogate is still a fair guide. A loose budget lets the step follow the straight surrogate past the optimum, where the true return falls again.',
    render(c) {
      const pNew = trustStep(P0, c.kl), grid = Array.from({length: 91}, (_, i) => 0.05 + i * 0.01), s = surrogate(P0, pNew);
      return plot([line('True return J(p′)', grid.map(p => [p, clampJ(exact(p).J)]), C.exact), line('Surrogate', grid.map(p => [p, Math.min(60, surrogate(P0, p).S)]), C.naive, true)], 'New probability of right p′', 'Expected return', {yscale: niceScale(-80, 60, 7), xscale: niceScale(0, 1, 5),
        extra: f => layers(shadeX(f, P0, pNew, C.fixed, 'allowed'), dot(f, pNew, clampJ(s.J), C.fixed, 7))}) +
        `<p class="pg-result">KL(π<sub>old</sub> ‖ π′) ≤ ${fmt(c.kl)} allows p′ up to <strong>${fmt(pNew)}</strong>: true return <strong>${f1(s.J)}</strong> (it starts at −22.5), surrogate ${f1(s.S)}.</p>`;
    }},
  clipping: {
    title: 'What clipping does to one sample', try: 'With “right in s₃”, move p′ above 0.24; then pick “right in s₂” and move p′ below 0.16.',
    controls: [choice('sample', 'Sample from the old batch', ['r3', 'r2', 'l2', 'l3'], 'r3', {r3: 'right in s₃ (Â = +14)', r2: 'right in s₂ (Â = −6)', l2: 'left in s₂ (Â = +1.5)', l3: 'left in s₃ (Â = −3.5)'}), range('p', 'New probability of right p′', 0.05, 0.6, 0.001, 0.3)],
    notice: 'Once the ratio leaves [0.8, 1.2] in the direction that looks profitable for this sample, its objective goes flat and it stops pushing. In the other direction the slope remains, so a move that hurt this sample can still be undone.',
    render(c) {
      const a = c.sample[0] === 'r' ? 1 : 0, adv = {r3: 14, r2: -6, l2: 1.5, l3: -3.5}[c.sample], rho = p => a ? p / P0 : (1 - p) / (1 - P0);
      const clipObj = p => Math.min(rho(p) * adv, Math.min(Math.max(rho(p), 0.8), 1.2) * adv);
      const grid = Array.from({length: 111}, (_, i) => 0.05 + i * 0.005);
      const band = a ? [0.16, 0.24] : [0.04, 0.36], up = (adv > 0) === (a === 1), flatSide = up ? [band[1], 0.6] : [0.05, band[0]];
      const r = rho(c.p), flat = (adv > 0 && r > 1.2) || (adv < 0 && r < 0.8);
      return plot([line('Unclipped ρ·Â', grid.map(p => [p, rho(p) * adv]), C.naive, true), line('PPO objective', grid.map(p => [p, clipObj(p)]), C.fixed, false, 3.5)], 'New probability of right p′', 'Objective of this one sample', {xscale: niceScale(0, 0.6, 6),
        extra: f => layers(shadeX(f, Math.max(0.05, flatSide[0]), flatSide[1], C.ref, 'flat: no push') + vline(f, P0, C.muted, 'old p'), dot(f, c.p, clipObj(c.p), C.fixed, 7))}) +
        `<p class="pg-result">Ratio ρ = ${a ? 'p′ / 0.2' : '(1 − p′) / 0.8'} = <strong>${fmt(r)}</strong>. ${flat ? 'This sample is on the flat part and no longer pulls p′.' : 'This sample still pulls p′.'}</p>`;
    }},
  frozen: {
    title: 'Many gradient steps on one frozen batch', try: 'Look at p with the default step size, then raise the step size to 0.06.',
    controls: [range('lr', 'Step size', 0.01, 0.08, 0.01, 0.03), choice('metric', 'Plot', ['p', 'J', 'kl'], 'p', {p: 'Probability of right', J: 'True return', kl: 'KL from the old policy'})],
    notice: 'The batch keeps saying “more right”, because its advantages were computed for p = 0.2. Unclipped steps obey it past the optimum and into the cliff. Clipped steps stop near the edge of the shaded band, so the policy stays close to where the data came from.',
    render(c) {
      const batch = sampleBatch(P0, 8, 11), runs = [false, true].map(clipped => frozenOptimize(batch, P0, {steps: 40, lr: c.lr, clipped}));
      const key = c.metric, lab = {p: 'Probability of right p', J: 'True return J', kl: 'KL(π_old ‖ π)'}[key], val = x => key === 'J' ? clampJ(x.J) : x[key];
      return plot(runs.map((run, i) => line(i ? 'PPO-Clip' : 'Unclipped', run.map(x => [x.step, val(x)]), i ? C.fixed : C.naive, !i)), 'Gradient steps on the same 8 episodes', lab, {xscale: niceScale(0, 40, 4), yscale: key === 'p' ? niceScale(0, 1, 5) : key === 'J' ? niceScale(-80, 0, 4) : undefined,
        extra: f => layers(key === 'p' ? `<rect x="${L}" y="${f.Y(0.24)}" width="${R - L}" height="${f.Y(0.16) - f.Y(0.24)}" fill="${C.fixed}" opacity=".13"/>` + hline(f, P_STAR, C.exact, 'best p = 0.586', true) : key === 'J' ? hline(f, J_STAR, C.exact, 'best J = −11.7', true) : '')}) +
        table(['Update', 'Final p', 'Final J'], runs.map((run, i) => [i ? 'PPO-Clip' : 'Unclipped', run.at(-1).p, run.at(-1).J])) +
        `<p class="pg-result">Advantages frozen at p = 0.2, computed with the exact values. ${key === 'p' ? 'Shaded: 0.16 ≤ p ≤ 0.24, where every ratio stays in [0.8, 1.2].' : ''}</p>`;
    }},
  loop: {
    title: 'The full loop: collect, reuse, collect again', try: 'Compare the curves at step size 0.01, then raise it to 0.02.',
    controls: [range('lr', 'Step size', 0.005, 0.03, 0.005, 0.01), range('steps', 'Gradient steps per batch K', 2, 10, 1, 10)],
    notice: 'Reusing each batch for K steps learns faster than one step per batch. Without clipping, a larger step size sends most runs into the cliff, where episodes never end. PPO keeps the speed and stays safe.',
    render(c) {
      const res = memo(`loop${c.lr}|${c.steps}`, () => [['One step per batch', 'one', C.ref, true], ['Reuse, unclipped', 'reuse', C.naive, true], ['Reuse, clipped (PPO)', 'ppo', C.fixed, false]].map(([name, rule, color, dashed]) => {
        const runs = Array.from({length: 30}, (_, s) => train({rule, iterations: 40, batchSize: 8, seed: s, lr: c.lr, steps: c.steps}).map(h => h.J));
        const med = runs[0].map((_, i) => { const v = runs.map(r => r[i]).sort((a, b) => a - b); return (v[14] + v[15]) / 2; });
        return {name, color, dashed, med, collapsed: runs.filter(r => r.at(-1) < -30).length};
      }));
      return plot(res.map(r => line(r.name, r.med.map((j, i) => [i, clampJ(j)]), r.color, r.dashed)), 'Batches collected (8 episodes each)', 'Median true return over 30 runs', {yscale: niceScale(-40, -10, 6), xscale: niceScale(0, 40, 4),
        extra: f => layers(hline(f, J_STAR, C.exact, 'best −11.7'))}) +
        table(['Update rule', 'Median J after 10 batches', 'After 40 batches', 'Runs ending below −30'], res.map(r => [r.name, r.med[10], r.med[40], `${r.collapsed} of 30`])) +
        `<p class="pg-result">Every run starts at p = 0.2 with a zero critic and uses GAE advantages with λ = 0.95.</p>`;
    }}
};

export function mountDemos(root = document) {
  for (const el of root.querySelectorAll('.pg-demo')) {
    if (el.dataset.ready === 'true') continue; const d = demonstrations[el.dataset.demo]; if (!d) continue;
    let seed = 7; const values = {}, inputs = {}; el.innerHTML = '';
    const head = root.createElement('div'); head.className = 'pg-demo-head';
    const kicker = root.createElement('span'); kicker.className = 'pg-kicker'; kicker.textContent = 'Interactive';
    const title = root.createElement('h4'); title.textContent = d.title; head.append(kicker, title); el.append(head);
    if (d.try) { const t = root.createElement('p'); t.className = 'pg-try'; t.textContent = d.try; el.append(t); }
    const controls = root.createElement('div'); controls.className = 'pg-controls'; el.append(controls);
    const output = root.createElement('div'); output.className = 'pg-output'; output.setAttribute('aria-live', 'polite'); output.setAttribute('aria-atomic', 'true');
    const draw = () => { output.innerHTML = d.render(values, seed); };
    for (const def of d.controls) {
      const label = root.createElement('label'), caption = root.createElement('span'), input = root.createElement(def.options ? 'select' : 'input');
      if (def.options) for (const value of def.options) { const o = root.createElement('option'); o.value = value; o.textContent = def.labels[value] ?? value; input.append(o); }
      else { input.type = 'range'; input.min = def.min; input.max = def.max; input.step = def.step; }
      input.value = def.value; input.setAttribute('aria-label', def.label);
      const read = () => { values[def.name] = def.options ? input.value : +input.value; caption.innerHTML = def.options ? def.label : `${def.label} <b>${fmt(+input.value)}</b>`; };
      read(); input.addEventListener(def.options ? 'change' : 'input', () => { read(); draw(); }); inputs[def.name] = input; label.append(caption, input); controls.append(label);
    }
    const actions = root.createElement('div'); actions.className = 'pg-actions';
    const button = (text, fn) => { const b = root.createElement('button'); b.type = 'button'; b.textContent = text; b.addEventListener('click', fn); actions.append(b); };
    if (d.resample) button(d.resample, () => { seed++; draw(); });
    if (d.next) button('Next episode', () => { const input = inputs[d.next]; input.value = Math.min(+input.max, +input.value + 1); input.dispatchEvent(new Event('input')); });
    button('Reset', () => { seed = 7; for (const def of d.controls) { inputs[def.name].value = def.value; values[def.name] = def.value; inputs[def.name].dispatchEvent(new Event(def.options ? 'change' : 'input')); } draw(); });
    el.append(actions, output);
    if (d.notice) { const n = root.createElement('p'); n.className = 'pg-notice'; n.innerHTML = `<b>What to notice.</b> ${d.notice}`; el.append(n); }
    draw(); el.dataset.ready = 'true';
  }
}
if (typeof document !== 'undefined') mountDemos();
