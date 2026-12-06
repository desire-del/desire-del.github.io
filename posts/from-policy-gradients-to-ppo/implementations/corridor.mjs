// The running example: Sutton & Barto's short corridor with switched actions (Example 13.1).
// Cells s1, s2, s3 and a goal G. Actions: 0 = left, 1 = right. In s2 the actions are swapped.
// Every step costs -1, gamma = 1. The actor cannot tell the cells apart, so one parameter
// theta drives every decision: pi_theta(right) = sigmoid(theta) in all cells.
import {random} from '../demos/math.mjs';

export const STATES = ['s1', 's2', 's3'];
export const P0 = 0.2;                          // starting probability of "right"
export const CAP = 500;                         // episodes are cut after this many steps
export const sigmoid = x => 1 / (1 + Math.exp(-x));
export const logit = p => Math.log(p / (1 - p));
export const THETA0 = logit(P0);

// Deterministic dynamics. Left in s1 hits the wall; s2 swaps the two actions.
export function step(state, action) {
  if (state === 's1') return action ? 's2' : 's1';
  if (state === 's2') return action ? 's1' : 's3';
  return action ? 'G' : 's2';
}

// Exact quantities for a policy that chooses "right" with probability p in every cell.
export function exact(p) {
  const q = 1 - p, pq = p * q;
  const V = {s2: -(3 - p) / pq};
  V.s1 = V.s2 - 1 / p;
  V.s3 = -1 + q * V.s2;
  const next = (s, a) => { const n = step(s, a); return n === 'G' ? 0 : V[n]; };
  const Q = Object.fromEntries(STATES.map(s => [s, [-1 + next(s, 0), -1 + next(s, 1)]]));
  const A = Object.fromEntries(STATES.map(s => [s, [Q[s][0] - V[s], Q[s][1] - V[s]]]));
  // Expected number of visits to each cell in one episode (start in s1).
  const n2 = 1 / pq, visits = {s1: 1 / p + n2, s2: n2, s3: q * n2};
  const dJdp = -2 * (-p * p + 4 * p - 2) / (pq * pq);
  return {J: V.s1, V, Q, A, visits, dJdp, gradient: dJdp * pq, length: visits.s1 + visits.s2 + visits.s3};
}
export const P_STAR = 2 - Math.SQRT2;           // maximiser of J, about 0.586

export function sampleEpisode(p, rng, cap = CAP) {
  const states = [], actions = [], rewards = [];
  let s = 's1';
  while (s !== 'G' && states.length < cap) {
    const a = rng() < p ? 1 : 0;
    states.push(s); actions.push(a); rewards.push(-1);
    s = step(s, a);
  }
  return {states, actions, rewards, truncated: s !== 'G'};
}
export function sampleBatch(p, n, seed = 7) {
  const rng = typeof seed === 'function' ? seed : random(seed);
  return Array.from({length: n}, () => sampleEpisode(p, rng));
}
export function returnsToGo(rewards) {
  const g = Array(rewards.length); let c = 0;
  for (let t = rewards.length - 1; t >= 0; t--) g[t] = c += rewards[t];
  return g;
}
// d log pi(a)/d theta for the logistic policy.
export const score = (a, p) => a - p;

// One-episode REINFORCE estimate of dJ/dtheta.
// weight: 'full' uses G_0 at every step, 'togo' uses G_t; baseline: number, or 'value' for exact V(s_t).
export function reinforceSample(ep, p, {weight = 'togo', baseline = 0} = {}) {
  const g = returnsToGo(ep.rewards), V = baseline === 'value' ? exact(p).V : null;
  let sum = 0;
  ep.states.forEach((s, t) => {
    const b = V ? V[s] : baseline;
    sum += score(ep.actions[t], p) * ((weight === 'full' ? g[0] : g[t]) - b);
  });
  return sum;
}
export const reinforceBatch = (batch, p, options) => batch.reduce((s, ep) => s + reinforceSample(ep, p, options), 0) / batch.length;

// Generalised advantage estimation along one episode, gamma = 1.
// values: function state -> prediction. A truncated episode bootstraps from its last state.
export function gae(ep, values, lambda) {
  const T = ep.states.length, v = ep.states.map(values);
  const last = ep.truncated ? values(step(ep.states[T - 1], ep.actions[T - 1])) : 0;
  const delta = ep.rewards.map((r, t) => r + (t + 1 < T ? v[t + 1] : last) - v[t]);
  const adv = Array(T); let c = 0;
  for (let t = T - 1; t >= 0; t--) adv[t] = c = delta[t] + lambda * c;
  return {delta, adv, targets: adv.map((a, t) => a + v[t]), values: v};
}

// Monte Carlo and TD(0) learning of V(s1..s3) from the same episodes under a fixed policy.
export function learnValues(p, episodes, seed = 7, alpha = 0.1) {
  const batch = sampleBatch(p, episodes, seed), mc = {s1: 0, s2: 0, s3: 0}, td = {s1: 0, s2: 0, s3: 0};
  const history = [{episode: 0, mc: {...mc}, td: {...td}, length: 0}];
  for (const ep of batch) {
    const g = returnsToGo(ep.rewards);
    ep.states.forEach((s, t) => {
      const n = t + 1 < ep.states.length ? ep.states[t + 1] : null;
      td[s] += alpha * (ep.rewards[t] + (n ? td[n] : 0) - td[s]);
    });
    ep.states.forEach((s, t) => { mc[s] += alpha * (g[t] - mc[s]); });
    history.push({episode: history.length, mc: {...mc}, td: {...td}, length: ep.states.length});
  }
  return history;
}

// Importance weight of a whole episode when moving from pOld to pNew.
export function logWeight(ep, pOld, pNew) {
  let lw = 0;
  for (const a of ep.actions) lw += a ? Math.log(pNew / pOld) : Math.log((1 - pNew) / (1 - pOld));
  return lw;
}

// First-order surrogate with the old visit counts frozen. Because every cell shares p,
// sum_a pi_new(a) A_old(s,a) = (pNew - pOld) (A_right - A_left), and the surrogate is linear in pNew.
export function surrogate(pOld, pNew) {
  const e = exact(pOld);
  const slope = STATES.reduce((s, c) => s + e.visits[c] * (e.A[c][1] - e.A[c][0]), 0);
  return {J: exact(pNew).J, S: e.J + (pNew - pOld) * slope, slope};
}
export const klBern = (p, q) => p * Math.log(p / q) + (1 - p) * Math.log((1 - p) / (1 - q));

// Largest move along theta in the direction of the gradient whose KL(old || new) stays within budget.
export function trustStep(pOld, budget) {
  const dir = Math.sign(exact(pOld).gradient) || 1;
  let lo = 0, hi = 12;
  for (let i = 0; i < 80; i++) { const mid = (lo + hi) / 2; if (klBern(pOld, sigmoid(logit(pOld) + dir * mid)) <= budget) lo = mid; else hi = mid; }
  return sigmoid(logit(pOld) + dir * lo);
}

// Per-step records (action, frozen advantage) from a batch, with advantages from GAE on a given critic.
export function records(batch, critic, lambda = 1) {
  return batch.flatMap(ep => { const {adv} = gae(ep, s => critic[s] ?? 0, lambda); return ep.actions.map((a, t) => ({a, adv: adv[t]})); });
}
// Batch objective (per episode) and its derivative in theta, for a new probability p and old pOld.
export function batchObjective(data, nEpisodes, pOld, p, {clipped = false, eps = 0.2} = {}) {
  let value = 0, grad = 0;
  for (const {a, adv} of data) {
    const rho = a ? p / pOld : (1 - p) / (1 - pOld), dlog = a - p;
    const flat = clipped && ((adv > 0 && rho > 1 + eps) || (adv < 0 && rho < 1 - eps));
    value += clipped ? Math.min(rho * adv, Math.min(Math.max(rho, 1 - eps), 1 + eps) * adv) : rho * adv;
    if (!flat) grad += adv * rho * dlog;
  }
  return {value: value / nEpisodes, grad: grad / nEpisodes};
}
// Several gradient steps on one frozen batch. Returns the trajectory of the policy.
export function frozenOptimize(batch, pOld, {steps = 30, lr = 0.02, clipped = false, eps = 0.2, critic, lambda = 1} = {}) {
  const data = records(batch, critic ?? exact(pOld).V, lambda), history = [];
  let theta = logit(pOld);
  for (let k = 0; k <= steps; k++) {
    const p = sigmoid(theta), o = batchObjective(data, batch.length, pOld, p, {clipped, eps});
    history.push({step: k, p, J: exact(p).J, objective: o.value, kl: klBern(pOld, p), ratio: p / pOld});
    theta = Math.max(-9, Math.min(9, theta + lr * o.grad));
  }
  return history;
}

// Full training loop: collect, estimate advantages with a learned tabular critic, update.
// rule: 'one' (one gradient step per batch), 'reuse' (K unclipped steps), 'ppo' (K clipped steps).
export function train({rule = 'ppo', iterations = 40, batchSize = 8, seed = 1, lr = 0.02, steps = 10, lambda = 0.95, criticRate = 0.5, eps = 0.2} = {}) {
  const rng = random(seed), critic = {s1: 0, s2: 0, s3: 0};
  let p = P0; const history = [{iteration: 0, p, J: exact(p).J}];
  for (let it = 1; it <= iterations; it++) {
    const batch = Array.from({length: batchSize}, () => sampleEpisode(p, rng));
    const data = records(batch, critic, lambda), pOld = p;
    let theta = logit(p);
    const K = rule === 'one' ? 1 : steps;
    for (let k = 0; k < K; k++) {
      const o = batchObjective(data, batch.length, pOld, sigmoid(theta), {clipped: rule === 'ppo', eps});
      theta = Math.max(-9, Math.min(9, theta + lr * o.grad));
    }
    p = sigmoid(theta);
    const sums = {s1: [0, 0], s2: [0, 0], s3: [0, 0]};
    for (const ep of batch) { const {targets} = gae(ep, s => critic[s], lambda); ep.states.forEach((s, t) => { sums[s][0] += targets[t]; sums[s][1]++; }); }
    for (const s of STATES) if (sums[s][1]) critic[s] += criticRate * (sums[s][0] / sums[s][1] - critic[s]);
    history.push({iteration: it, p, J: exact(p).J});
  }
  return history;
}
