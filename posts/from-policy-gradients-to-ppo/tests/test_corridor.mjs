import assert from 'node:assert/strict';
import {P0, P_STAR, STATES, sigmoid, logit, exact, step, sampleBatch, returnsToGo, reinforceSample, gae, logWeight, surrogate, klBern, trustStep, frozenOptimize, train} from '../implementations/corridor.mjs';
const near = (a, b, tol = 1e-9) => assert.ok(Math.abs(a - b) <= tol, `${a} != ${b}`);

// Dynamics: wall at s1, swapped actions in s2.
assert.equal(step('s1', 0), 's1'); assert.equal(step('s1', 1), 's2');
assert.equal(step('s2', 0), 's3'); assert.equal(step('s2', 1), 's1');
assert.equal(step('s3', 0), 's2'); assert.equal(step('s3', 1), 'G');

// Exact values at p = 0.2 and the Bellman equations they must satisfy.
const e = exact(P0);
near(e.J, -22.5); near(e.V.s2, -17.5); near(e.V.s3, -15);
for (const s of STATES) {
  const next = a => { const n = step(s, a); return n === 'G' ? 0 : e.V[n]; };
  near(e.V[s], (1 - P0) * (-1 + next(0)) + P0 * (-1 + next(1)));
  near((1 - P0) * e.A[s][0] + P0 * e.A[s][1], 0);
}
near(e.visits.s1 + e.visits.s2 + e.visits.s3, 22.5);

// Gradient: finite differences in theta, and the per-cell decomposition.
const h = 1e-6, J = t => exact(sigmoid(t)).J;
near((J(logit(P0) + h) - J(logit(P0) - h)) / (2 * h), e.gradient, 1e-5);
near(STATES.reduce((s, c) => s + P0 * (1 - P0) * e.visits[c] * (e.A[c][1] - e.A[c][0]), 0), 15.5);
near(P_STAR, 2 - Math.SQRT2); near(exact(P_STAR).gradient, 0, 1e-9);

// Monte Carlo agrees with the exact gradient for every estimator (unbiasedness).
const batch = sampleBatch(P0, 40000, 5);
for (const opts of [{weight: 'full'}, {weight: 'togo'}, {baseline: -24}, {baseline: 'value'}]) {
  const xs = batch.map(ep => reinforceSample(ep, P0, opts)), m = xs.reduce((a, b) => a + b, 0) / xs.length;
  const sd = Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / xs.length);
  assert.ok(Math.abs(m - 15.5) < 4 * sd / Math.sqrt(xs.length), `${JSON.stringify(opts)} mean ${m}`);
}
near(-batch.reduce((s, ep) => s + ep.states.length, 0) / batch.length, -22.5, 0.4);

// GAE limits: lambda = 1 gives G_t - V(s_t); lambda = 0 gives the TD error; exact critic at lambda = 0 gives A exactly.
const ep = batch.find(x => x.states.length > 5), V = s => e.V[s];
gae(ep, V, 1).adv.forEach((a, t) => near(a, returnsToGo(ep.rewards)[t] - e.V[ep.states[t]]));
const g0 = gae(ep, V, 0); g0.adv.forEach((a, t) => near(a, g0.delta[t]));
g0.adv.forEach((a, t) => near(a, e.A[ep.states[t]][ep.actions[t]]));

// Importance weights, surrogate and trust region.
near(logWeight(ep, P0, P0), 0);
near(surrogate(P0, P0).S, e.J); near(surrogate(P0, 0.3).slope, e.dJdp);
near(klBern(0.2, 0.2), 0);
assert.ok(klBern(P0, trustStep(P0, 0.05)) <= 0.05 + 1e-9);

// Frozen batch: clipped and unclipped agree at the first step; unclipped runs away.
const fb = sampleBatch(P0, 8, 11), u = frozenOptimize(fb, P0, {lr: 0.03}), c = frozenOptimize(fb, P0, {lr: 0.03, clipped: true});
near(u[1].p, c[1].p); assert.ok(u.at(-1).p > 0.8 && c.at(-1).p < 0.3);

// Full loop is reproducible and PPO reaches the optimum region.
assert.deepEqual(train({rule: 'ppo', seed: 3}), train({rule: 'ppo', seed: 3}));
assert.ok(train({rule: 'ppo', seed: 3, lr: 0.02}).at(-1).J > -13);
console.log('Corridor: dynamics, exact values and Bellman checks, gradient (finite differences and per-cell sum), unbiased estimators, GAE limits, IS, surrogate, trust step, frozen batch and training loop passed.');
