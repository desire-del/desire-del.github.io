// Calls behind each browser demonstration, in reading order. Run: node implementations/walkthrough.mjs
import {reference, exact, sampleBatch, reinforce} from './branching.mjs';

const batch = sampleBatch(reference, 32, 7); // policy p=.2, q=.5; seed 7
const sampledGradient = reinforce(batch, reference);
const exactGradient = exact(reference).gradient;

const shifted = sampleBatch(reference, 32, 7, {offset: 100});
const raw = reinforce(shifted, reference);
const centered = reinforce(shifted, reference, {baseline: 100});

import {returns, advantages, trainReference} from './branching.mjs';
const journey = batch.find(t => t.outcome !== 'safe') ?? batch[0];
const critic = {s0: 1, s1: 1}; // fixed predictions before fitting this batch
const values = [...journey.states.map(s => critic[s]), 0];
const mcSignal = returns(journey.rewards).map((g, t) => g - values[t]);
const tdSignal = advantages(journey, values, 0).adv;
const gaeSignal = advantages(journey, values, 0.8).adv;

import {trajectoryWeight} from './branching.mjs';
const proposal = {p: 0.9, q: 0.35};
const estimatedReturn = batch.reduce((sum, t) => sum +
  trajectoryWeight(t, reference, proposal) * returns(t.rewards)[0], 0) / batch.length;

import {optimizeBatch} from './branching.mjs';
const frozenBatch = sampleBatch(reference, 16, 3);
const settings = {steps: 40, lr: 1.2, mode: 'imperfect'};
const unclipped = optimizeBatch(frozenBatch, reference, settings);
const clipped = optimizeBatch(frozenBatch, reference, {...settings, clipped: true});
console.log({exactGradient, sampledGradient, mcSignal, tdSignal, gaeSignal, estimatedReturn, finalUnclipped: unclipped.at(-1), finalClipped: clipped.at(-1)});
