import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

// Exercise the real entry point against a small DOM fixture, without a browser.
class Element extends EventTarget {
  constructor(tagName) { super(); this.tagName = tagName; this.children = []; this.attributes = {}; this.dataset = {}; this.className = ''; this.value = ''; this.textContent = ''; }
  append(...nodes) { this.children.push(...nodes); }
  setAttribute(name, value) { this.attributes[name] = value; }
  set innerHTML(value) { this.html = value; this.children = []; }
  get innerHTML() { return this.html ?? ''; }
}
const source = await readFile(new URL('../index.qmd', import.meta.url), 'utf8');
const names = [...source.matchAll(/\{\.pg-demo data-demo="([^"]+)"\}/g)].map(m => m[1]);
assert.equal(names.length, 13);
assert.equal(new Set(names).size, names.length, 'each demonstration appears once');
const panels = names.map(name => { const el = new Element('div'); el.dataset.demo = name; el.className = 'pg-demo'; return el; });
const doc = {querySelectorAll: () => panels, createElement: tag => new Element(tag)};
const originalDocument = globalThis.document; globalThis.document = doc;
const find = (el, test) => { if (test(el)) return el; for (const child of el.children) { const r = find(child, test); if (r) return r; } };
const output = el => find(el, x => x.className === 'pg-output');
const control = (el, label) => find(el, x => x.attributes['aria-label'] === label);
const button = (el, label) => find(el, x => x.tagName === 'button' && x.textContent === label);
const change = (input, value) => { input.value = value; input.dispatchEvent(new Event(input.tagName === 'select' ? 'change' : 'input')); };
const valid = el => { assert.equal(el.dataset.ready, 'true', el.dataset.demo); assert.match(output(el).innerHTML, /<svg|pg-bars/); assert.doesNotMatch(output(el).innerHTML, /\b(?:NaN|Infinity|undefined)\b/, el.dataset.demo); };
try {
  const {demonstrations, mountDemos} = await import('../demos/explorers.mjs');
  assert.deepEqual(new Set(names), new Set(Object.keys(demonstrations)));
  for (const el of panels) {
    valid(el); const initial = output(el).innerHTML;
    for (const def of demonstrations[el.dataset.demo].controls) {
      const input = control(el, def.label);
      for (const value of def.options ?? [def.min, def.max]) { change(input, value); valid(el); }
      change(input, def.value);
    }
    button(el, 'Reset').dispatchEvent(new Event('click'));
    assert.equal(output(el).innerHTML, initial, `${el.dataset.demo}: reset restores the initial view`);
  }
  const get = name => panels.find(x => x.dataset.demo === name);
  assert.match(output(get('corridor')).innerHTML, /expected return <strong>-22\.5<\/strong>/);
  assert.match(output(get('credit')).innerHTML, /dJ\/dθ = <strong>15\.5<\/strong>/);
  assert.match(output(get('surrogate')).innerHTML, /surrogate <strong>14\.9<\/strong>, true return <strong>-11\.7<\/strong>/);
  const r = get('reinforce'), before = output(r).innerHTML;
  button(r, 'Resample').dispatchEvent(new Event('click')); assert.notEqual(output(r).innerHTML, before);
  const v = get('values'), v0 = output(v).innerHTML;
  button(v, 'Next episode').dispatchEvent(new Event('click')); assert.notEqual(output(v).innerHTML, v0);
  const counts = panels.map(x => x.children.length); mountDemos(doc);
  assert.deepEqual(panels.map(x => x.children.length), counts, 'mounting twice must not duplicate controls');
  console.log('Demo DOM fixture: all 13 panels, every control boundary and option, exact corridor outputs, resampling, reset, next episode and idempotent mounting passed.');
} finally { if (originalDocument === undefined) delete globalThis.document; else globalThis.document = originalDocument; }
