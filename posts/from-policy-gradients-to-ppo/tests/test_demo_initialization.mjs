import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

// Exercise the real entry point against a small DOM fixture, without a browser.
// The math-only tests cannot catch syntax or initialization failures in this file.
class Element extends EventTarget {
  constructor(tagName) {
    super();
    this.tagName=tagName;
    this.children=[];
    this.attributes={};
    this.dataset={};
    this.className='';
    this.value='';
    this.textContent='';
  }
  append(...nodes) { this.children.push(...nodes); }
  setAttribute(name,value) { this.attributes[name]=value; }
  set innerHTML(value) { this.html=value; this.children=[]; }
  get innerHTML() { return this.html ?? ''; }
}
const source=await readFile(new URL('../index.qmd',import.meta.url),'utf8');
const names=[...source.matchAll(/\{\.pg-demo data-demo="([^"]+)"\}/g)].map(m=>m[1]);
assert.equal(names.length,12);
const panels=names.map(name=>{const el=new Element('div');el.dataset.demo=name;el.className='pg-demo';return el;});
const doc={querySelectorAll:()=>panels,createElement:tag=>new Element(tag)};
const originalDocument=globalThis.document;
globalThis.document=doc;
const find=(el,test)=>{if(test(el))return el;for(const child of el.children){const result=find(child,test);if(result)return result;}};
const output=el=>find(el,x=>x.className==='pg-output');
const control=(el,label)=>find(el,x=>x.attributes['aria-label']===label);
const button=(el,label)=>find(el,x=>x.tagName==='button'&&x.textContent===label);
function change(input,value){input.value=value;input.dispatchEvent(new Event(input.tagName==='select'?'change':'input'));}
function valid(el){
  assert.equal(el.dataset.ready,'true',el.dataset.demo);
  assert.match(output(el).innerHTML,/<svg|pg-contributions/);
  assert.doesNotMatch(output(el).innerHTML,/\b(?:NaN|Infinity|undefined)\b/);
}
try{
  const {demonstrations,mountDemos}=await import('../demos/explorers.mjs');
  assert.deepEqual(new Set(names),new Set(Object.keys(demonstrations)));
  for(const el of panels){
    valid(el);const initial=output(el).innerHTML;
    for(const def of demonstrations[el.dataset.demo].controls){
      const input=control(el,def.label);
      for(const value of def.options??[def.min,def.max]){change(input,value);valid(el);}
      change(input,def.value);
    }
    button(el,'Reset').dispatchEvent(new Event('click'));
    assert.equal(output(el).innerHTML,initial,`${el.dataset.demo}: seeded reset`);
  }
  const mdp=panels.find(x=>x.dataset.demo==='mdp');
  change(control(mdp,'Risky choice p'),.9);change(control(mdp,'Success choice q'),.35);
  assert.match(output(mdp).innerHTML,/<strong>0\.82<\/strong>/);
  const rtg=panels.find(x=>x.dataset.demo==='rtg');
  change(control(rtg,'Reward before s₁'),0);
  assert.match(output(rtg).innerHTML,/0\.026 and 0\.026/);
  const gae=panels.find(x=>x.dataset.demo==='gae');
  change(control(gae,'Trace λ'),0);assert.match(output(gae).innerHTML,/Â₀=-2/);
  change(control(gae,'Trace λ'),1);assert.match(output(gae).innerHTML,/Â₀=3/);
  const values=panels.find(x=>x.dataset.demo==='values');
  const initialValues=output(values).innerHTML;
  button(values,'Next episode').dispatchEvent(new Event('click'));
  assert.notEqual(output(values).innerHTML,initialValues);
  const r=panels.find(x=>x.dataset.demo==='reinforce'),initialSample=output(r).innerHTML;
  button(r,'Resample').dispatchEvent(new Event('click'));assert.notEqual(output(r).innerHTML,initialSample);
  button(r,'Reset').dispatchEvent(new Event('click'));assert.equal(output(r).innerHTML,initialSample);
  const childCounts=panels.map(x=>x.children.length);mountDemos(doc);
  assert.deepEqual(panels.map(x=>x.children.length),childCounts,'mounting twice must not duplicate controls');
  console.log('Demo DOM fixture: all 12 panels, every control boundary and select option, exact MDP/RTG/GAE outputs, resampling, reset, next episode and idempotent mounting passed.');
}finally{if(originalDocument===undefined)delete globalThis.document;else globalThis.document=originalDocument;}
