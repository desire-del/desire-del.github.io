import assert from 'node:assert/strict';
import {bandit,gae,kl,clipObjective,clipDerivative,random} from '../demos/math.mjs';
const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-9,`${a} != ${b}`);
for(const p of [.1,.5,.8]){
  const b=bandit(p,100,101);near(b.g,p*(1-p));
  near(bandit(p,100,101,b.optimal).variance,0);
  for(const baseline of [0,100.5,201]){const x=bandit(p,100,101,baseline);near((1-p)*x.x0+p*x.x1,x.g);}
}
const g=gae([1,2,4],[4,3,2,0],.9,.8);
g.adv.forEach((x,i)=>near(x,[1.3128,2.24,2][i]));
for(const a of [-2,0,2])for(const rho of [.3,.9,1.1,1.7]){
  const e=.2,h=1e-6;
  const numerical=(clipObjective(rho+h,a,e)-clipObjective(rho-h,a,e))/(2*h);
  assert.ok(Math.abs(numerical-clipDerivative(rho,a,e))<1e-8);
}
near(kl([.5,.5],[.5,.5]),0);
const r1=random(7),r2=random(7);for(let i=0;i<100;i++)near(r1(),r2());
console.log('Browser math: bandits, baseline moments, GAE, clipping finite differences, KL, seeded RNG passed.');
await import('./test_branching.mjs');
await import('./test_demo_initialization.mjs');
