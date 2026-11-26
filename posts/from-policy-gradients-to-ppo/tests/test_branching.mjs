import assert from 'node:assert/strict';
import {sigmoid,gae} from '../demos/math.mjs';
import {reference,logit,exact,paths,sampleBatch,returns,gradientSample,reinforce,moments,trueValues,advantages,learnValues,trajectoryWeight,surrogate,meanKL,records,objective,optimizeBatch,trainReference} from '../implementations/branching.mjs';
const near=(a,b,tol=1e-9)=>assert.ok(Math.abs(a-b)<tol,`${a} != ${b}`);
const perturb=(policy,i,h)=>({p:i===0?sigmoid(logit(policy.p)+h):policy.p,q:i===1?sigmoid(logit(policy.q)+h):policy.q});
for(const p of [.1,.2,.5,.85])for(const q of [.1,.35,.5,.9]){
  const policy={p,q},truth=exact(policy),all=paths(policy);
  near(all.reduce((s,t)=>s+t.prob,0),1);
  near(all.reduce((s,t)=>s+t.prob*returns(t.rewards)[0],0),truth.j);
  for(const full of [false,true]){
    const mean=all.reduce((sum,t)=>sum.map((x,i)=>x+t.prob*gradientSample(t,policy,{rewardToGo:!full})[i]),[0,0]);
    mean.forEach((x,i)=>near(x,truth.gradient[i]));
  }
  for(const b of [0,2,100])moments(policy,{}, {baseline:b}).mean.forEach((x,i)=>near(x,truth.gradient[i]));
  for(let i=0;i<2;i++)near((exact(perturb(policy,i,1e-5)).j-exact(perturb(policy,i,-1e-5)).j)/2e-5,truth.gradient[i],1e-8);
  for(const t of all){
    const v=trueValues(t,policy);
    advantages(t,v,1).adv.forEach((x,i)=>near(x,returns(t.rewards)[i]-v[i]));
    advantages(t,v,0).adv.forEach((x,i)=>near(x,t.rewards[i]+v[i+1]-v[i]));
  }
  for(const state of ['s0','s1']){
    const x=state==='s0'?p:q;
    near((1-x)*truth.advantages[state][0]+x*truth.advantages[state][1],0);
  }
}
near(exact(reference).j,1.2);
exact(reference).gradient.forEach((g,i)=>near(g,[.16,.4][i]));
const newPolicy={p:.9,q:.35},counterexample=surrogate(reference,newPolicy);
near(counterexample.j,.82);near(counterexample.s,1.66);near(counterexample.change,.46);
near(counterexample.j-exact(reference).j,-.38);
near(counterexample.j-counterexample.s,counterexample.interaction);
near(paths(reference).reduce((s,t)=>s+t.prob*trajectoryWeight(t,reference,newPolicy),0),1);
near(paths(reference).reduce((s,t)=>s+t.prob*trajectoryWeight(t,reference,newPolicy)*returns(t.rewards)[0],0),.82);
near(meanKL(reference,reference),0);
for(let i=0;i<2;i++)near((surrogate(reference,perturb(reference,i,1e-5)).s-surrogate(reference,perturb(reference,i,-1e-5)).s)/2e-5,exact(reference).gradient[i],1e-8);
const offset=moments(reference,{offset:100},{baseline:100});
offset.mean.forEach((x,i)=>near(x,exact(reference).gradient[i]));
assert.ok(offset.trace<moments(reference,{offset:100}).trace);
const full=moments(reference,{bonus:10},{rewardToGo:false});
const rtg=moments(reference,{bonus:10},{rewardToGo:true});
full.mean.forEach((x,i)=>near(x,rtg.mean[i]));
full.mean.forEach((x,i)=>near(x,exact(reference,{bonus:10}).gradient[i]));
near(full.covariance[1][1],7.84);near(rtg.covariance[1][1],.84);
for(const t of paths(reference,{delay:2})){
  assert.equal(t.states.length,t.rewards.length);
  const v=trueValues(t,reference);
  advantages(t,v,1).adv.forEach((x,i)=>near(x,returns(t.rewards)[i]-v[i]));
}
const batch=sampleBatch(reference,32,7),data=records(batch,reference);
assert.deepEqual(['safe','success','failure'].map(name=>sampleBatch(reference,16,3).filter(t=>t.outcome===name).length),[15,1,0]);
assert.deepEqual(batch,sampleBatch(reference,32,7));
for(const clipped of [false,true]){
  const current={p:.4,q:.35},o=objective(data,batch.length,reference,current,{clipped});
  for(let i=0;i<2;i++)near((objective(data,batch.length,reference,perturb(current,i,1e-5),{clipped}).value-objective(data,batch.length,reference,perturb(current,i,-1e-5),{clipped}).value)/2e-5,o.gradient[i],1e-8);
}
const learning=learnValues(40);
assert.equal(learning.length,41);
assert.deepEqual(learnValues(40),learning);
for(const clipped of [false,true]){
  const history=optimizeBatch(batch,reference,{clipped,lr:3});
  assert.ok(history.some(x=>x.maxRatio>1.2));
  for(const row of history){near(row.j,exact(row).j);assert.ok(Number.isFinite(row.kl));}
}
for(const algorithm of ['reinforce','baseline','td','gae','ppo']){
  const h=trainReference({algorithm,iterations:30});
  assert.equal(h.length,31);
  assert.ok(h.every(row=>row.j>=-2&&row.j<=6&&Object.values(row.values).every(Number.isFinite)));
}
console.log('Reference MDP: enumeration, logit finite differences, baseline moments, TD/GAE boundaries, exact IS, surrogate counterexample, objective gradients, reproducibility and all five training branches passed.');
