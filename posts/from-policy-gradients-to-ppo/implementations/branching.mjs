// Finite episodic reference problem, gamma=1. Shared by the page and Node experiments.
import {random,sigmoid,gae,clipObjective,clipDerivative,kl} from '../demos/math.mjs';
export const reference = Object.freeze({p:.2,q:.5});
export const logit = p=>Math.log(p/(1-p));
const add=(a,b)=>a.map((x,i)=>x+b[i]);
const scaled=(a,c)=>a.map(x=>x*c);
export function exact({p,q},{bonus=0,offset=0}={}) {
  const preference=8*q-3+bonus;
  return {j:1+offset+p*preference,gradient:[p*(1-p)*preference,8*p*q*(1-q)],
    values:{s0:1+offset+p*preference,s1:8*q-2+offset},
    advantages:{s0:[-p*preference,(1-p)*preference],s1:[-8*q,8*(1-q)]}};
}
export function paths({p,q},{bonus=0,offset=0,delay=0}={}) {
  const make=(success,prob)=>{
    const outcome=success?'success':'failure',reward=(success?6:-2)+offset;
    const waits=Array.from({length:delay},(_,i)=>`${outcome}_wait${i+1}`);
    return {outcome,prob,states:['s0','s1',...waits],actions:[1,+success,...waits.map(()=>0)],
      rewards:[bonus,...Array(delay).fill(0),reward]};
  };
  return [{outcome:'safe',prob:1-p,states:['s0'],actions:[0],rewards:[1+offset]},
    make(true,p*q),make(false,p*(1-q))];
}
export function sampleBatch(policy,n=32,seed=7,options={}) {
  const rng=typeof seed==='function'?seed:random(seed),all=paths(policy,options);
  return Array.from({length:n},()=>{
    const u=rng();
    return all[u<all[0].prob?0:u<all[0].prob+all[1].prob?1:2];
  });
}
export function returns(rewards) {
  let carry=0;
  return rewards.map((_,i)=>i).reverse().map(i=>carry+=rewards[i]).reverse();
}
export function score(state,action,{p,q}) {
  return state==='s0'?[action-p,0]:state==='s1'?[0,action-q]:[0,0];
}
export function probability(state,action,{p,q}) {
  if(state!=='s0'&&state!=='s1')return 1;
  const x=state==='s0'?p:q;
  return action?x:1-x;
}
export function gradientSample(trajectory,policy,{baseline=()=>0,rewardToGo=true}={}) {
  const g=returns(trajectory.rewards);
  const b=typeof baseline==='function'?baseline:()=>baseline;
  return trajectory.states.reduce((sum,state,t)=>add(sum,
    scaled(score(state,trajectory.actions[t],policy),(rewardToGo?g[t]:g[0])-b(state))),[0,0]);
}
export function reinforce(batch,policy,options={}) {
  return scaled(batch.reduce((sum,t)=>add(sum,gradientSample(t,policy,options)),[0,0]),1/batch.length);
}
export function moments(policy,environment={},estimator={}) {
  const samples=paths(policy,environment).map(t=>({prob:t.prob,g:gradientSample(t,policy,estimator)}));
  const mean=samples.reduce((s,t)=>add(s,scaled(t.g,t.prob)),[0,0]);
  const covariance=mean.map((_,i)=>mean.map((_,j)=>samples.reduce((s,t)=>s+t.prob*(t.g[i]-mean[i])*(t.g[j]-mean[j]),0)));
  return {mean,covariance,trace:covariance[0][0]+covariance[1][1],samples};
}
export function trueValues(trajectory,policy,environment={}) {
  const v=exact(policy,environment).values;
  return [...trajectory.states.map(state=>v[state]??trajectory.rewards.at(-1)),0];
}
export const advantages=(trajectory,values,lambda=1)=>gae(trajectory.rewards,values,1,lambda);
export function learnValues(episodes=30,seed=7,alpha=.15) {
  const batch=sampleBatch(reference,episodes,seed),mc={s0:0,s1:0},td={s0:0,s1:0};
  const history=[{episode:0,mc:{...mc},td:{...td}}];
  for(const trajectory of batch){
    const g=returns(trajectory.rewards);
    const updates=[];
    trajectory.states.forEach((state,t)=>{
      const next=trajectory.states[t+1];
      const before=td[state],reward=trajectory.rewards[t],bootstrap=next?td[next]:0;
      td[state]+=alpha*(reward+bootstrap-before);
      updates.push({state,reward,bootstrap,before,after:td[state]});
    });
    trajectory.states.forEach((state,t)=>{mc[state]+=alpha*(g[t]-mc[state]);});
    history.push({episode:history.length,mc:{...mc},td:{...td},outcome:trajectory.outcome,updates});
  }
  return history;
}
export function trajectoryWeight(trajectory,oldPolicy,newPolicy) {
  return trajectory.states.reduce((w,state,t)=>w*probability(state,trajectory.actions[t],newPolicy)/probability(state,trajectory.actions[t],oldPolicy),1);
}
export function surrogate(oldPolicy,newPolicy) {
  const {p:p0,q:q0}=oldPolicy,{p,q}=newPolicy;
  const change=(p-p0)*(8*q0-3)+8*p0*(q-q0);
  return {j:exact(newPolicy).j,s:exact(oldPolicy).j+change,change,
    interaction:8*(p-p0)*(q-q0),visits:[1,p]};
}
export function meanKL(oldPolicy,newPolicy) {
  const bern=(a,b)=>kl([a,1-a],[b,1-b]);
  return (bern(oldPolicy.p,newPolicy.p)+oldPolicy.p*bern(oldPolicy.q,newPolicy.q))/(1+oldPolicy.p);
}
// Restrict a proposed probability path, not a full two-dimensional TRPO solve.
export function restrictProposal(oldPolicy,proposal,budget) {
  const at=t=>({p:oldPolicy.p+t*(proposal.p-oldPolicy.p),q:oldPolicy.q+t*(proposal.q-oldPolicy.q)});
  let low=0,high=1;
  for(let i=0;i<60;i++){
    const mid=(low+high)/2;
    if(meanKL(oldPolicy,at(mid))<=budget)low=mid;else high=mid;
  }
  return {fraction:low,policy:at(low),kl:meanKL(oldPolicy,at(low))};
}
export function records(batch,policy,{mode='exact',values={s0:3,s1:10},lambda=1}={}) {
  const truth=exact(policy).advantages;
  return batch.flatMap(trajectory=>{
    const v=[...trajectory.states.map(s=>values[s]??0),0];
    const a=advantages(trajectory,v,lambda).adv;
    return trajectory.states.map((state,t)=>({state,action:trajectory.actions[t],
      advantage:mode==='exact'?truth[state]?.[trajectory.actions[t]]??0:a[t]}));
  });
}
export function objective(data,nEpisodes,oldPolicy,policy,{clipped=false,epsilon=.2}={}) {
  let value=0,gradient=[0,0];
  for(const {state,action,advantage} of data){
    const rho=probability(state,action,policy)/probability(state,action,oldPolicy);
    value+=clipped?clipObjective(rho,advantage,epsilon):rho*advantage;
    const derivative=clipped?clipDerivative(rho,advantage,epsilon):advantage;
    gradient=add(gradient,scaled(score(state,action,policy),derivative*rho));
  }
  return {value:value/nEpisodes,gradient:scaled(gradient,1/nEpisodes)};
}
export function optimizeBatch(batch,oldPolicy,{steps=40,lr=1.2,clipped=false,epsilon=.2,mode='imperfect',critic={s0:3,s1:10},frozenRecords}={}) {
  const data=frozenRecords??records(batch,oldPolicy,{mode,values:critic});
  let theta=[logit(oldPolicy.p),logit(oldPolicy.q)],history=[];
  const initial=objective(data,batch.length,oldPolicy,oldPolicy,{clipped,epsilon}).value;
  const initialUnclipped=objective(data,batch.length,oldPolicy,oldPolicy).value;
  for(let step=0;step<=steps;step++){
    const policy={p:sigmoid(theta[0]),q:sigmoid(theta[1])};
    const o=objective(data,batch.length,oldPolicy,policy,{clipped,epsilon});
    const ratios=['s0','s1'].flatMap(s=>[0,1].map(a=>probability(s,a,policy)/probability(s,a,oldPolicy)));
    history.push({step,...policy,j:exact(policy).j,objective:o.value-initial,
      surrogate:objective(data,batch.length,oldPolicy,policy).value-initialUnclipped,
      kl:meanKL(oldPolicy,policy),maxRatio:Math.max(...ratios)});
    theta=theta.map((t,i)=>Math.max(-18,Math.min(18,t+lr*o.gradient[i])));
  }
  return history;
}
// `clip:false` with algorithm 'ppo' reuses each batch for ppoSteps unclipped steps.
export function trainReference({algorithm='td',iterations=100,batchSize=32,seed=7,lr=.15,criticRate=.3,ppoSteps=4,clip=true}={}) {
  if(!['reinforce','baseline','td','gae','ppo'].includes(algorithm))throw new Error('Unknown algorithm');
  const rng=random(seed),values={s0:0,s1:0};
  let policy={...reference};const history=[{iteration:0,...policy,j:exact(policy).j,values:{...values}}];
  for(let iteration=1;iteration<=iterations;iteration++){
    const batch=sampleBatch(policy,batchSize,rng),oldValues={...values};
    let data;
    if(algorithm==='reinforce'||algorithm==='baseline'){
      data=batch.flatMap(t=>{const g=returns(t.rewards);return t.states.map((state,i)=>({state,action:t.actions[i],advantage:g[i]-(algorithm==='baseline'?oldValues[state]:0)}));});
    }else data=records(batch,policy,{mode:'estimated',values:oldValues,lambda:algorithm==='td'?0:.95});
    if(algorithm==='ppo')policy=(({p,q})=>({p,q}))(optimizeBatch(batch,policy,{steps:ppoSteps,lr,clipped:clip,frozenRecords:data}).at(-1));
    else{
      const g=objective(data,batch.length,policy,policy).gradient;
      policy={p:sigmoid(logit(policy.p)+lr*g[0]),q:sigmoid(logit(policy.q)+lr*g[1])};
    }
    if(algorithm!=='reinforce'){
      const labels={s0:[],s1:[]};
      for(const t of batch){
        const targets=algorithm==='baseline'?returns(t.rewards):advantages(t,[...t.states.map(s=>oldValues[s]),0],algorithm==='td'?0:.95).targets;
        t.states.forEach((s,i)=>labels[s].push(targets[i]));
      }
      for(const s of ['s0','s1'])if(labels[s].length)values[s]+=criticRate*(labels[s].reduce((a,b)=>a+b,0)/labels[s].length-values[s]);
    }
    history.push({iteration,...policy,j:exact(policy).j,values:{...values}});
  }
  return history;
}
