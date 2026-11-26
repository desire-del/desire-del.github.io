import {mkdir,writeFile} from 'node:fs/promises';
import {reference,exact,paths,sampleBatch,reinforce,moments,trueValues,advantages,surrogate,optimizeBatch,trainReference} from '../implementations/branching.mjs';
const folder=new URL('./results/branching/',import.meta.url);
await mkdir(folder,{recursive:true});
const config={gamma:1,policy:reference,fresh:{seed:7,iterations:100,batchSize:32,lr:.15,criticRate:.3,ppoSteps:4},
  frozen:{seed:3,episodes:16,steps:40,lr:1.2,epsilon:.2,critic:{s0:3,s1:10}},node:process.version};
const frozenBatch=sampleBatch(reference,16,config.frozen.seed);
const outcomes=Object.fromEntries(['safe','success','failure'].map(name=>[name,frozenBatch.filter(t=>t.outcome===name).length]));
const training=Object.fromEntries(['reinforce','baseline','td','gae','ppo'].map(algorithm=>[algorithm,trainReference({algorithm,...config.fresh})]));
const frozen=Object.fromEntries([false,true].map(clipped=>[clipped?'ppo':'unclipped',optimizeBatch(frozenBatch,reference,{clipped,...config.frozen})]));
const gae=[];
for(const critic of ['exact','imperfect'])for(let i=0;i<=20;i++){
  const lambda=i/20;
  const estimates=paths(reference,{delay:2}).filter(t=>t.outcome!=='safe').map(t=>{
    const values=critic==='exact'?trueValues(t,reference):[3,1,1,2,0];
    return advantages(t,values,lambda).adv[0];
  });
  const average=(estimates[0]+estimates[1])/2,variance=estimates.reduce((s,a)=>s+(a-average)**2,0)/2;
  gae.push({critic,lambda,conditionalMean:average,bias:average-.8,variance,mse:variance+(average-.8)**2});
}
const result={config,exact:exact(reference),counterexample:surrogate(reference,{p:.9,q:.35}),
  moments:{entry10Full:moments(reference,{bonus:10},{rewardToGo:false}),entry10Rtg:moments(reference,{bonus:10}),
    shiftedRaw:moments(reference,{offset:100}),shiftedCentered:moments(reference,{offset:100},{baseline:100})},
  sampledGradients:Array.from({length:160},(_,i)=>reinforce(sampleBatch(reference,16,7+i),reference)),
  frozenBatchOutcomes:outcomes,gae,training,frozen};
await writeFile(new URL('reference.json',folder),JSON.stringify(result,null,2)+'\n');

const colors=['#365f8c','#326f45','#a7433d','#216b70','#7352a0'];
const escape=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;');
function panel(data,{top,title,labels,xkey,ymin,ymax,xmax}){
  const X=x=>85+x/xmax*610,Y=y=>top+235-(y-ymin)/(ymax-ymin)*145;
  let s=`<text x="85" y="${top+22}" font-size="20" font-weight="600">${escape(title)}</text>`;
  labels.forEach((name,i)=>{s+=`<text x="${85+(i%3)*200}" y="${top+49+Math.floor(i/3)*23}" fill="${colors[i]}" font-size="16">${escape(name)}</text>`;});
  s+=`<path d="M85 ${top+90}V${top+235}H695" stroke="#555" fill="none"/>`;
  for(let i=0;i<=4;i++){
    const y=ymin+(ymax-ymin)*i/4,x=xmax*i/4;
    s+=`<path d="M85 ${Y(y)}H695" stroke="#dde2e7"/><text x="73" y="${Y(y)+5}" text-anchor="end" font-size="15">${Number(y.toFixed(2))}</text><text x="${X(x)}" y="${top+258}" text-anchor="middle" font-size="15">${x}</text>`;
  }
  data.forEach((rows,i)=>{s+=`<path d="${rows.map((r,k)=>`${k?'L':'M'}${X(r[xkey])},${Y(r.j)}`).join(' ')}" fill="none" stroke="${colors[i]}" stroke-width="2.5" ${i%2?'stroke-dasharray="6 3"':''}/>`;});
  s+=`<text x="390" y="${top+285}" text-anchor="middle" font-size="16">${xkey==='iteration'?'Collection / update iteration':'Gradient step on the same batch'}</text>`;
  return s;
}
const svg=`<svg xmlns="http://www.w3.org/2000/svg" width="760" height="640" viewBox="0 0 760 640"><title>Measured updates on the same branching MDP</title><rect width="760" height="640" fill="#f7f8fa"/><g font-family="Arial,sans-serif" fill="#252a31">
<text x="85" y="27" font-size="16">Exact expected return J, calculated from each recorded policy</text>
${panel(Object.values(training),{top:40,title:'Fresh batches · seed 7',labels:['REINFORCE','Baseline','TD actor-critic','GAE','PPO-Clip'],xkey:'iteration',ymin:0,ymax:6,xmax:100})}
${panel([frozen.unclipped,frozen.ppo],{top:345,title:'Frozen batch · imperfect critic · seed 3',labels:['Unclipped','PPO-Clip'],xkey:'step',ymin:-2,ymax:2,xmax:40})}
</g></svg>`;
await writeFile(new URL('../figures/experimental/branching-study.svg',import.meta.url),svg);
console.log('Saved reference.json and branching-study.svg.');
console.log(JSON.stringify({truth:result.exact,counterexample:result.counterexample,outcomes,
  freshFinal:Object.fromEntries(Object.entries(training).map(([name,h])=>[name,h.at(-1).j])),
  frozenFinal:Object.fromEntries(Object.entries(frozen).map(([name,h])=>[name,h.at(-1).j]))},null,2));
