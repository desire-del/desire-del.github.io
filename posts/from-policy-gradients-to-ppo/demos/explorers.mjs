import {mean,clipObjective,clipDerivative} from './math.mjs';
import {reference,exact,paths,sampleBatch,returns,reinforce,moments,trueValues,advantages,learnValues,trajectoryWeight,surrogate,meanKL,restrictProposal,optimizeBatch} from '../implementations/branching.mjs';
const blue='var(--pg-blue)',green='var(--pg-green)',red='var(--pg-red)',amber='var(--pg-ochre)';
const fmt=x=>Number.isFinite(x)?Number(x.toFixed(3)).toString():'not defined';
const range=(name,label,min,max,step,value)=>({name,label,min,max,step,value});
const choice=(name,label,options,value)=>({name,label,options,value});
const table=(head,rows)=>`<div class="pg-table"><table><thead><tr>${head.map(s=>`<th scope="col">${s}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(v=>`<td>${typeof v==='number'?fmt(v):v}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const line=(name,points,color=blue,dashed=false)=>({name,points,color,dashed});
function plot(lines,xlabel,ylabel,{vertical=[],horizontal=[],shade}={}) {
  const pts=lines.flatMap(l=>l.points),xs=[...pts.map(p=>p[0]),...vertical],ys=pts.map(p=>p[1]);
  let xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(0,...ys,...horizontal),ymax=Math.max(...ys,...horizontal);
  if(xmin===xmax)xmax=xmin+1;if(ymin===ymax)ymax=ymin+1;
  const pad=(ymax-ymin)*.1;ymin-=pad;ymax+=pad;
  const X=x=>65+(x-xmin)/(xmax-xmin)*465,Y=y=>225-(y-ymin)/(ymax-ymin)*185;
  let svg=`<svg class="pg-plot" viewBox="0 0 560 280" role="img" aria-label="${ylabel} against ${xlabel}"><title>${ylabel} against ${xlabel}</title>`;
  if(shade)svg+=`<rect x="${X(shade[0])}" y="40" width="${X(shade[1])-X(shade[0])}" height="185" fill="${amber}" opacity=".1"/>`;
  svg+='<path class="axis" fill="none" d="M65 40V225H530"/>';
  for(let i=0;i<=4;i++){const x=xmin+(xmax-xmin)*i/4,y=ymin+(ymax-ymin)*i/4;svg+=`<text x="${X(x)}" y="248" text-anchor="middle">${fmt(x)}</text><text x="57" y="${Y(y)+5}" text-anchor="end">${fmt(y)}</text>`;}
  for(const x of vertical)svg+=`<path class="axis" stroke-dasharray="3 4" d="M${X(x)} 40V225"/>`;
  for(const y of horizontal)svg+=`<path class="axis" stroke-dasharray="3 4" d="M65 ${Y(y)}H530"/>`;
  for(const l of lines)svg+=`<path fill="none" stroke="${l.color}" stroke-width="2.7" ${l.dashed?'stroke-dasharray="6 4"':''} d="${l.points.map((p,i)=>`${i?'L':'M'}${X(p[0])},${Y(p[1])}`).join(' ')}"/>`;
  svg+=`<text x="300" y="275" text-anchor="middle">${xlabel}</text><text x="65" y="22">${ylabel}</text></svg>`;
  return `<div class="pg-chart">${svg}</div><div class="pg-legend">${lines.map(l=>`<span style="color:${l.color}">${l.name}${l.dashed?' · dashed':''}</span>`).join('')}</div>`;
}
function diagram({p,q},{bonus=0,offset=0,values,old,active=[]}={}) {
  const edge=(d,w)=>`<path d="${d}" fill="none" stroke="${blue}" stroke-width="${1.5+6*w}"/>`;
  return `<div class="pg-chart"><svg class="pg-mdp" viewBox="0 0 560 220" role="img" aria-label="s0: safe ${fmt(1-p)} or risky ${fmt(p)}. s1: success ${fmt(q)} or failure ${fmt(1-q)}."><title>Safe +1, or s1 then +6 or −2</title>
  ${edge('M78 100L230 38',1-p)}${edge('M78 115L262 135',p)}${edge('M300 125L466 75',p*q)}${edge('M300 145L466 185',p*(1-q))}
  <circle class="${active.includes('s0')?'pg-node-updated':''}" cx="55" cy="110" r="25" fill="var(--bs-body-bg)" stroke="currentColor"/><text x="55" y="116" text-anchor="middle">s₀</text>
  <circle class="${active.includes('s1')?'pg-node-updated':''}" cx="280" cy="135" r="25" fill="var(--bs-body-bg)" stroke="currentColor"/><text x="280" y="141" text-anchor="middle">s₁</text>
  <text x="238" y="35">safe +${fmt(1+offset)}</text><text x="474" y="77">+${fmt(6+offset)}</text><text x="474" y="190">${fmt(-2+offset)}</text>
  <text x="105" y="55">safe: ${fmt(1-p)}</text><text x="105" y="147">p = ${fmt(p)}${bonus?`, r=${fmt(bonus)}`:', r=0'}</text>
  <text x="338" y="82">q = ${fmt(q)}</text><text x="338" y="181">1−q = ${fmt(1-q)}</text>
  <text x="55" y="170" text-anchor="middle">${values?`V=${fmt(values.s0)}`:'start'}</text>
  <text x="280" y="205" text-anchor="middle">${values?`V=${fmt(values.s1)} · `:''}visited ${fmt(100*p)}%${old?` (old ${fmt(100*old.p)}%)`:''}</text></svg></div>`;
}
function histogramSets(samples,names,colors) {
  const all=samples.flat(),low=Math.min(...all),high=Math.max(...all),width=Math.max(high-low,.01),bins=24;
  return samples.map((xs,k)=>{const counts=Array(bins).fill(0);xs.forEach(x=>counts[Math.min(bins-1,Math.floor((x-low)/width*bins))]++);return line(names[k],counts.map((n,i)=>[low+(i+.5)*width/bins,n/xs.length]),colors[k],k===0&&samples.length>1);});
}
// A shared horizontal scale keeps paired estimates comparable without binning away
// the narrow distribution after centering. Vertical jitter only separates dots.
function pairedEstimates(samples,names,truth) {
  const bound=Math.max(1,...samples.flat().map(Math.abs))*1.08;
  const X=x=>300+x/bound*230;
  return `<div class="pg-chart"><svg class="pg-plot" viewBox="0 0 560 240" role="img" aria-label="Paired batch gradient estimates; dashed line marks exact expectation ${fmt(truth)}.">
  <title>Same batches, same horizontal scale</title>
  <path class="axis" stroke-dasharray="4 4" d="M${X(truth)} 35V190"/>
  <text x="${X(truth)+6}" y="24">Exact mean ${fmt(truth)}</text>
  ${samples.map((xs,k)=>`<text x="65" y="${58+k*83}">${names[k]}</text>${xs.map((x,i)=>`<circle cx="${X(x)}" cy="${83+k*83+(i%9-4)*2}" r="2.5" fill="${k?blue:red}" opacity=".4"/>`).join('')}`).join('')}
  <path class="axis" d="M70 195H530"/>
  ${[-bound,0,bound].map(x=>`<text x="${X(x)}" y="216" text-anchor="middle">${fmt(x)}</text>`).join('')}
  <text x="300" y="238" text-anchor="middle">?? gradient estimate ? each dot is one batch</text></svg></div>`;
}
function scatter(points,truth) {
  // Fixed axes reveal concentration as N changes instead of rescaling it away.
  const x0=-1.8,x1=5.2,y0=-.2,y1=3.3;
  const X=x=>65+(x-x0)/(x1-x0)*465,Y=y=>225-(y-y0)/(y1-y0)*180;
  return `<div class="pg-chart"><svg class="pg-plot" viewBox="0 0 560 280" role="img" aria-label="Two-dimensional sampled gradients; a cross marks the exact gradient."><title>Each dot is a sampled gradient; the cross is exact.</title><path class="axis" fill="none" d="M65 40V225H530"/>
  ${points.map(p=>`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="3" fill="${blue}" opacity=".35"/>`).join('')}
  <path d="M${X(truth[0])-7} ${Y(truth[1])}h14M${X(truth[0])} ${Y(truth[1])-7}v14" stroke="${red}" stroke-width="3"/>
  <text x="65" y="22">θ₁ gradient · exact ${fmt(truth[1])}</text><text x="300" y="275" text-anchor="middle">θ₀ gradient · exact ${fmt(truth[0])}</text><text x="65" y="247">${fmt(x0)}</text><text x="530" y="247" text-anchor="end">${fmt(x1)}</text></svg></div>`;
}
const sampleGradients=(n,seed,env={},estimator={})=>Array.from({length:160},(_,i)=>reinforce(sampleBatch(reference,n,seed+i,env),reference,estimator));
const proposed={p:.9,q:.35};
function surrogateLines(candidate) {
  const grid=Array.from({length:61},(_,i)=>i/60),at=t=>({p:reference.p+t*(candidate.p-reference.p),q:reference.q+t*(candidate.q-reference.q)});
  return [line('True return',grid.map(t=>[t,exact(at(t)).j]),blue),line('Old-occupancy surrogate',grid.map(t=>[t,surrogate(reference,at(t)).s]),red,true)];
}
export const demonstrations={
  mdp:{title:'Three possible journeys',controls:[range('p','Risky choice p',.05,.95,.01,.2),range('q','Success choice q',.05,.95,.01,.5)],render(c){return diagram(c)+`<p>Exact expected return <strong>${fmt(exact(c).j)}</strong>. Every episode visits s₀; ${fmt(100*c.p)}% reach s₁.</p>`;}},
  reinforce:{title:'An unbiased estimate can point the wrong way',controls:[range('n','Trajectories per estimate',1,128,1,16)],resample:true,render(c,seed){return scatter(sampleGradients(c.n,seed),exact(reference).gradient)+`<p>160 independent batches of ${c.n} trajectories. The cross stays at the exact gradient (0.16, 0.4).</p>`;}},
  rtg:{title:'An earlier reward adds noise to a later decision',controls:[range('bonus','Reward before s₁',0,15,1,10)],render(c,seed){
    const env={bonus:c.bonus},full=sampleGradients(32,seed,env,{rewardToGo:false}).map(g=>g[1]),rtg=sampleGradients(32,seed,env).map(g=>g[1]);
    return plot(histogramSets([full,rtg],['Full return','Reward-to-go'],[red,blue]),'θ₁ gradient estimate','Relative frequency',{vertical:[.4]})+`<p>Same trajectories; exact mean <strong>0.4</strong>. Exact batch variances: ${fmt(moments(reference,env,{rewardToGo:false}).covariance[1][1]/32)} and ${fmt(moments(reference,env).covariance[1][1]/32)}.</p>`;
  }},
  baseline:{title:'Remove a common reward level',controls:[range('b','Baseline b',0,105,.5,100)],render(c,seed){
    const raw=sampleGradients(32,seed,{offset:100}).map(g=>g[0]),centered=sampleGradients(32,seed,{offset:100},{baseline:c.b}).map(g=>g[0]);
    return plot(histogramSets([raw,centered],['No baseline','Subtract b'],[red,blue]),'θ₀ gradient estimate','Relative frequency',{vertical:[.16]})+`<p>Every terminal reward has +100 added. Exact mean <strong>0.16</strong>; exact centered variance ${fmt(moments(reference,{offset:100},{baseline:c.b}).covariance[0][0]/32)} per batch of 32.</p>`;
  }},
  values:{title:'Learn the values of s₀ and s₁',controls:[range('episodes','Episodes observed',0,160,1,25)],next:'episodes',render(c){
    const history=learnValues(c.episodes),last=history.at(-1),truth=exact(reference).values;
    return diagram(reference,{values:last.td,active:last.outcome?last.outcome==='safe'?['s0']:['s0','s1']:[]})+plot([line('Monte Carlo V(s₀)',history.map(x=>[x.episode,x.mc.s0]),red,true),line('TD V(s₀)',history.map(x=>[x.episode,x.td.s0]),blue),line('Exact V(s₀)',[[0,truth.s0],[Math.max(c.episodes,1),truth.s0]],green,true)],'Episodes','Value at s₀')+table(['State','Monte Carlo','TD','Exact'],['s0','s1'].map(s=>[s,last.mc[s],last.td[s],truth[s]]))+`<p>Same episodes; α=0.15. ${last.outcome?`Latest journey: ${last.outcome}; outlined states were updated.`:'Both estimates start at zero.'}</p>`;
  }},
  gae:{title:'How far should the residuals reach?',controls:[range('lambda','Trace λ',0,1,.01,.8),choice('critic','Critic',['imperfect','exact'],'imperfect'),choice('outcome','Observed exit',['success','failure'],'success')],render(c){
    const t=paths(reference,{delay:2}).find(t=>t.outcome===c.outcome),v=c.critic==='exact'?trueValues(t,reference):[3,1,1,2,0],x=advantages(t,v,c.lambda);
    return `<p>s₀ → s₁ → wait₁ → wait₂ → terminal. Only the final step pays ${t.rewards.at(-1)}.</p><div class="pg-contributions">${x.delta.map((d,i)=>{const a=c.lambda**i*d,w=Math.abs(a)/6*50;return `<div><span>δ${i}=${fmt(d)}</span><span class="pg-contribution-track" aria-hidden="true"><i style="left:${a<0?50-w:50}%;width:${w}%;background:${a<0?red:blue}"></i></span><span>λ${['⁰','¹','²','³'][i]}δ${i}=${fmt(a)}</span></div>`;}).join('')}</div><p>Sum: <strong>Â₀=${fmt(x.adv[0])}</strong>. This is one future; the true risky-action advantage is 0.8.</p>`;
  }},
  importance:{title:'Reweight the same three journeys',controls:[range('p','New risky probability p',.05,.95,.01,.9),range('q','New success probability q',.05,.95,.01,.35)],resample:true,render(c,seed){
    const batch=sampleBatch(reference,128,seed),estimate=mean(batch.map(t=>trajectoryWeight(t,reference,c)*returns(t.rewards)[0]));
    return diagram(c,{old:reference})+table(['Journey','Old probability','New probability','Weight'],paths(reference).map((t,i)=>[t.outcome,t.prob,paths(c)[i].prob,trajectoryWeight(t,reference,c)]))+`<p>128 old-policy journeys, seed ${seed}. Reweighted estimate <strong>${fmt(estimate)}</strong>; exact new return ${fmt(exact(c).j)}. The unweighted population mean remains 1.2.</p>`;
  }},
  surrogate:{title:'The surrogate improves while the policy gets worse',controls:[range('p','New risky probability p',.05,.95,.01,.9),range('q','New success probability q',.05,.95,.01,.35)],render(c){
    const s=surrogate(reference,c);return diagram(c,{old:reference})+plot(surrogateLines(c),'Fraction of old-to-new policy change','Expected return',{horizontal:[1.2]})+`<p>At the proposed policy: true change <strong>${fmt(s.j-1.2)}</strong>; surrogate change <strong>${fmt(s.change)}</strong>. Old state visits stay at (1, 0.2).</p>`;
  }},
  trust:{title:'A KL budget limits the proposed move',controls:[range('budget','Mean KL budget ?',0,.9,.005,.02)],render(c){
    const accepted=restrictProposal(reference,proposed,c.budget),p=accepted.policy,s=surrogate(reference,p);
    return plot(surrogateLines(proposed),'Fraction of proposed update','Expected return',{vertical:[accepted.fraction],horizontal:[1.2]})+`<p>Accepted fraction <strong>${fmt(accepted.fraction)}</strong>: p=${fmt(p.p)}, q=${fmt(p.q)}. True return ${fmt(s.j)}; surrogate ${fmt(s.s)}. Actual mean KL ${fmt(accepted.kl)}.</p><p>The marker is the farthest point on this path inside the budget.</p>`;
  }},
  clipping:{title:'Keep the corrective slope',controls:[choice('adv','Advantage sign',['positive','negative'],'positive'),range('rho','Selected ratio ρ',.1,2,.01,1.6)],render(c){
    const a=c.adv==='positive'?1:-1,grid=Array.from({length:81},(_,i)=>i/40),kink=Math.abs(c.rho-(a>0?1.2:.8))<1e-9;
    return plot([line('Unclipped',grid.map(r=>[r,r*a]),blue),line('PPO minimum',grid.map(r=>[r,clipObjective(r,a,.2)]),green,true)],'Probability ratio ρ','One-sample objective',{vertical:[c.rho],shade:a>0?[1.2,2]:[0,.8]})+`<p>ε=0.2. ${kink?'At the kink, the derivative is not unique.':`At ρ=${fmt(c.rho)}, PPO slope <strong>${fmt(clipDerivative(c.rho,a,.2))}</strong>.`} Shaded: no improvement gradient. Unshaded: slope remains active.</p>`;
  }},
  optimization:{title:'Many updates, one frozen batch',controls:[range('lr','Logit learning rate',.1,3,.1,1.2),choice('mode','Advantage estimates',['imperfect','exact'],'imperfect'),choice('metric','Plot',['j','surrogate','maxRatio','kl'],'j')],render(c){
    const batch=sampleBatch(reference,16,3),runs=[false,true].map(clipped=>optimizeBatch(batch,reference,{lr:c.lr,clipped,mode:c.mode})),labels={j:'Exact expected return',surrogate:'Unclipped batch-surrogate gain',maxRatio:'Largest action ratio',kl:'Mean old-visit KL'};
    return plot(runs.map((run,i)=>line(i?'PPO-Clip':'Unclipped',run.map(x=>[x.step,x[c.metric]]),i?blue:red,!i)),'Gradient steps',labels[c.metric],{horizontal:c.metric==='maxRatio'?[1.2]:c.metric==='j'?[1.2]:[]})+table(['Update','p','q','Exact J'],runs.map((run,i)=>[i?'PPO-Clip':'Unclipped',run.at(-1).p,run.at(-1).q,run.at(-1).j]))+`<p>16 trajectories, seed 3: 15 safe, one success. ${c.mode==='imperfect'?'Frozen critic: V(s₀)=3, V(s₁)=10; Â=G−V.':'Advantages are exact under the old policy.'} Old policy: (0.2, 0.5).</p>`;
  }}
};
export function mountDemos(root=document) {
  for(const el of root.querySelectorAll('.pg-demo')){
    if(el.dataset.ready==='true')continue;const d=demonstrations[el.dataset.demo];if(!d)continue;
    let seed=7;const values={},inputs={};el.innerHTML='';
    const title=root.createElement('h4');title.textContent=d.title;el.append(title);
    const controls=root.createElement('div');controls.className='pg-controls';el.append(controls);
    const output=root.createElement('div');output.className='pg-output';output.setAttribute('aria-live','polite');output.setAttribute('aria-atomic','true');const draw=()=>{output.innerHTML=d.render(values,seed);};
    for(const def of d.controls){
      const label=root.createElement('label'),caption=root.createElement('span'),input=root.createElement(def.options?'select':'input');
      if(def.options)for(const value of def.options){const o=root.createElement('option');o.value=value;o.textContent=({imperfect:'Imperfect critic',exact:'Exact',j:'True return',surrogate:'Batch surrogate',maxRatio:'Action ratios',kl:'Policy KL',positive:'Positive (+1)',negative:'Negative (−1)'})[value]??value;input.append(o);}
      else{input.type='range';input.min=def.min;input.max=def.max;input.step=def.step;}
      input.value=def.value;input.setAttribute('aria-label',def.label);const read=()=>{values[def.name]=def.options?input.value:+input.value;caption.textContent=def.label+(def.options?'':`: ${fmt(+input.value)}`);};
      read();input.addEventListener(def.options?'change':'input',()=>{read();draw();});inputs[def.name]=input;label.append(caption,input);controls.append(label);
    }
    const actions=root.createElement('div');actions.className='pg-actions';const button=(text,fn)=>{const b=root.createElement('button');b.type='button';b.textContent=text;b.addEventListener('click',fn);actions.append(b);};
    if(d.resample)button('Resample',()=>{seed++;draw();});
    if(d.next)button('Next episode',()=>{const input=inputs[d.next];input.value=Math.min(+input.max,+input.value+1);input.dispatchEvent(new Event('input'));});
    button('Reset',()=>{seed=7;for(const def of d.controls){inputs[def.name].value=def.value;values[def.name]=def.value;inputs[def.name].dispatchEvent(new Event(def.options?'change':'input'));}draw();});
    el.append(actions,output);draw();el.dataset.ready='true';
  }
}
if(typeof document!=='undefined')mountDemos();
