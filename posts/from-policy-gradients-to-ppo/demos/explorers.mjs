import {mean,clipObjective,clipDerivative} from './math.mjs';
import {reference,exact,paths,sampleBatch,returns,reinforce,moments,trueValues,advantages,learnValues,trajectoryWeight,surrogate,restrictProposal,optimizeBatch,trainReference} from '../implementations/branching.mjs';

// One colour convention for every demonstration: green is the exact answer,
// red the naive estimator or update, blue the corrected one, ochre a reference rule.
const C={exact:'var(--pg-green)',naive:'var(--pg-red)',fixed:'var(--pg-blue)',ref:'var(--pg-ochre)',muted:'var(--pg-muted)'};
const fmt=x=>Number.isFinite(x)?Number(x.toFixed(3)).toString():'not defined';
const range=(name,label,min,max,step,value)=>({name,label,min,max,step,value});
const choice=(name,label,options,value)=>({name,label,options,value});
const table=(head,rows)=>`<div class="pg-table"><table><thead><tr>${head.map(s=>`<th scope="col">${s}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(v=>`<td>${typeof v==='number'?fmt(v):v}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const line=(name,points,color,dashed=false)=>({name,points,color,dashed});

// ---------- Axes with round tick values ----------
function niceScale(lo,hi,count=5) {
  if(!(hi>lo)){hi=lo+1;}
  const raw=(hi-lo)/count,mag=10**Math.floor(Math.log10(raw));
  const step=[1,2,2.5,5,10].map(m=>m*mag).find(s=>s>=raw-1e-12);
  const min=Math.floor(lo/step+1e-9)*step,max=Math.ceil(hi/step-1e-9)*step,ticks=[];
  for(let v=min;v<=max+step/1e6;v+=step)ticks.push(Math.abs(v)<step/1e6?0:+v.toPrecision(12));
  return {min,max,ticks};
}
const tick=v=>Math.abs(v)>=1000?v.toLocaleString('en'):fmt(v).replace('-','−');
const W=600,H=336,L=64,R=584,T=44,B=278;
function frame(xs,ys,xlabel,ylabel,{xscale,yscale,title}={}) {
  const sx=xscale??niceScale(Math.min(...xs),Math.max(...xs)),sy=yscale??niceScale(Math.min(...ys),Math.max(...ys));
  const X=x=>L+(x-sx.min)/(sx.max-sx.min)*(R-L),Y=y=>B-(y-sy.min)/(sy.max-sy.min)*(B-T);
  let svg=`<svg class="pg-plot" viewBox="0 0 ${W} ${H}" role="img" aria-label="${ylabel} against ${xlabel}"><title>${title??`${ylabel} against ${xlabel}`}</title>`;
  for(const y of sy.ticks)svg+=`<path class="grid${y===0?' zero':''}" d="M${L} ${Y(y)}H${R}"/><text class="tick" x="${L-8}" y="${Y(y)+5}" text-anchor="end">${tick(y)}</text>`;
  for(const x of sx.ticks)svg+=`<path class="grid${x===0?' zero':''}" d="M${X(x)} ${T}V${B}"/><text class="tick" x="${X(x)}" y="${B+22}" text-anchor="middle">${tick(x)}</text>`;
  svg+=`<text class="axis-label" x="${(L+R)/2}" y="${H-6}" text-anchor="middle">${xlabel}</text><text class="axis-label" x="${L}" y="${T-22}">${ylabel}</text>`;
  return {X,Y,sx,sy,svg};
}
const vline=(f,x,color,label)=>`<path d="M${f.X(x)} ${T}V${B}" stroke="${color}" stroke-width="2" stroke-dasharray="5 4"/>${label?`<text class="annot" x="${f.X(x)+6}" y="${T+14}" fill="${color}">${label}</text>`:''}`;
const hline=(f,y,color,label,left=false)=>`<path d="M${L} ${f.Y(y)}H${R}" stroke="${color}" stroke-width="1.6" stroke-dasharray="5 4"/>${label?`<text class="annot" x="${left?L+6:R-4}" y="${f.Y(y)-6}" text-anchor="${left?'start':'end'}" fill="${color}">${label}</text>`:''}`;
function legend(items) {
  return `<div class="pg-legend">${items.map(({name,color,dashed,kind})=>`<span><svg width="26" height="12" aria-hidden="true">${kind==='bar'?`<rect x="3" y="1" width="20" height="10" rx="2" fill="${color}" opacity=".55"/>`:kind==='dot'?`<circle cx="13" cy="6" r="4.5" fill="${color}"/>`:`<path d="M2 6H24" stroke="${color}" stroke-width="3" ${dashed?'stroke-dasharray="5 3"':''}/>`}</svg>${name}</span>`).join('')}</div>`;
}
const chart=(svg,items=[])=>`<div class="pg-chart">${svg}</svg></div>${items.length?legend(items):''}`;
function plot(lines,xlabel,ylabel,{vertical=[],horizontal=[],shade,yscale,xscale,extra=''}={}) {
  const pts=lines.flatMap(l=>l.points),ys=[...pts.map(p=>p[1]),...horizontal.map(h=>h.y)];
  const f=frame([...pts.map(p=>p[0]),...vertical.map(v=>v.x)],ys,xlabel,ylabel,{yscale,xscale});
  let svg=f.svg;
  if(shade)svg+=`<rect x="${f.X(shade.from)}" y="${T}" width="${f.X(shade.to)-f.X(shade.from)}" height="${B-T}" fill="${shade.color}" opacity=".12"/>${shade.label?`<text class="annot" x="${(f.X(shade.from)+f.X(shade.to))/2}" y="${B-10}" text-anchor="middle" fill="${shade.color}">${shade.label}</text>`:''}`;
  for(const h of horizontal)svg+=hline(f,h.y,h.color,h.label,h.left);
  for(const v of vertical)svg+=vline(f,v.x,v.color,v.label);
  for(const l of lines)svg+=`<path fill="none" stroke="${l.color}" stroke-width="3" stroke-linejoin="round" ${l.dashed?'stroke-dasharray="7 5"':''} d="${l.points.map((p,i)=>`${i?'L':'M'}${f.X(p[0]).toFixed(1)},${f.Y(p[1]).toFixed(1)}`).join(' ')}"/>`;
  return chart(svg+extra,lines.map(l=>({name:l.name,color:l.color,dashed:l.dashed})));
}
// Overlaid relative-frequency bars on a shared set of bins.
function histogram(samples,names,colors,truth,xlabel) {
  const all=samples.flat(),sx=niceScale(Math.min(...all,truth),Math.max(...all,truth),6),bins=30,w=(sx.max-sx.min)/bins;
  const freq=samples.map(xs=>{const c=Array(bins).fill(0);xs.forEach(x=>c[Math.min(bins-1,Math.max(0,Math.floor((x-sx.min)/w)))]++);return c.map(n=>n/xs.length);});
  const f=frame([sx.min,sx.max],[0,...freq.flat()],xlabel,'Share of batches',{xscale:sx,yscale:niceScale(0,Math.max(...freq.flat()),4)});
  let svg=f.svg;
  freq.forEach((c,k)=>c.forEach((v,i)=>{if(v>0)svg+=`<rect x="${f.X(sx.min+i*w)+.5}" y="${f.Y(v)}" width="${Math.max(f.X(sx.min+w)-f.X(sx.min)-1,1)}" height="${B-f.Y(v)}" fill="${colors[k]}" opacity=".55"/>`;}));
  svg+=vline(f,truth,C.exact,`exact ${fmt(truth)}`);
  return chart(svg,names.map((name,k)=>({name,color:colors[k],kind:'bar'})));
}

// ---------- The running MDP ----------
function diagram({p,q},{bonus=0,offset=0,values,old,active=[]}={}) {
  const edge=(x1,y1,x2,y2,w)=>`<path d="M${x1} ${y1}L${x2} ${y2}" stroke="${C.fixed}" stroke-linecap="round" stroke-width="${(2+9*w).toFixed(1)}" opacity="${(.35+.65*Math.sqrt(w)).toFixed(2)}"/>`;
  const label=(x,y,text,anchor='middle')=>`<text class="edge-label" x="${x}" y="${y}" text-anchor="${anchor}">${text}</text>`;
  const node=(x,y,name,id)=>`<circle class="node${active.includes(id)?' updated':''}" cx="${x}" cy="${y}" r="26"/><text class="node-label" x="${x}" y="${y+6}" text-anchor="middle">${name}</text>`;
  const leaf=(x,y,reward)=>`<rect class="leaf" x="${x-30}" y="${y-18}" width="60" height="36" rx="8"/><text class="leaf-label" x="${x}" y="${y+6}" text-anchor="middle">${reward>0?'+':reward<0?'−':''}${fmt(Math.abs(reward))}</text>`;
  const visits=`${fmt(100*p)}% of episodes${old?` (was ${fmt(100*old.p)}%)`:''}`;
  return `<div class="pg-chart"><svg class="pg-mdp" viewBox="0 0 600 250" role="img" aria-label="From s0, safe with probability ${fmt(1-p)} ends with reward ${fmt(1+offset)}; risky with probability ${fmt(p)} reaches s1, where success with probability ${fmt(q)} pays ${fmt(6+offset)} and failure pays ${fmt(-2+offset)}."><title>The running decision problem</title>
  ${edge(96,108,236,52,1-p)}${edge(96,128,318,158,p)}${edge(370,148,484,88,p*q)}${edge(370,168,484,208,p*(1-q))}
  ${label(160,66,`safe · ${fmt(1-p)}`)}${label(210,163,`risky · ${fmt(p)}${bonus?` · reward ${fmt(bonus)}`:''}`)}
  ${label(420,102,`success · ${fmt(q)}`)}${label(420,222,`failure · ${fmt(1-q)}`)}
  ${node(70,118,'s₀','s0')}${node(344,158,'s₁','s1')}
  ${leaf(268,44,1+offset)}${leaf(516,80,6+offset)}${leaf(516,214,-2+offset)}
  <text class="note" x="${values?14:70}" y="${values?194:168}" text-anchor="${values?'start':'middle'}">${values?values.s0:'start'}</text>
  <text class="note" x="362" y="214" text-anchor="end">${values?values.s1:`reached in ${visits}`}</text></svg></div>`;
}

function scatter(points,truth) {
  // Fixed axes reveal concentration as N changes instead of rescaling it away.
  const f=frame([],[],'θ₀ gradient estimate (first decision)','θ₁ gradient estimate (second decision)',{xscale:niceScale(-2,5,7),yscale:niceScale(-.5,3.5,4)});
  let svg=f.svg;
  for(const [x,y] of points){const cx=f.X(Math.max(-2,Math.min(5,x))),cy=f.Y(Math.max(-.5,Math.min(3.5,y)));svg+=`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4" fill="${x<0?C.naive:C.fixed}" opacity=".45"/>`;}
  svg+=`<path d="M${f.X(truth[0])-9} ${f.Y(truth[1])}h18M${f.X(truth[0])} ${f.Y(truth[1])-9}v18" stroke="${C.exact}" stroke-width="4" stroke-linecap="round"/>`;
  return chart(svg,[{name:'Batch with a positive θ₀ estimate',color:C.fixed,kind:'dot'},{name:'Batch with a negative θ₀ estimate (wrong sign)',color:C.naive,kind:'dot'},{name:'Exact gradient (0.16, 0.4)',color:C.exact}]);
}
const sampleGradients=(n,seed,env={},estimator={})=>Array.from({length:160},(_,i)=>reinforce(sampleBatch(reference,n,seed+i,env),reference,estimator));
const proposed={p:.9,q:.35};
const along=(candidate,t)=>({p:reference.p+t*(candidate.p-reference.p),q:reference.q+t*(candidate.q-reference.q)});
function surrogateLines(candidate) {
  const grid=Array.from({length:61},(_,i)=>i/60);
  return [line('True expected return',grid.map(t=>[t,exact(along(candidate,t)).j]),C.exact),line('Surrogate with frozen visits',grid.map(t=>[t,surrogate(reference,along(candidate,t)).s]),C.naive,true)];
}
const reuseCache=new Map();
function reuseCurves(lr,steps) {
  const key=`${lr}|${steps}`;if(reuseCache.has(key))return reuseCache.get(key);
  const rules=[['One step per batch',{algorithm:'gae'},C.ref,true],['Reuse, unclipped',{algorithm:'ppo',ppoSteps:steps,clip:false},C.naive,true],['Reuse, clipped (PPO)',{algorithm:'ppo',ppoSteps:steps},C.fixed,false]];
  const out=rules.map(([name,options,color,dashed])=>{
    const runs=Array.from({length:40},(_,seed)=>trainReference({...options,iterations:30,batchSize:8,seed,lr}).map(h=>h.j));
    return {name,color,dashed,mean:runs[0].map((_,i)=>mean(runs.map(r=>r[i]))),collapsed:runs.filter(r=>r.at(-1)<2).length};
  });
  reuseCache.set(key,out);return out;
}

export const demonstrations={
  mdp:{title:'Three possible journeys',try:'Move p towards 0.9, then lower q to 0.35.',controls:[range('p','Risky choice p',.05,.95,.01,.2),range('q','Success choice q',.05,.95,.01,.5)],
    notice:'p changes how often the second decision is even reached. That is why a change at s₀ alters the value of everything downstream.',
    render(c){return diagram(c)+`<p class="pg-result">Exact expected return <strong>${fmt(exact(c).j)}</strong>. Every episode visits s₀; ${fmt(100*c.p)}% reach s₁.</p>`;}},
  reinforce:{title:'An unbiased estimate can point the wrong way',try:'Start at 1 trajectory per batch, then slide up to 128.',controls:[range('n','Trajectories per batch',1,128,1,16)],resample:true,
    notice:'The cloud is always centred on the exact gradient, but with small batches many estimates have the wrong sign for the first decision.',
    render(c,seed){const g=sampleGradients(c.n,seed),wrong=g.filter(x=>x[0]<0).length;return scatter(g,exact(reference).gradient)+`<p class="pg-result">160 batches of ${c.n} trajectories: <strong>${Math.round(100*wrong/g.length)}%</strong> give a negative θ₀ gradient, although the exact one is positive.</p>`;}},
  rtg:{title:'An earlier reward adds noise to a later decision',try:'Set the entry reward to 0, then raise it to 15.',controls:[range('bonus','Reward before s₁',0,15,1,10)],
    notice:'Both estimators are centred on 0.4. Only the full-return version spreads out as the irrelevant past reward grows.',
    render(c,seed){
      const env={bonus:c.bonus},full=sampleGradients(32,seed,env,{rewardToGo:false}).map(g=>g[1]),rtg=sampleGradients(32,seed,env).map(g=>g[1]);
      return diagram(reference,{bonus:c.bonus})+histogram([full,rtg],['Full return','Reward-to-go'],[C.naive,C.fixed],.4,'θ₁ gradient estimate from a batch of 32')+`<p class="pg-result">Same trajectories. Exact batch variances: ${fmt(moments(reference,env,{rewardToGo:false}).covariance[1][1]/32)} and ${fmt(moments(reference,env).covariance[1][1]/32)}.</p>`;
    }},
  baseline:{title:'Remove a common reward level',try:'Move the baseline from 0 to 100, then past it to 105.',controls:[range('b','Baseline b',0,105,.5,100)],
    notice:'The exact mean never moves. The spread is smallest near b = 100, the level shared by every return, and grows again beyond it.',
    render(c,seed){
      const raw=sampleGradients(32,seed,{offset:100}).map(g=>g[0]),centered=sampleGradients(32,seed,{offset:100},{baseline:c.b}).map(g=>g[0]);
      return histogram([raw,centered],['No baseline','Subtract b'],[C.naive,C.fixed],.16,'θ₀ gradient estimate from a batch of 32')+`<p class="pg-result">Every terminal reward is shifted by +100. Exact variance with b=${fmt(c.b)}: <strong>${fmt(moments(reference,{offset:100},{baseline:c.b}).covariance[0][0]/32)}</strong> per batch of 32.</p>`;
    }},
  values:{title:'Learn the values of s₀ and s₁',try:'Press "Next episode" a few times and watch which states change.',controls:[range('episodes','Episodes observed',0,160,1,25)],next:'episodes',
    notice:'Monte Carlo moves V(s₀) with the whole return at once; TD moves it only through the current estimate of V(s₁). Both keep jittering because the step size is fixed.',
    render(c){
      const history=learnValues(c.episodes),last=history.at(-1),truth=exact(reference).values;
      const label=s=>`MC ${fmt(last.mc[s])} · TD ${fmt(last.td[s])}`;
      return diagram(reference,{values:{s0:label('s0'),s1:label('s1')},active:last.outcome?last.outcome==='safe'?['s0']:['s0','s1']:[]})+plot([line('Monte Carlo V(s₀)',history.map(x=>[x.episode,x.mc.s0]),C.naive,true),line('TD V(s₀)',history.map(x=>[x.episode,x.td.s0]),C.fixed)],'Episodes observed','Estimate of V(s₀)',{horizontal:[{y:truth.s0,color:C.exact,label:`exact ${fmt(truth.s0)}`,left:true}]})+`<p class="pg-result">Exact values: V(s₀)=${fmt(truth.s0)}, V(s₁)=${fmt(truth.s1)}. Step size 0.15. ${last.outcome?`Latest journey: ${last.outcome}; outlined states were updated.`:'Both estimates start at zero.'}</p>`;
    }},
  gae:{title:'How far should the residuals reach?',try:'Slide λ from 0 to 1, then switch to the exact critic.',controls:[range('lambda','Trace λ',0,1,.01,.8),choice('critic','Critic',['imperfect','exact'],'imperfect'),choice('outcome','Observed exit',['success','failure'],'success')],
    notice:'At λ=0 only the first residual counts; at λ=1 every later surprise is added in full. With an exact critic, the residuals already sum to the observed advantage.',
    render(c){
      const t=paths(reference,{delay:2}).find(t=>t.outcome===c.outcome),v=c.critic==='exact'?trueValues(t,reference):[3,1,1,2,0],x=advantages(t,v,c.lambda),scale=Math.max(6,...x.delta.map(Math.abs));
      const names=['s₀ → s₁','s₁ → wait₁','wait₁ → wait₂','wait₂ → end'];
      return `<p>Delayed exit: only the last step pays ${t.rewards.at(-1)}. Critic predictions along the path: ${v.slice(0,4).map(fmt).join(', ')}.</p><div class="pg-contributions"><div class="pg-contributions-head"><span>Step</span><span>Weighted residual λᵗδₜ</span><span>Value</span></div>${x.delta.map((d,i)=>{const a=c.lambda**i*d,w=Math.abs(a)/scale*50;return `<div><span>${names[i]}</span><span class="pg-contribution-track" aria-hidden="true"><i style="left:${a<0?50-w:50}%;width:${w}%;background:${a<0?C.naive:C.fixed}"></i></span><span>δ${i}=${fmt(d)} → ${fmt(a)}</span></div>`;}).join('')}</div><p class="pg-result">Sum: <strong>Â₀=${fmt(x.adv[0])}</strong>. This is one future; the true risky-action advantage is 0.8.</p>`;
    }},
  importance:{title:'Reweight the same three journeys',try:'Keep q fixed and push p towards 0.95.',controls:[range('p','New risky probability p',.05,.95,.01,.9),range('q','New success probability q',.05,.95,.01,.35)],resample:true,
    notice:'Journeys the old policy rarely produced get large weights. The estimate then depends on a handful of samples and jumps when you resample.',
    render(c,seed){
      const batch=sampleBatch(reference,128,seed),estimate=mean(batch.map(t=>trajectoryWeight(t,reference,c)*returns(t.rewards)[0]));
      return diagram(c,{old:reference})+table(['Journey','Old probability','New probability','Weight'],paths(reference).map((t,i)=>[t.outcome,t.prob,paths(c)[i].prob,trajectoryWeight(t,reference,c)]))+`<p class="pg-result">From 128 old-policy journeys (seed ${seed}): reweighted estimate <strong>${fmt(estimate)}</strong>, exact new return ${fmt(exact(c).j)}. The unweighted mean stays near 1.2.</p>`;
    }},
  surrogate:{title:'The surrogate improves while the policy gets worse',try:'Keep p at 0.9 and move q between 0.35 and 0.7.',controls:[range('p','New risky probability p',.05,.95,.01,.9),range('q','New success probability q',.05,.95,.01,.35)],
    notice:'The two curves agree at the start and separate as the policy moves. The surrogate still assumes s₁ is reached 20% of the time.',
    render(c){
      const s=surrogate(reference,c);return plot(surrogateLines(c),'Fraction of the move from the old to the new policy','Expected return',{horizontal:[{y:1.2,color:C.muted,label:'old return 1.2'}]})+`<p class="pg-result">Visits to s₁: 20% → ${fmt(100*c.p)}%. At the new policy, true change <strong>${fmt(s.j-1.2)}</strong>, surrogate change <strong>${fmt(s.change)}</strong>.</p>`;
    }},
  trust:{title:'A KL budget limits the proposed move',try:'Start at κ=0.02, then open the budget towards 0.9.',controls:[range('budget','Mean KL budget κ',0,.9,.005,.02)],
    notice:'A small budget only admits the early part of the move, where the surrogate is still faithful. A loose budget admits the harmful end of the same path.',
    render(c){
      const accepted=restrictProposal(reference,proposed,c.budget),p=accepted.policy,s=surrogate(reference,p);
      return plot(surrogateLines(proposed),'Fraction of the proposed move','Expected return',{shade:{from:0,to:accepted.fraction,color:C.fixed,label:'allowed'},vertical:[{x:accepted.fraction,color:C.fixed}],horizontal:[{y:1.2,color:C.muted}]})+`<p class="pg-result">Accepted fraction <strong>${fmt(accepted.fraction)}</strong> (p=${fmt(p.p)}, q=${fmt(p.q)}): true return ${fmt(s.j)}, surrogate ${fmt(s.s)}, mean KL ${fmt(accepted.kl)}.</p>`;
    }},
  clipping:{title:'Keep the corrective slope',try:'Move ρ across 1.2 with a positive advantage, then switch the sign.',controls:[choice('adv','Advantage sign',['positive','negative'],'positive'),range('rho','Selected ratio ρ',.1,2,.01,1.6)],
    notice:'Clipping only flattens the side where moving further would look like more improvement. On the other side the slope stays, so a mistake can still be corrected.',
    render(c){
      const a=c.adv==='positive'?1:-1,grid=Array.from({length:81},(_,i)=>i/40),kink=Math.abs(c.rho-(a>0?1.2:.8))<1e-9;
      return plot([line('Unclipped ρÂ',grid.map(r=>[r,r*a]),C.naive,true),line('PPO objective',grid.map(r=>[r,clipObjective(r,a,.2)]),C.fixed)],'Probability ratio ρ','One-sample objective',{vertical:[{x:c.rho,color:C.muted,label:`ρ=${fmt(c.rho)}`}],shade:{...(a>0?{from:1.2,to:2}:{from:0,to:.8}),color:C.ref,label:'flat: no gradient'}})+`<p class="pg-result">ε=0.2. ${kink?'At the kink, the derivative is not unique.':`At ρ=${fmt(c.rho)}, the PPO slope is <strong>${fmt(clipDerivative(c.rho,a,.2))}</strong>.`}</p>`;
    }},
  optimization:{title:'Many updates, one frozen batch',try:'Watch true return with the imperfect critic, then switch to exact advantages.',controls:[range('lr','Logit learning rate',.1,3,.1,1.2),choice('mode','Advantage estimates',['imperfect','exact'],'imperfect'),choice('metric','Plot',['j','surrogate','maxRatio','kl'],'j')],
    notice:'With misleading advantages, unclipped steps keep paying off on the batch while true return collapses. Clipping stops that drift but does not fix the advantages.',
    render(c){
      const batch=sampleBatch(reference,16,3),runs=[false,true].map(clipped=>optimizeBatch(batch,reference,{lr:c.lr,clipped,mode:c.mode})),labels={j:'Exact expected return',surrogate:'Unclipped batch-surrogate gain',maxRatio:'Largest action ratio',kl:'Mean old-visit KL'};
      const guide=c.metric==='maxRatio'?[{y:1.2,color:C.muted,label:'1 + ε'}]:c.metric==='j'?[{y:1.2,color:C.muted,label:'start 1.2'}]:[];
      return plot(runs.map((run,i)=>line(i?'PPO-Clip':'Unclipped',run.map(x=>[x.step,x[c.metric]]),i?C.fixed:C.naive,!i)),'Gradient steps on the same 16 episodes',labels[c.metric],{horizontal:guide})+table(['Update','Final p','Final q','Exact J'],runs.map((run,i)=>[i?'PPO-Clip':'Unclipped',run.at(-1).p,run.at(-1).q,run.at(-1).j]))+`<p class="pg-result">Seed 3: 15 safe journeys, one success. ${c.mode==='imperfect'?'Frozen critic V(s₀)=3, V(s₁)=10; Â=G−V.':'Advantages are exact under the old policy.'}</p>`;
    }},
  reuse:{title:'The full loop: collect, reuse, collect again',try:'Compare the curves at learning rate 0.3, then raise it to 0.8.',controls:[range('lr','Learning rate',.1,1,.1,.3),range('steps','Gradient steps per batch',2,10,1,10)],
    notice:'Reusing each small batch learns faster per collected episode. On this easy problem unclipped reuse is often fastest; with aggressive steps it more often ends in the always-safe policy.',
    render(c){
      const curves=reuseCurves(c.lr,c.steps);
      return plot(curves.map(r=>line(r.name,r.mean.map((j,i)=>[i,j]),r.color,r.dashed)),'Batches collected (8 episodes each)','Mean exact return over 40 runs',{yscale:niceScale(0,6,6),horizontal:[{y:6,color:C.exact,label:'optimum 6'},{y:1,color:C.muted,label:'always safe 1'}]})+table(['Update rule','Mean J after 10 batches','After 30 batches','Runs ending below J=2'],curves.map(r=>[r.name,r.mean[10],r.mean[30],`${r.collapsed} of 40`]))+`<p class="pg-result">Each run starts at p=0.2, q=0.5 with a zero critic and uses GAE advantages (λ=0.95).</p>`;
    }}
};

export function mountDemos(root=document) {
  for(const el of root.querySelectorAll('.pg-demo')){
    if(el.dataset.ready==='true')continue;const d=demonstrations[el.dataset.demo];if(!d)continue;
    let seed=7;const values={},inputs={};el.innerHTML='';
    const head=root.createElement('div');head.className='pg-demo-head';
    const kicker=root.createElement('span');kicker.className='pg-kicker';kicker.textContent='Interactive';
    const title=root.createElement('h4');title.textContent=d.title;head.append(kicker,title);el.append(head);
    if(d.try){const t=root.createElement('p');t.className='pg-try';t.textContent=d.try;el.append(t);}
    const controls=root.createElement('div');controls.className='pg-controls';el.append(controls);
    const output=root.createElement('div');output.className='pg-output';output.setAttribute('aria-live','polite');output.setAttribute('aria-atomic','true');const draw=()=>{output.innerHTML=d.render(values,seed);};
    for(const def of d.controls){
      const label=root.createElement('label'),caption=root.createElement('span'),input=root.createElement(def.options?'select':'input');
      if(def.options)for(const value of def.options){const o=root.createElement('option');o.value=value;o.textContent=({imperfect:'Imperfect critic',exact:'Exact',j:'True return',surrogate:'Batch surrogate',maxRatio:'Action ratios',kl:'Policy KL',positive:'Positive (+1)',negative:'Negative (−1)',success:'Success',failure:'Failure'})[value]??value;input.append(o);}
      else{input.type='range';input.min=def.min;input.max=def.max;input.step=def.step;}
      input.value=def.value;input.setAttribute('aria-label',def.label);const read=()=>{values[def.name]=def.options?input.value:+input.value;caption.innerHTML=def.options?def.label:`${def.label} <b>${fmt(+input.value)}</b>`;};
      read();input.addEventListener(def.options?'change':'input',()=>{read();draw();});inputs[def.name]=input;label.append(caption,input);controls.append(label);
    }
    const actions=root.createElement('div');actions.className='pg-actions';const button=(text,fn)=>{const b=root.createElement('button');b.type='button';b.textContent=text;b.addEventListener('click',fn);actions.append(b);};
    if(d.resample)button('Resample',()=>{seed++;draw();});
    if(d.next)button('Next episode',()=>{const input=inputs[d.next];input.value=Math.min(+input.max,+input.value+1);input.dispatchEvent(new Event('input'));});
    button('Reset',()=>{seed=7;for(const def of d.controls){inputs[def.name].value=def.value;values[def.name]=def.value;inputs[def.name].dispatchEvent(new Event(def.options?'change':'input'));}draw();});
    el.append(actions,output);
    if(d.notice){const n=root.createElement('p');n.className='pg-notice';n.innerHTML=`<b>What to notice.</b> ${d.notice}`;el.append(n);}
    draw();el.dataset.ready='true';
  }
}
if(typeof document!=='undefined')mountDemos();
