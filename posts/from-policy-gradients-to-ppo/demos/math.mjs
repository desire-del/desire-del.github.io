// Pure functions shared by browser demonstrations and Node numerical tests.
export const mean = x => x.reduce((a,b)=>a+b,0)/x.length;
export const variance = x => mean(x.map(v=>(v-mean(x))**2));
export const clamp = (x,a,b) => Math.max(a,Math.min(b,x));
export const sigmoid = x => 1/(1+Math.exp(-x));
export function random(seed=7) {
  let s=seed>>>0;
  return ()=>{s+=0x6D2B79F5; let t=s; t=Math.imul(t^t>>>15,t|1); t^=t+Math.imul(t^t>>>7,t|61); return ((t^t>>>14)>>>0)/4294967296;};
}
export const normal = rng => Math.sqrt(-2*Math.log(Math.max(rng(),1e-12)))*Math.cos(2*Math.PI*rng());
export const kl = (p,q) => p.reduce((s,v,i)=>s+(v ? v*Math.log(v/q[i]):0),0);
export const clipObjective = (rho,a,e) => Math.min(rho*a,clamp(rho,1-e,1+e)*a);
export const clipDerivative = (rho,a,e) => (a>0 && rho>1+e || a<0 && rho<1-e) ? 0:a;
export function gae(rewards,values,gamma,lambda) {
  const delta=rewards.map((r,t)=>r+gamma*values[t+1]-values[t]);
  const adv=Array(rewards.length).fill(0);
  let carry=0;
  for(let t=rewards.length-1;t>=0;t--) adv[t]=carry=delta[t]+gamma*lambda*carry;
  return {delta,adv,targets:adv.map((a,t)=>a+values[t])};
}
export function bandit(p,r0,r1,b=0) {
  const x0=-p*(r0-b),x1=(1-p)*(r1-b),g=p*(1-p)*(r1-r0);
  return {g,j:(1-p)*r0+p*r1,x0,x1,variance:(1-p)*(x0-g)**2+p*(x1-g)**2,
          optimal:p*r0+(1-p)*r1};
}
