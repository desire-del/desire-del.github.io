"""Experiments A, C, D, E. All plots are generated separately from saved data."""
import itertools
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results'


def main(seed=2026, repeats=20000, batch=32):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    p, gamma = .35, .9
    actions = np.array(list(itertools.product([0,1], repeat=2)))
    prob = np.prod(np.where(actions, p, 1-p), axis=1)
    z = actions-p
    r = np.column_stack((10+actions[:,0], 2*actions[:,1]))
    g0, g1 = r[:,0]+gamma*r[:,1], r[:,1]
    true_g = p*(1-p)*(1+2*gamma)
    vb = [10+p+2*gamma*p, 2*p]
    ob = [10+(1-p)+2*gamma*p, 2*(1-p)]
    samples = {
        'trajectory': g0*z.sum(axis=1),
        'reward-to-go': g0*z[:,0]+gamma*g1*z[:,1],
        'constant': (g0-5)*z[:,0]+gamma*(g1-5)*z[:,1],
        'value': (g0-vb[0])*z[:,0]+gamma*(g1-vb[1])*z[:,1],
        'score-optimal': (g0-ob[0])*z[:,0]+gamma*(g1-ob[1])*z[:,1],
    }
    indices = rng.choice(4, size=(repeats,batch), p=prob)
    summary, raw = {}, {}
    for name, x in samples.items():
        estimates = x[indices].mean(axis=1)
        variance = np.dot(prob,(x-true_g)**2)/batch
        raw['A_'+name] = estimates
        summary[name] = dict(exact_gradient=true_g, empirical_mean=float(estimates.mean()),
                             empirical_bias=float(estimates.mean()-true_g),
                             empirical_variance=float(estimates.var()), exact_variance=float(variance),
                             mse=float(np.mean((estimates-true_g)**2)),
                             snr=float(abs(true_g)/np.sqrt(variance)))
    # C: fixed-policy five-state deterministic chain, noisy rewards at each step.
    # Parallel independent tabular learners; online forward TD vs episode MC.
    gamma, alpha, learners, episodes, horizon = .9,.15,300,120,5
    truth = np.array([sum(gamma**k for k in range(horizon-t)) for t in range(horizon)])
    for sigma in [0.,2.]:
        mc, td = np.zeros((learners,horizon)), np.zeros((learners,horizon))
        history = []
        for ep in range(episodes):
            rewards = 1 + sigma*rng.normal(size=(learners,horizon))
            returns = np.zeros_like(rewards)
            carry = np.zeros(learners)
            for t in reversed(range(horizon)):
                carry = rewards[:,t]+gamma*carry
                returns[:,t]=carry
            mc += alpha*(returns-mc)
            for t in range(horizon):
                target = rewards[:,t] + (gamma*td[:,t+1] if t+1<horizon else 0)
                td[:,t] += alpha*(target-td[:,t])
            history.append([[np.mean((v-truth)**2),np.mean((v.mean(0)-truth)**2),
                              np.mean(v.var(0))] for v in (mc,td)])
        raw[f'C_sigma{sigma}'] = np.array(history)
        raw[f'C_final_sigma{sigma}'] = np.stack((mc,td))
    # D: first action earns a (Bernoulli p); later rewards have mean 1.
    # Fix a0=1, so the exact advantage is 1-p. Critic errors are fixed by state.
    horizon, p, gamma = 5,.35,.9
    rewards = 1+rng.normal(size=(repeats,horizon))
    true_v = np.array([p+sum(gamma**k for k in range(1,horizon))] +
                      [sum(gamma**k for k in range(horizon-t)) for t in range(1,horizon)] + [0.])
    lambdas = np.linspace(0,1,21)
    for label, error in [('exact',np.zeros(6)), ('imperfect',np.array([.4,-.8,.6,-.4,.2,0.]))]:
        v = true_v+error
        delta = rewards + gamma*v[1:] - v[:-1]
        estimates = np.stack([delta @ ((gamma*lam)**np.arange(horizon)) for lam in lambdas])
        raw['D_'+label]=estimates
    raw['D_lambda']=lambdas
    # E: exact fixed-batch bandit optimization, old p=.5, rewards 2 and 6.
    for clipped in [False,True]:
        theta, history = 0., []
        for step in range(31):
            p=1/(1+np.exp(-theta))
            ratios=np.array([2*(1-p),2*p])
            adv=np.array([-2.,2.])
            terms=ratios*adv
            objective=np.minimum(terms,np.clip(ratios,.8,1.2)*adv).mean() if clipped else terms.mean()
            kl=-.5*np.log(4*p*(1-p))
            history.append([step,p,2+4*p,terms.mean(),objective,kl,np.mean(abs(ratios-1)>.2),*ratios])
            active=(adv>0)&(ratios<1.2) | (adv<0)&(ratios>.8) if clipped else np.ones(2,bool)
            grad=np.mean(active*adv*np.array([-2,2]))*p*(1-p)
            theta += .6*grad
        raw['E_'+('clip' if clipped else 'unclipped')]=np.array(history)
    np.savez_compressed(OUT/'exact_raw.npz',**raw)
    (OUT/'exact_summary.json').write_text(json.dumps(summary,indent=2))
    config=dict(seed=seed,repeats=repeats,batch=batch,numpy=np.__version__,
                A=dict(p=.35,gamma=.9,rewards='r0=10+a0, r1=2*a1; independent actions, shared logit'),
                C=dict(learners=learners,episodes=episodes,alpha=alpha,gamma=.9,horizon=5,sigmas=[0,2]),
                D=dict(horizon=5,gamma=.9,p=.35,action=1,reward_std=1,
                       critic_errors=[0.4,-0.8,0.6,-0.4,0.2,0]),
                E=dict(old_p=.5,rewards=[2,6],learning_rate=.6,epsilon=.2,steps=30))
    (OUT/'exact_config.json').write_text(json.dumps(config,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
