import sys
from pathlib import Path
import numpy as np
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'implementations'))
from gae import discounted_returns, n_step, compute_gae
from train import clipped_objective, ActorCritic, parser, train


@pytest.mark.parametrize('p',[.1,.5,.83])
@pytest.mark.parametrize('b',[0,100.5,201])
def test_bandit_score_baselines(p,b):
    theta=torch.tensor(np.log(p/(1-p)),requires_grad=True)
    probs=torch.stack((1-theta.sigmoid(),theta.sigmoid()))
    rewards=torch.tensor([100.,101.],dtype=torch.float64)
    exact=torch.autograd.grad((probs*rewards).sum(),theta,retain_graph=True)[0]
    loss=-(probs.detach()*probs.log()*(rewards-b)).sum()
    estimated=-torch.autograd.grad(loss,theta)[0]
    assert estimated.item()==pytest.approx(exact.item())
    score=np.array([-p,1-p]); pr=np.array([1-p,p]); r=np.array([100,101])
    x=r*score
    var=lambda v: np.dot(pr,(v-np.dot(pr,v))**2)
    cov=np.dot(pr,(x-np.dot(pr,x))*score)
    assert var((r-b)*score)==pytest.approx(var(x)+b*b*var(score)-2*b*cov,abs=1e-9)
    optimal=np.dot(pr,r*score**2)/np.dot(pr,score**2)
    assert var((r-optimal)*score)<1e-20


def test_returns_nstep_and_gae():
    r=np.array([1.,2.,4.]); v=np.array([4.,3.,2.,0.]); g=.9
    np.testing.assert_allclose(discounted_returns(r,g),[6.04,5.6,4])
    delta=r+g*v[1:]-v[:-1]
    for n in [1,2,3]:
        assert n_step(r,v,n,g)-v[0]==pytest.approx(sum(g**k*delta[k] for k in range(n)))
    a,target=compute_gae(r,v[:-1],v[1:],[0,0,1],[0,0,0],g,.8)
    np.testing.assert_allclose(a,[1.3128,2.24,2])
    np.testing.assert_allclose(target,[5.3128,5.24,4])
    for lam in [0.,1.]:
        a,_=compute_gae(r,v[:-1],v[1:],[0,0,1],[0,0,0],g,lam)
        np.testing.assert_allclose(a,delta if lam==0 else discounted_returns(r,g)-v[:-1])


def test_terminal_truncation_and_rollout_boundary():
    for terminated,expected in [(True,1.),(False,5.5)]:
        a,_=compute_gae([1.,100.],[0.,0.],[5.,0.],[terminated,True],[not terminated,False],.9,1.)
        assert a[0]==pytest.approx(expected) # cannot leak reset episode reward 100
    a,_=compute_gae([1.],[2.],[5.],[False],[False],.9,1.)
    assert a[0]==pytest.approx(3.5) # rollout boundary bootstraps, carry starts at zero


@pytest.mark.parametrize('adv',[-2.,0.,2.])
@pytest.mark.parametrize('rho',[.4,.9,1.,1.1,1.6])
def test_ppo_gradients(adv,rho):
    x=torch.tensor(rho,requires_grad=True)
    y=clipped_objective(x,torch.tensor(adv),.2)
    y.backward()
    stopped=(adv>0 and rho>1.2) or (adv<0 and rho<.8)
    assert x.grad.item()==pytest.approx(0 if stopped else adv)
    assert y.item()<=rho*adv+1e-6
    expected=adv*(min(rho,1.2) if adv>=0 else max(rho,.8))
    assert y.item()==pytest.approx(expected)


def test_ratios_and_kl():
    old=np.array([.8,.2]); new=np.array([.4,.6])
    ratio=np.exp(np.log(new)-np.log(old))
    np.testing.assert_allclose(ratio,[.5,3])
    assert np.dot(old,ratio*np.array([2,10]))==pytest.approx(6.8)
    assert np.dot(old,ratio-1-np.log(ratio))==pytest.approx(np.dot(old,np.log(old/new)))


def test_exact_surrogate_gradient_and_occupancy():
    p0=.2; gamma=.9
    J=lambda p,q:gamma*p*(1-2*q)
    S=lambda p,q:gamma*(p*(1-2*p0)-2*p0*(q-p0))
    eps=1e-6
    assert J(p0,p0)==pytest.approx(S(p0,p0))
    for f in [J,S]:
        derivative=(f(p0+eps,p0+eps)-f(p0-eps,p0-eps))/(2*eps)
        assert derivative==pytest.approx(gamma*(1-4*p0))
    assert S(.9,.9)>J(p0,p0)>J(.9,.9)
    d=np.array([1-gamma,(1-gamma)*gamma*p0,gamma*(1-p0)+gamma**2*p0])
    assert d.sum()==pytest.approx(1)


@pytest.mark.parametrize('algorithm',['reinforce','baseline','td','gae','ppo'])
def test_training_smoke(tmp_path,algorithm):
    args=parser().parse_args(['--algorithm',algorithm,'--steps','32','--rollout','16',
                             '--epochs','2','--eval-episodes','1','--output',str(tmp_path)])
    result=train(args)
    assert result['actual_interactions']>=32
    assert np.isfinite(result['evaluation'][-1]['mean_return'])
    assert all(np.isfinite(u['approx_kl']) for u in result['updates'])
