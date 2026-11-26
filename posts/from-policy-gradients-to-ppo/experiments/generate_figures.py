"""Read recorded outputs only; never generate synthetic learning curves."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures/experimental'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':13,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
                     'svg.fonttype':'path','figure.facecolor':'#F7F8FA','axes.facecolor':'#F7F8FA',
                     'text.color':'#374151','axes.labelcolor':'#374151',
                     'axes.edgecolor':'#ABB2BB','xtick.color':'#546171','ytick.color':'#546171',
                     'axes.titleweight':'bold','axes.titlepad':16,'axes.labelpad':10,
                     'lines.linewidth':2.3,'legend.frameon':False,
                     'axes.prop_cycle':plt.cycler(color=['#426B9A','#4F8060','#387D80','#A47732','#B6534F'])})
raw=np.load(ROOT/'experiments/results/exact_raw.npz')
summary=json.loads((ROOT/'experiments/results/exact_summary.json').read_text())
def save(fig,name):
    for ax in fig.axes:
        ax.grid(axis='y',color='#DDE2E8',linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=7)
    fig.tight_layout(pad=1.8,h_pad=3)
    fig.savefig(OUT/f'{name}.svg',bbox_inches='tight')
    plt.close(fig)

fig,ax=plt.subplots(figsize=(8,5))
names=list(summary)
ax.bar(np.arange(5)-.18,[summary[n]['exact_variance'] for n in names],.36,label='Exact')
ax.bar(np.arange(5)+.18,[summary[n]['empirical_variance'] for n in names],.36,label='Measured: 20,000 batches')
ax.set(xticks=np.arange(5),xticklabels=['Full\ntrajectory','Reward-\nto-go','Constant\nbaseline','Value\nbaseline','Score-optimal\nbaseline'],yscale='log',ylabel='Gradient variance (log scale)',title='Remove noise, preserve the expected gradient')
ax.legend(loc='upper right',fontsize=11)
save(fig,'estimator-variance')

fig,axs=plt.subplots(2,1,figsize=(8,8))
for ax,sigma in zip(axs,[0.,2.]):
    h=raw[f'C_sigma{sigma}']
    for i,label in enumerate(['Monte Carlo','TD(0)']):
        ax.plot(np.arange(1,len(h)+1),h[:,i,0],label=label,linestyle='-' if i==0 else '--')
    ax.set(xlabel='Episodes per learner',ylabel='Mean squared value error',title=f'Reward std = {sigma:g}',yscale='log')
    ax.legend()
save(fig,'critic-learning')

fig,axs=plt.subplots(3,1,figsize=(8,10))
for label in ['exact','imperfect']:
    est=raw['D_'+label]
    bias=est.mean(axis=1)-.65
    for ax,val in zip(axs,[bias,est.var(axis=1),np.mean((est-.65)**2,axis=1)]):
        ax.plot(raw['D_lambda'],val,label=label.capitalize()+' critic',linestyle='-' if label=='exact' else '--')
for ax,title in zip(axs,['Conditional bias','Variance','Mean squared error']):
    ax.set(xlabel='Lambda',title=title)
axs[0].legend(loc='lower right',fontsize=12)
save(fig,'gae-tradeoff')

fig,axs=plt.subplots(3,1,figsize=(8,10))
for label in ['unclipped','clip']:
    h=raw['E_'+label]
    for ax,col in zip(axs,[2,5,8]):
        ax.plot(h[:,0],h[:,col],label='PPO-Clip' if label=='clip' else 'Unclipped surrogate',linestyle='--' if label=='clip' else '-')
for ax,title in zip(axs,['True bandit return','KL(old || new), nats','Ratio for action 1']):
    ax.set(xlabel='Optimizer steps on fixed batch',title=title)
axs[2].axhline(1.2,ls=':',color='#7B8794',label='Clipping boundary')
axs[0].legend()
axs[2].legend(fontsize=11)
save(fig,'update-stability')

files=list((ROOT/'experiments/results/cartpole').glob('*.json'))
if files:
    runs=[json.loads(f.read_text()) for f in files]
    summary_lines=['| Algorithm | Final evaluation mean across seeds | Seed range | Actual training interactions | Mean wall time (s) | Mean optimizer steps |',
                   '|:--|--:|:--|:--|--:|--:|']
    for algo in ['reinforce','baseline','td','gae','ppo']:
        group=[r for r in runs if r['config']['algorithm']==algo]
        if not group: continue
        scores=[r['evaluation'][-1]['mean_return'] for r in group]
        interactions=[r['actual_interactions'] for r in group]
        seconds=np.mean([r['seconds'] for r in group])
        steps=np.mean([sum(u['optimizer_steps'] for u in r['updates']) for r in group])
        summary_lines.append(f'| {algo} | {np.mean(scores):.1f} | {min(scores):.1f}–{max(scores):.1f} | {min(interactions)}–{max(interactions)} | {seconds:.1f} | {steps:.1f} |')
    (ROOT/'experiments/results/_pilot-summary.md').write_text('\n'.join(summary_lines)+'\n',encoding='utf-8')
    fig,axs=plt.subplots(2,1,figsize=(8,9))
    for algo in ['reinforce','baseline','td','gae','ppo']:
        group=[r for r in runs if r['config']['algorithm']==algo]
        if not group: continue
        end=min(r['evaluation'][-1]['interactions'] for r in group)
        grid=np.arange(0,end+1,500)
        # Carry last actual evaluation forward: never imply missing evals ran.
        curves=[]
        for run in group:
            x=np.array([v['interactions'] for v in run['evaluation']])
            y=np.array([v['mean_return'] for v in run['evaluation']])
            curves.append(y[np.maximum(0,np.searchsorted(x,grid,side='right')-1)])
            if algo=='reinforce':
                axs[0].step(x,y,where='post',alpha=.9,linestyle=['-','--',':'][run['config']['seed']%3],label=f"seed {run['config']['seed']}")
        curves=np.array(curves)
        line=axs[1].step(grid,curves.mean(0),where='post',label=algo)[0]
        axs[1].fill_between(grid,curves.min(0),curves.max(0),step='post',alpha=.1,color=line.get_color())
    for ax in axs:
        ax.set(xlabel='Training environment interactions',ylabel='Mean evaluation return')
        ax.legend(fontsize=11,ncol=2)
    # Include zero but show the observed early-learning range, not an empty 500-point ceiling.
    max_reinforce=max(v['mean_return'] for r in runs if r['config']['algorithm']=='reinforce' for v in r['evaluation'])
    max_all=max(v['mean_return'] for r in runs for v in r['evaluation'])
    axs[0].set_ylim(0,10*np.ceil(max_reinforce*1.15/10))
    axs[1].set_ylim(0,50*np.ceil(max_all*1.1/50))
    axs[0].set_title('REINFORCE: three independent seeds')
    axs[1].set_title('Five algorithms: mean and seed range')
    save(fig,'cartpole-comparison')
print('Figures written to',OUT)
