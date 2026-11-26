"""Original editable SVG diagrams; standard library only, no external artwork."""
from pathlib import Path
from html import escape
OUT=Path(__file__).resolve().parents[1]/'figures/conceptual'
OUT.mkdir(parents=True,exist_ok=True)
BLUE='#426B9A';GREEN='#4F8060';TEAL='#387D80';RED='#B6534F';GRAY='#7B8794'
def text(x,y,label,size=17,color='#374151'):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="middle">{escape(label)}</text>'
def box(x,y,w,h,title,sub='',color=BLUE):
    # Slightly irregular paths are intentional; labels stay geometrically aligned.
    s=f'<path d="M{x+5} {y+1} L{x+w-3} {y} Q{x+w+1} {y+2} {x+w} {y+7} L{x+w-1} {y+h-3} L{x+2} {y+h} Z" fill="white" stroke="{color}" stroke-width="2"/>'
    s+=text(x+w/2,y+h/2-(2 if sub else -6),title,18,color)
    if sub:s+=text(x+w/2,y+h/2+23,sub,14)
    return s
def arrow(x,y,x2,y2,label='',color=GRAY):
    s=f'<path d="M{x} {y} Q{(x+x2)/2+1} {(y+y2)/2-2} {x2} {y2}" stroke="{color}" stroke-width="1.8" fill="none" marker-end="url(#arrow)"/>'
    if label:s+=text((x+x2)/2,(y+y2)/2-10,label,14)
    return s
def save(name,title,h,body):
    svg=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {h}" role="img" aria-labelledby="title">
<title id="title">{escape(title)}</title><defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8" fill="none" stroke="{GRAY}"/></marker></defs>
<rect width="760" height="{h}" fill="#F7F8FA"/><g font-family="Segoe UI, sans-serif">{body}</g></svg>'''
    (OUT/f'{name}.svg').write_text(svg,encoding='utf-8')

save('interaction','The same decision loop in classical RL and language generation',390,
     text(380,30,'One decision changes the next input',21)+
     box(40,65,220,80,'Actor / policy','state → action distribution')+
     box(500,65,220,80,'Environment','transition and reward',GREEN)+
     arrow(260,90,500,90,'sampled action')+arrow(500,145,260,145,'next state + reward')+
     text(380,210,'The language-model correspondence',19)+
     box(40,245,220,80,'Language model','prompt + prefix')+
     box(500,245,220,80,'Append token','evaluate response',GREEN)+
     arrow(260,270,500,270,'sampled token')+arrow(500,325,260,325,'extended prefix + reward')+
     text(380,375,'A trajectory is a sequence of these interactions.',15))
save('branching','A good action can have an unlucky future',300,
     box(25,110,165,80,'State s','V(s) = 5',TEAL)+arrow(190,150,260,150)+
     box(260,110,195,80,'Choose action a','Q(s,a) = 7')+
     box(560,40,175,70,'Return 10','sample A = +5',GREEN)+
     box(560,205,175,70,'Return −5','sample A = −10',RED)+
     arrow(455,135,560,75,'prob. .8')+arrow(455,165,560,240,'prob. .2')+
     text(350,265,'True advantage = 7 − 5 = +2',17))
save('surrogate-mdp','Two decisions change both actions and state visitation',320,
     box(30,115,110,75,'A')+box(310,115,110,75,'B')+
     box(240,25,170,55,'Quit: reward 0','',GRAY)+
     box(550,45,185,65,'Safe: reward +1','then terminate',GREEN)+
     box(550,215,185,65,'Risky: reward −1','then terminate',RED)+
     arrow(140,150,310,150,'enter: p; reward 0')+arrow(95,115,240,55,'quit: 1−p')+
     arrow(420,135,550,80,'1−q')+arrow(420,170,550,240,'q')+
     text(290,265,'Pr(visit B) = p',17)+text(290,292,'J(p,q) = γ p (1−2q)',17))
save('actor-critic','Actor-Critic learns decisions and predictions from one transition',420,
     box(35,45,200,75,'Actor πθ','state → action')+box(510,45,215,75,'Environment','action → (r, next state)',GREEN)+
     arrow(235,80,510,80,'sample action')+
     box(510,205,215,80,'Critic Vφ','current + next values',TEAL)+
     arrow(615,120,615,205,'observe')+
     box(35,205,235,80,'TD residual δ','r + γV(next) − V(now)',TEAL)+
     arrow(510,245,270,245,'build target')+arrow(140,205,140,120,'detach; weight score')+
     text(530,345,'Critic: regress toward detached target',16,TEAL)+
     text(235,385,'Actor changes policy → critic’s target policy changes',17))
save('ppo-flow','Alternating rollout collection and frozen-buffer optimization',460,
     box(30,40,210,80,'1. Collect rollout','fixed policy + critic')+
     box(285,40,210,80,'2. Freeze evidence','old log p, values, rewards',GRAY)+
     box(540,40,190,80,'3. Compute GAE','backward recursion',TEAL)+
     arrow(240,80,285,80)+arrow(495,80,540,80)+
     box(540,230,190,80,'4. Shuffle batch','mini-batches, epochs',GRAY)+
     box(285,230,210,80,'5. Optimize','actor + value + entropy')+
     box(30,230,210,80,'6. Measure KL','stop epochs if too large',RED)+
     arrow(635,120,635,230)+arrow(540,270,495,270)+arrow(285,270,240,270)+
     arrow(135,230,135,120,'fresh data')+
     text(380,375,'Fixed: sampled actions, advantages, targets, old predictions',17)+
     text(380,415,'Recomputed: current probabilities, values, ratios, gradients',17))
print('Generated five original editable SVG diagrams.')
