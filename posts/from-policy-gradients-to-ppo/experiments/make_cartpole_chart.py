"""Write figures/_cartpole.qmd: an inline, theme-aware SVG of the CartPole pilot.

Colours and fonts come from the article stylesheet, so the chart follows
light and dark mode. Evaluations are carried forward between checkpoints.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULES = [('reinforce', 'REINFORCE', 'var(--pg-muted)', '7 4'), ('baseline', 'REINFORCE + baseline', 'var(--pg-muted)', '2 4'),
         ('td', 'Actor-critic, TD', 'var(--pg-muted)', '12 4 2 4'), ('gae', 'Actor-critic, GAE', 'var(--pg-ink)', ''), ('ppo', 'PPO', 'var(--pg-blue)', '')]
W, H, L, R, T, B = 600, 340, 64, 566, 44, 282
XMAX, YMAX = 6000, 250
X = lambda x: L + x / XMAX * (R - L)
Y = lambda y: B - y / YMAX * (B - T)

runs = [json.loads(f.read_text()) for f in sorted((ROOT / 'experiments/results/cartpole').glob('*.json'))]
grid = list(range(0, XMAX + 1, 100))


def carried(run):
    ev = run['evaluation']
    return [max((e for e in ev if e['interactions'] <= g), key=lambda e: e['interactions'])['mean_return'] for g in grid]


svg = [f'<svg class="pg-plot" viewBox="0 0 {W} {H}" role="img" aria-label="Mean evaluation return against training interactions on CartPole for five training configurations; PPO ends near 124, the others between 19 and 37.">']
for y in range(0, YMAX + 1, 50):
    svg.append(f'<path class="grid{" zero" if y == 0 else ""}" d="M{L} {Y(y):.1f}H{R}"/><text class="tick" x="{L-8}" y="{Y(y)+5:.1f}" text-anchor="end">{y}</text>')
for x in range(0, XMAX + 1, 1000):
    svg.append(f'<path class="grid" d="M{X(x):.1f} {T}V{B}"/><text class="tick" x="{X(x):.1f}" y="{B+22}" text-anchor="middle">{x:,}</text>')
legend = []
for key, name, color, dash in RULES:
    curves = [carried(r) for r in runs if r['config']['algorithm'] == key]
    mean = [sum(c[i] for c in curves) / len(curves) for i in range(len(grid))]
    lo = [min(c[i] for c in curves) for i in range(len(grid))]
    hi = [max(c[i] for c in curves) for i in range(len(grid))]
    if key == 'ppo':
        band = ' '.join(f'{X(g):.1f},{Y(v):.1f}' for g, v in zip(grid, hi)) + ' ' + ' '.join(f'{X(g):.1f},{Y(v):.1f}' for g, v in reversed(list(zip(grid, lo))))
        svg.append(f'<polygon points="{band}" fill="{color}" opacity=".14"/>')
    d = ' '.join(f'{"M" if i == 0 else "L"}{X(g):.1f},{Y(v):.1f}' for i, (g, v) in enumerate(zip(grid, mean)))
    width = 3.6 if key == 'ppo' else 2.6
    svg.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" {f"stroke-dasharray=\"{dash}\"" if dash else ""}/>')
    legend.append((name, color, dash, mean[-1]))
svg.append(f'<text class="annot" x="{X(6000)-6:.1f}" y="{Y(legend[-1][3])-10:.1f}" text-anchor="end" fill="var(--pg-blue)">PPO, mean of 3 seeds; band = seed range</text>')
svg.append(f'<text class="axis-label" x="{(L+R)/2}" y="{H-6}" text-anchor="middle">Training interactions with the environment</text>')
svg.append(f'<text class="axis-label" x="{L}" y="{T-22}">Mean evaluation return</text></svg>')
items = ''.join(f'<span><svg width="26" height="12" aria-hidden="true"><path d="M2 6H24" stroke="{c}" stroke-width="3" {f"stroke-dasharray=\"{d}\"" if d else ""}/></svg>{n}</span>' for n, c, d, _ in legend)
html = ('```{=html}\n<figure class="pg-fig" id="fig-cartpole">\n<div class="pg-chart">' + ''.join(svg) + '</div>\n'
        f'<div class="pg-legend">{items}</div>\n'
        '<figcaption>CartPole pilot: mean evaluation return of the five training configurations over three seeds, each on 6,000 training interactions.</figcaption>\n</figure>\n```\n')
(ROOT / 'figures/_cartpole.qmd').write_text(html, encoding='utf-8')
print('wrote figures/_cartpole.qmd')
