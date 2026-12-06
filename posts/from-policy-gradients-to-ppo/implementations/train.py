"""Educational discrete-action policy gradients on CartPole (CPU).

Run from this directory: python train.py --algorithm ppo --steps 20000 --seed 0
No vector-env autoreset assumptions: bootstrap observations are read before reset.
All algorithms use the same separate 2x64 actor/critic networks. MC variants use
complete episodes; TD/GAE/PPO use fixed rollouts. See README for comparison limits.
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from gae import compute_gae, discounted_returns


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=4, actions=2):
        super().__init__()
        def mlp(output):
            return nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(),
                                 nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, output))
        self.actor, self.critic = mlp(actions), mlp(1)

    def forward(self, obs):
        return Categorical(logits=self.actor(obs)), self.critic(obs).squeeze(-1)


def clipped_objective(ratio, advantage, epsilon):
    return torch.minimum(ratio * advantage,
                         ratio.clamp(1 - epsilon, 1 + epsilon) * advantage)


@torch.no_grad()
def evaluate(model, seed, episodes=5):
    # Evaluation has its own environment and RNG; it cannot change training RNG.
    env = gym.make('CartPole-v1')
    returns = []
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + episode)
            total, done = 0, False
            while not done:
                dist, _ = model(torch.as_tensor(obs, dtype=torch.float32))
                obs, reward, term, trunc, _ = env.step(dist.sample().item())
                total += reward
                done = term or trunc
            returns.append(total)
    env.close()
    return returns


def update(model, optimizer, data, args):
    obs, actions, rewards, values, next_values, term, trunc, old_lp = data
    if args.algorithm in ('reinforce', 'baseline'):
        # A batch consists of whole episodes. A true finite task horizon is used
        # for MC: at CartPole's evaluation time limit, no future reward is counted.
        targets = np.zeros(len(rewards))
        start = 0
        for t in range(len(rewards)):
            if term[t] or trunc[t]:
                targets[start:t+1] = discounted_returns(rewards[start:t+1], args.gamma)
                start = t + 1
        assert start == len(rewards), 'MC requires complete episodes'
        advantages = targets - (values if args.algorithm == 'baseline' else 0)
    else:
        advantages, targets = compute_gae(rewards, values, next_values, term, trunc,
                                          args.gamma, 0 if args.algorithm == 'td' else args.lam)
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32)
    obs, old_lp, old_v, targets, adv = map(tensor, (obs, old_lp, values, targets, advantages))
    actions = torch.as_tensor(actions, dtype=torch.long)
    # Fixed rollout-wide normalization; targets above remain in reward units.
    if args.normalize_adv:
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    is_ppo = args.algorithm == 'ppo'
    epochs = args.epochs if is_ppo else 1
    batch_size = args.minibatch if is_ppo else len(obs)
    steps, stopped = 0, False
    for epoch in range(epochs):
        indices = torch.randperm(len(obs))
        for start in range(0, len(obs), batch_size):
            mb = indices[start:start + batch_size]
            dist, value = model(obs[mb])
            lp = dist.log_prob(actions[mb])
            ratio = (lp - old_lp[mb]).exp()
            if is_ppo:
                actor_loss = -clipped_objective(ratio, adv[mb], args.clip).mean()
            else:
                actor_loss = -(lp * adv[mb]).mean()
            squared = (value - targets[mb]).square()
            if is_ppo and args.value_clip > 0:
                vclip = old_v[mb] + (value - old_v[mb]).clamp(-args.value_clip, args.value_clip)
                squared = torch.maximum(squared, (vclip - targets[mb]).square())
            critic_loss = 0.5 * squared.mean()
            loss = actor_loss - args.entropy * dist.entropy().mean()
            if args.algorithm != 'reinforce':
                loss = loss + args.value_coef * critic_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            steps += 1
        # Full-buffer KL after the epoch; no stale pre-update reporting.
        with torch.no_grad():
            dist, value = model(obs)
            log_ratio = dist.log_prob(actions) - old_lp
            ratio = log_ratio.exp()
            kl = ((ratio - 1) - log_ratio).mean().item()
        if is_ppo and args.target_kl > 0 and kl > args.target_kl:
            stopped = True
            break
    with torch.no_grad():
        var_target = targets.var(unbiased=False).item()
        ev = 1 - (targets-value).var(unbiased=False).item()/var_target if var_target else None
    return dict(optimizer_steps=steps, approx_kl=kl,
                clip_fraction=((ratio-1).abs()>args.clip).float().mean().item(),
                entropy=dist.entropy().mean().item(), value_loss=critic_loss.item(),
                explained_variance=ev, early_stop=stopped)


def train(args):
    seed_everything(args.seed)
    model = ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    env = gym.make('CartPole-v1')
    env.action_space.seed(args.seed)
    obs, _ = env.reset(seed=args.seed)
    interaction, episode_return, next_eval = 0, 0, 0
    rows, episodes, updates = [], [], []
    started = time.perf_counter()
    mc = args.algorithm in ('reinforce', 'baseline')
    while interaction < args.steps:
        if interaction >= next_eval:
            ev = evaluate(model, 10000 + args.seed * 100, args.eval_episodes)
            rows.append(dict(interactions=interaction, mean_return=float(np.mean(ev)),
                             returns=ev, seconds=time.perf_counter()-started))
            next_eval += args.eval_every
        buffer = [[] for _ in range(8)]
        batch_episodes = 0
        while True:
            with torch.no_grad():
                dist, v = model(torch.as_tensor(obs, dtype=torch.float32))
                action = dist.sample()
                lp = dist.log_prob(action)
            nxt, reward, terminated, truncated, _ = env.step(action.item())
            with torch.no_grad():
                _, nv = model(torch.as_tensor(nxt, dtype=torch.float32))
            for field, item in zip(buffer, (obs.copy(), action.item(), reward, v.item(),
                                           nv.item(), terminated, truncated, lp.item())):
                field.append(item)
            interaction += 1
            episode_return += reward
            obs = nxt
            if terminated or truncated:
                episodes.append(dict(interactions=interaction, return_=episode_return))
                obs, _ = env.reset()
                episode_return = 0
                batch_episodes += 1
            if mc:
                if (terminated or truncated) and (batch_episodes >= args.mc_episodes or interaction >= args.steps):
                    break
            elif len(buffer[0]) >= args.rollout or interaction >= args.steps:
                break
        metrics = update(model, optimizer, [np.asarray(x) for x in buffer], args)
        updates.append(dict(interactions=interaction, **metrics))
    ev = evaluate(model, 10000 + args.seed * 100, args.eval_episodes)
    rows.append(dict(interactions=interaction, mean_return=float(np.mean(ev)), returns=ev,
                     seconds=time.perf_counter()-started))
    env.close()
    result = dict(config=vars(args), evaluation=rows, episodes=episodes, updates=updates,
                  versions=dict(torch=torch.__version__, numpy=np.__version__, gymnasium=gym.__version__),
                  actual_interactions=interaction, seconds=time.perf_counter()-started)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{args.algorithm}-seed{args.seed}.json'
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    torch.save(model.state_dict(), out / f'{args.algorithm}-seed{args.seed}.pt')
    print(f'{path}: {interaction} interactions; evaluation mean {np.mean(ev):.1f}', flush=True)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--algorithm', choices=['reinforce', 'baseline', 'td', 'gae', 'ppo'], default='ppo')
    for name, default in [('steps',20000), ('seed',0), ('rollout',512), ('minibatch',64),
                          ('epochs',4), ('mc-episodes',8), ('eval-every',2000), ('eval-episodes',5)]:
        p.add_argument('--'+name, type=int, default=default)
    for name, default in [('lr',3e-4), ('gamma',0.99), ('lam',0.95), ('clip',0.2),
                          ('entropy',0.0), ('value-coef',0.5), ('value-clip',0.0),
                          ('max-grad-norm',0.5), ('target-kl',0.02)]:
        p.add_argument('--'+name, type=float, default=default)
    p.add_argument('--normalize-adv', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--output', default=str(Path(__file__).resolve().parents[1]/'experiments/results/cartpole'))
    return p


if __name__ == '__main__':
    train(parser().parse_args())
