"""Return estimators. Arrays have shape [time, ...]; no reset-state bootstrap."""
import numpy as np


def discounted_returns(rewards, gamma=0.99, bootstrap=0.0):
    out = np.zeros_like(rewards, dtype=float)
    carry = np.asarray(bootstrap, dtype=float)
    for t in reversed(range(len(rewards))):
        carry = rewards[t] + gamma * carry
        out[t] = carry
    return out


def n_step(rewards, values, n, gamma=0.99):
    """One uninterrupted segment; values includes its final boundary value."""
    n = min(n, len(rewards))
    return sum(gamma**k * rewards[k] for k in range(n)) + gamma**n * values[n]


def compute_gae(rewards, values, next_values, terminated, truncated,
                gamma=0.99, lam=0.95):
    rewards, values, next_values = map(np.asarray, (rewards, values, next_values))
    terminated, truncated = map(lambda x: np.asarray(x, dtype=bool),
                                (terminated, truncated))
    advantages = np.zeros_like(rewards, dtype=float)
    carry = np.zeros_like(rewards[0], dtype=float)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * (~terminated[t]) * next_values[t] - values[t]
        carry = delta + gamma * lam * (~(terminated[t] | truncated[t])) * carry
        advantages[t] = carry
    return advantages, advantages + values
