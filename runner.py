"""
统一的训练 / 评估 / 绘图工具，保证 Q-learning 与 DQN 在相同流程、
相同超参 (gamma、回合数、epsilon 退火进度) 下公平对比。
"""

from __future__ import annotations
import numpy as np


def moving_average(x, w=50):
    x = np.asarray(x, dtype=np.float32)
    if len(x) < 1:
        return x
    w = min(w, len(x))
    return np.convolve(x, np.ones(w) / w, mode="valid")


def evaluate(env, agent, n_episodes=50, base_seed=10_000):
    """贪婪策略评估: 返回成功率、平均奖励、平均步数。"""
    step_fn = env.step_continuous if getattr(agent, "continuous", False) else env.step
    succ, rewards, steps = 0, [], []
    for i in range(n_episodes):
        s, _ = env.reset(seed=base_seed + i)
        total, done = 0.0, False
        while not done:
            a = agent.act(s, greedy=True)
            s, r, term, trunc, info = step_fn(a)
            total += r
            done = term or trunc
        succ += int(info.get("event") == "success")
        rewards.append(total)
        steps.append(env.steps)
    return succ / n_episodes, float(np.mean(rewards)), float(np.mean(steps))


def _anneal_decay(eps0, eps_min, n_episodes, frac=0.6):
    """让 epsilon 在 frac 比例的回合内退火到下限。"""
    n = max(1, int(frac * n_episodes))
    return (eps_min / eps0) ** (1.0 / n)


def train(env, agent, n_episodes=1500, kind="dqn",
          eval_every=50, eval_episodes=30, updates_per_step=1,
          update_every=1, log=True, save_best_path=None):
    """
    通用训练循环。
        kind="tabular": 每步调用 agent.update(s,a,r,s2,done)
        kind="dqn"    : 每步 remember + update
    返回 history 字典 (含逐回合奖励/成功，及周期性评估曲线)。
    """
    if agent.epsilon > 0:
        agent.epsilon_decay = _anneal_decay(agent.epsilon, agent.epsilon_min, n_episodes)
    step_fn = env.step_continuous if getattr(agent, "continuous", False) else env.step
    hist = {"ep_reward": [], "ep_success": [],
            "eval_ep": [], "eval_success": [], "eval_reward": [], "eval_steps": []}

    for ep in range(1, n_episodes + 1):
        s, _ = env.reset()
        total, done = 0.0, False
        while not done:
            a = agent.act(s)
            s2, r, term, trunc, info = step_fn(a)
            done = term or trunc
            if kind == "tabular":
                agent.update(s, a, r, s2, term)
            else:  # dqn / sac
                agent.remember(s, a, r, s2, term)
                if env.steps % update_every == 0:
                    for _ in range(updates_per_step):
                        agent.update()
            s = s2
            total += r
        agent.decay_epsilon()

        hist["ep_reward"].append(total)
        hist["ep_success"].append(int(info.get("event") == "success"))

        if ep % eval_every == 0 or ep == n_episodes:
            sr, ar, st = evaluate(env, agent, eval_episodes)
            hist["eval_ep"].append(ep)
            hist["eval_success"].append(sr)
            hist["eval_reward"].append(ar)
            hist["eval_steps"].append(st)
            # 保存评估成功率最高的模型 (避免最终权重恰逢波动低谷)
            if save_best_path is not None and sr >= hist.get("best_success", -1):
                hist["best_success"] = sr
                hist["best_ep"] = ep
                if hasattr(agent, "save"):
                    agent.save(save_best_path)
            if log:
                recent = np.mean(hist["ep_success"][-eval_every:])
                print(f"[{kind:8s}] ep {ep:5d} | eps {agent.epsilon:.3f} "
                      f"| train_succ {recent:.2f} | EVAL succ {sr:.2f} "
                      f"reward {ar:7.1f} steps {st:5.1f}", flush=True)
    return hist
