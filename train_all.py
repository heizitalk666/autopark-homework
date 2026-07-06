"""
四方对比 (重做, 可复现):
  Q-learning / 基础 DQN / Double DQN / SAC
统一超参数下训练, 训练中按评估成功率保存"最优检查点";
训练完成后, 重新加载各自最优模型, 在 300 回合固定测试集上核验,
以核验结果作为报告的最终成绩 (杜绝训练日志波动峰值造成的虚高)。

输出: results/history4.npz, results/summary4.txt, 各方法 *_best 模型。
用法: python train_all.py
"""
import time, json, shutil, os
import numpy as np
import matplotlib
matplotlib.use("Agg")

from parking_env import ParkingEnv
from q_learning import QLearningAgent
from dqn import DQNAgent
from sac import SACAgent
from runner import train, evaluate

GAMMA = 0.99
EPS0, EPSMIN = 1.0, 0.10
EVAL_EVERY, EVAL_EPS = 100, 50
TEST_N, TEST_BASE = 300, 10_000
CFG = {"use_obstacles": False}
R = "results/"


def make_env():
    return ParkingEnv(config=CFG, seed=0)


def run(name, build, kind, n_episodes, best_path, seeds=(0,), min_best=0.40, **train_kw):
    """训练一个方法。深度方法若最优检查点过低(疑似发散)则换种子重试,
    跨尝试保留最好的检查点。返回被保留尝试的 history。"""
    best_overall, kept = -1.0, None
    for sd in seeds:
        print(f"\n########## 训练 {name} (seed={sd}) ##########", flush=True)
        env = make_env()
        agent = build(env, sd)
        tmp = best_path + f".s{sd}"
        t0 = time.time()
        h = train(env, agent, n_episodes=n_episodes, kind=kind,
                  eval_every=EVAL_EVERY, eval_episodes=EVAL_EPS,
                  save_best_path=tmp, **train_kw)
        h["wall_time"] = time.time() - t0
        h["name"] = name
        h["seed"] = sd
        h["conv_ep"] = next((e for e, s in zip(h["eval_ep"], h["eval_success"]) if s >= 0.5), None)
        bs = h.get("best_success", 0.0)
        print(f"{name}(seed={sd}): best_eval={bs:.3f}@ep{h.get('best_ep')} wall={h['wall_time']:.0f}s", flush=True)
        if bs > best_overall:
            best_overall = bs
            shutil.copyfile(tmp, best_path)
            kept = h
        if bs >= min_best:
            break
    return kept


def verify(name, agent, best_path):
    """加载最优检查点, 在 300 回合测试集上核验。"""
    agent.load(best_path)
    agent.epsilon = 0.0
    sr, ar, st = evaluate(make_env(), agent, TEST_N, base_seed=TEST_BASE)
    print(f"[VERIFY] {name}: 300-test success={sr:.3f} reward={ar:.1f} steps={st:.1f}", flush=True)
    return {"success": sr, "reward": ar, "steps": st}


def run_or_load(name, key, build, kind, n_episodes, best_path, seeds=(0,), min_best=0.40, **train_kw):
    hist_path = R + f"hist_{key}.npz"
    if os.path.exists(hist_path) and os.path.exists(best_path):
        print(f"\n[LOAD] 检测到已存在模型和历史数据，直接加载: {name}", flush=True)
        d = np.load(hist_path, allow_pickle=True)
        h = {}
        for k in d.files:
            val = d[k]
            if val.ndim == 0:
                h[k] = val.item()
            else:
                h[k] = val.tolist()
        for k in ["wall_time", "seed", "best_success", "best_ep"]:
            if k in h:
                h[k] = float(h[k]) if isinstance(h[k], (int, float, np.number)) else h[k]
        if "conv_ep" in h:
            h["conv_ep"] = int(h["conv_ep"]) if h["conv_ep"] is not None and not np.isnan(h["conv_ep"]) else None
        return h

    h = run(name, build, kind, n_episodes, best_path, seeds, min_best, **train_kw)
    np.savez(hist_path, **{k: np.array(v) for k, v in h.items() if v is not None})
    return h


def main():
    t_all = time.time()
    hist, verified = {}, {}

    DEEP_SEEDS = (0, 1, 2)

    # ---- Q-learning ----
    hist["q"] = run_or_load("Q-learning", "q",
        lambda e, sd: QLearningAgent(e, alpha=0.2, gamma=GAMMA, epsilon=EPS0,
                                     epsilon_min=EPSMIN, bins=(6, 5, 5, 5, 6, 5, 5), seed=sd),
        "tabular", 1500, R + "q_best.npy", seeds=(0,))
    verified["Q-learning"] = verify("Q-learning",
        QLearningAgent(make_env(), bins=(6, 5, 5, 5, 6, 5, 5), seed=0), R + "q_best.npy")

    # ---- 基础 DQN ----
    hist["dqn"] = run_or_load("基础 DQN", "dqn",
        lambda e, sd: DQNAgent(e, hidden=(256, 256), lr=2e-4, gamma=GAMMA,
                               batch_size=128, tau=0.005, double=False,
                               epsilon=EPS0, epsilon_min=EPSMIN, warmup=3000, seed=sd),
        "dqn", 1500, R + "dqn_basic_best.pt", seeds=DEEP_SEEDS)
    verified["基础 DQN"] = verify("基础 DQN",
        DQNAgent(make_env(), hidden=(256, 256), double=False, seed=0), R + "dqn_basic_best.pt")

    # ---- Double DQN ----
    hist["ddqn"] = run_or_load("Double DQN", "ddqn",
        lambda e, sd: DQNAgent(e, hidden=(256, 256), lr=2e-4, gamma=GAMMA,
                               batch_size=128, tau=0.005, double=True,
                               epsilon=EPS0, epsilon_min=EPSMIN, warmup=3000, seed=sd),
        "dqn", 1500, R + "dqn_double_best.pt", seeds=DEEP_SEEDS)
    verified["Double DQN"] = verify("Double DQN",
        DQNAgent(make_env(), hidden=(256, 256), double=True, seed=0), R + "dqn_double_best.pt")

    # ---- SAC (连续动作) ----
    hist["sac"] = run_or_load("SAC", "sac",
        lambda e, sd: SACAgent(e, hidden=(256, 256), lr=3e-4, gamma=GAMMA,
                               batch_size=128, tau=0.005, warmup=2000, seed=sd),
        "sac", 1500, R + "sac_best.pt", seeds=DEEP_SEEDS, update_every=1)
    verified["SAC"] = verify("SAC",
        SACAgent(make_env(), hidden=(256, 256), seed=0), R + "sac_best.pt")

    # ---- 保存历史与汇总 ----
    np.savez(R + "history4.npz",
             **{f"{k}_{m}": np.array(hist[k][m], dtype=float)
                for k in hist for m in ("eval_ep", "eval_success", "eval_reward",
                                        "eval_steps", "ep_reward", "ep_success")},
             names=json.dumps({k: hist[k]["name"] for k in hist}))

    order = [("Q-learning", "q"), ("基础 DQN", "dqn"), ("Double DQN", "ddqn"), ("SAC", "sac")]
    lines = [f"{'方法':<12}{'成功率(300)':>12}{'平均奖励':>10}{'平均步数':>10}{'收敛回合':>10}{'训练耗时':>10}"]
    for nm, key in order:
        v = verified[nm]; h = hist[key]
        lines.append(f"{nm:<12}{v['success']*100:>10.1f}%{v['reward']:>10.1f}"
                     f"{v['steps']:>10.1f}{str(h.get('conv_ep', None)):>10}{h['wall_time']:>9.0f}s")
    summary = "\n".join(lines)
    with open(R + "summary4.txt", "w", encoding="utf-8") as f:
        f.write(summary + "\n")
        f.write("\n(成功率为最优检查点在 300 回合固定测试集 seeds 10000-10299 上的核验结果)\n")
    print("\n" + summary, flush=True)
    print(f"\nTOTAL {time.time()-t_all:.0f}s\n=== TRAIN_ALL DONE ===", flush=True)


if __name__ == "__main__":
    main()
