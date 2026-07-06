"""
表格型 Q-learning 智能体 (任务一)

由于原始状态是 7 维连续向量，无法直接建表，需先做离散化。
本实现把"目标相对位姿"转换到车体坐标系，再对 4 个最关键的量做分箱:
    e_lon : 纵向位置误差 (车头方向)
    e_lat : 横向位置误差
    e_th  : 航向角误差
    v     : 当前速度
得到的离散索引用于查 Q 表; 动作沿用环境的 15 个离散动作。

更新公式 (时序差分):
    Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
动作选择采用 epsilon-greedy, epsilon 随回合数指数衰减。
"""

from __future__ import annotations
import math
import numpy as np


class QLearningAgent:
    def __init__(self, env, alpha=0.2, gamma=0.99,
                 epsilon=1.0, epsilon_min=0.10, epsilon_decay=0.9995,
                 bins=(6, 5, 5, 5, 6, 5, 5), seed=0):
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.n_actions = env.n_actions
        self.rng = np.random.default_rng(seed)

        # 7维分箱: [x, y, theta, v, dx, dy, dtheta]
        self.bins = bins
        self.lo = np.array([0.0, 0.0, -math.pi, -1.6, -12.0, -12.0, -math.pi], dtype=np.float32)
        self.hi = np.array([24.0, 16.0, math.pi, 1.6, 12.0, 12.0, math.pi], dtype=np.float32)

        self.q = np.zeros(tuple(bins) + (self.n_actions,), dtype=np.float32)

    # ---------- 离散化 ---------- #
    def _features(self, state: np.ndarray) -> np.ndarray:
        """返回完整的7维状态。"""
        return np.asarray(state, dtype=np.float32)

    def discretize(self, state: np.ndarray) -> tuple:
        f = self._features(state)
        f = np.clip(f, self.lo, self.hi - 1e-6)
        ratio = (f - self.lo) / (self.hi - self.lo)
        idx = (ratio * np.array(self.bins)).astype(int)
        idx = np.clip(idx, 0, np.array(self.bins) - 1)
        return tuple(idx)

    # ---------- 策略 ---------- #
    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        if (not greedy) and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q[self.discretize(state)]))

    def update(self, s, a, r, s2, done):
        si = self.discretize(s)
        s2i = self.discretize(s2)
        target = r if done else r + self.gamma * np.max(self.q[s2i])
        self.q[si][a] += self.alpha * (target - self.q[si][a])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path):
        with open(path, "wb") as f:   # 写文件对象, 避免 np.save 自动追加 .npy
            np.save(f, self.q)

    def load(self, path):
        with open(path, "rb") as f:
            self.q = np.load(f)
