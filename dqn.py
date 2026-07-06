"""
深度 Q 网络 (DQN / Double DQN) 智能体 (任务二)

直接输入 7 维连续状态 (经归一化)，输出 15 个离散动作的 Q 值。
关键机制:
    经验回放 (Replay Buffer): 打破样本相关性，提高样本利用率;
    目标网络 (Target Network): 软更新, 稳定 TD 目标;
    Double DQN (可选): 用在线网络选动作、目标网络估值，缓解过高估计。

损失:  L = SmoothL1( Q(s,a),  r + gamma * Q_target(s', a*) )
其中 Double DQN:  a* = argmax_a Q_online(s', a)
     普通  DQN:  a* = argmax_a Q_target(s', a)
"""

from __future__ import annotations
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden=(128, 128)):
        super().__init__()
        layers, last = [], state_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        layers.append(nn.Linear(last, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (np.array(s, dtype=np.float32), np.array(a, dtype=np.int64),
                np.array(r, dtype=np.float32), np.array(s2, dtype=np.float32),
                np.array(d, dtype=np.float32))

    def __len__(self):
        return len(self.buf)


class DQNAgent:
    def __init__(self, env, hidden=(128, 128), lr=1e-3, gamma=0.99,
                 buffer_size=100_000, batch_size=128, tau=0.005,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.9995,
                 double=False, warmup=1000, reward_scale=1.0, device=None, seed=0):
        self.env = env
        self.gamma = gamma
        self.reward_scale = reward_scale       # 奖励缩放 (默认关闭)
        self.batch_size = batch_size
        self.tau = tau
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.double = double
        self.warmup = warmup
        self.n_actions = env.n_actions
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        self.rng = np.random.default_rng(seed)

        self.online = QNetwork(env.state_dim, self.n_actions, hidden).to(self.device)
        self.target = QNetwork(env.state_dim, self.n_actions, hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.opt = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)

    # 状态进网络前统一归一化
    def _prep(self, state):
        return self.env.normalize(np.asarray(state, dtype=np.float32))

    def act(self, state, greedy: bool = False) -> int:
        if (not greedy) and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        with torch.no_grad():
            s = torch.as_tensor(self._prep(state), device=self.device).unsqueeze(0)
            return int(self.online(s).argmax(dim=1).item())

    def remember(self, s, a, r, s2, done):
        self.buffer.push(self._prep(s), a, r * self.reward_scale, self._prep(s2), float(done))

    def update(self):
        if len(self.buffer) < max(self.warmup, self.batch_size):
            return None
        s, a, r, s2, d = self.buffer.sample(self.batch_size)
        s = torch.as_tensor(s, device=self.device)
        a = torch.as_tensor(a, device=self.device).unsqueeze(1)
        r = torch.as_tensor(r, device=self.device).unsqueeze(1)
        s2 = torch.as_tensor(s2, device=self.device)
        d = torch.as_tensor(d, device=self.device).unsqueeze(1)

        q = self.online(s).gather(1, a)
        with torch.no_grad():
            if self.double:
                next_a = self.online(s2).argmax(dim=1, keepdim=True)
                q_next = self.target(s2).gather(1, next_a)
            else:
                q_next = self.target(s2).max(dim=1, keepdim=True)[0]
            target = r + self.gamma * (1.0 - d) * q_next

        loss = F.smooth_l1_loss(q, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.opt.step()

        # 目标网络软更新
        with torch.no_grad():
            for tp, op in zip(self.target.parameters(), self.online.parameters()):
                tp.data.mul_(1 - self.tau).add_(self.tau * op.data)
        return float(loss.item())

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path):
        torch.save(self.online.state_dict(), path)

    def load(self, path):
        self.online.load_state_dict(torch.load(path, map_location=self.device))
        self.target.load_state_dict(self.online.state_dict())
