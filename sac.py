"""
Soft Actor-Critic (SAC) 智能体 —— 连续动作版本 (任务二可选项)

直接以 7 维连续状态为输入, 输出二维连续动作 (归一化的加速度与前轮转角),
经环境 step_continuous 线性映射到物理范围。核心要素:
    随机高斯策略 + tanh 压缩 (有界动作);
    双 Q 评论家 (twin critics) + 目标网络, 取最小值缓解过高估计;
    最大熵目标, 温度系数 α 自动调节 (目标熵 = -动作维数);
    经验回放 + 软更新。

目标:  y = r + γ ( min_i Q_i^-(s', a') − α·logπ(a'|s') ),  a'~π(·|s')
评论家:  L_Q = Σ_i ( Q_i(s,a) − y )²
策略:    L_π = E[ α·logπ(a|s) − min_i Q_i(s,a) ]
温度:    L_α = −logα · ( logπ(a|s) + H_target )
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import random

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


class ContReplay:
    def __init__(self, capacity):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s2, d):
        self.buf.append((s, a, r, s2, d))

    def sample(self, n):
        b = random.sample(self.buf, n)
        s, a, r, s2, d = zip(*b)
        return (np.array(s, np.float32), np.array(a, np.float32),
                np.array(r, np.float32), np.array(s2, np.float32),
                np.array(d, np.float32))

    def __len__(self):
        return len(self.buf)


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=(256, 256)):
        super().__init__()
        self.l1 = nn.Linear(state_dim, hidden[0])
        self.l2 = nn.Linear(hidden[0], hidden[1])
        self.mu = nn.Linear(hidden[1], action_dim)
        self.log_std = nn.Linear(hidden[1], action_dim)

    def forward(self, s):
        h = F.relu(self.l1(s))
        h = F.relu(self.l2(h))
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), LOG_STD_MIN, LOG_STD_MAX)
        return mu, log_std

    def sample(self, s):
        mu, log_std = self.forward(s)
        std = log_std.exp()
        normal = torch.distributions.Normal(mu, std)
        u = normal.rsample()
        a = torch.tanh(u)
        # tanh 压缩的对数概率修正
        logp = normal.log_prob(u) - torch.log(1 - a.pow(2) + 1e-6)
        logp = logp.sum(dim=1, keepdim=True)
        return a, logp, torch.tanh(mu)


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=(256, 256)):
        super().__init__()
        def mk():
            return nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden[0]), nn.ReLU(),
                nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
                nn.Linear(hidden[1], 1))
        self.q1, self.q2 = mk(), mk()

    def forward(self, s, a):
        sa = torch.cat([s, a], dim=1)
        return self.q1(sa), self.q2(sa)


class SACAgent:
    continuous = True

    def __init__(self, env, hidden=(256, 256), lr=3e-4, gamma=0.99, tau=0.005,
                 buffer_size=200_000, batch_size=256, warmup=2000,
                 reward_scale=1.0, device=None, seed=0):
        self.env = env
        self.gamma = gamma
        self.reward_scale = reward_scale
        self.tau = tau
        self.batch_size = batch_size
        self.warmup = warmup
        self.action_dim = env.action_dim
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        self.rng = np.random.default_rng(seed)

        self.actor = Actor(env.state_dim, self.action_dim, hidden).to(self.device)
        self.critic = Critic(env.state_dim, self.action_dim, hidden).to(self.device)
        self.critic_t = Critic(env.state_dim, self.action_dim, hidden).to(self.device)
        self.critic_t.load_state_dict(self.critic.state_dict())

        self.a_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.c_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        # 自动温度
        self.target_entropy = -float(self.action_dim)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

        self.buffer = ContReplay(buffer_size)
        self.total_steps = 0
        # 与 DQN/Q-learning 接口对齐 (但 SAC 不用 epsilon, 这里仅占位)
        self.epsilon = 0.0
        self.epsilon_min = 0.0
        self.epsilon_decay = 1.0

    def _prep(self, s):
        return self.env.normalize(np.asarray(s, np.float32))

    @property
    def alpha(self):
        return self.log_alpha.exp().item()

    def act(self, state, greedy=False):
        # warmup 阶段随机探索 (训练时); 评估时用确定性均值动作
        if (not greedy) and self.total_steps < self.warmup:
            return self.rng.uniform(-1, 1, size=self.action_dim).astype(np.float32)
        s = torch.as_tensor(self._prep(state), device=self.device).unsqueeze(0)
        with torch.no_grad():
            a, _, mu = self.actor.sample(s)
            out = mu if greedy else a
        return out.squeeze(0).cpu().numpy()

    def remember(self, s, a, r, s2, done):
        self.buffer.push(self._prep(s), np.asarray(a, np.float32), r * self.reward_scale,
                         self._prep(s2), float(done))

    def update(self):
        self.total_steps += 1
        if len(self.buffer) < max(self.warmup, self.batch_size):
            return None
        s, a, r, s2, d = self.buffer.sample(self.batch_size)
        s = torch.as_tensor(s, device=self.device)
        a = torch.as_tensor(a, device=self.device)
        r = torch.as_tensor(r, device=self.device).unsqueeze(1)
        s2 = torch.as_tensor(s2, device=self.device)
        d = torch.as_tensor(d, device=self.device).unsqueeze(1)

        # ----- 评论家更新 -----
        with torch.no_grad():
            a2, logp2, _ = self.actor.sample(s2)
            q1t, q2t = self.critic_t(s2, a2)
            q_next = torch.min(q1t, q2t) - self.alpha * logp2
            y = r + self.gamma * (1 - d) * q_next
        q1, q2 = self.critic(s, a)
        c_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.c_opt.zero_grad(); c_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.c_opt.step()

        # ----- 策略更新 -----
        a_new, logp, _ = self.actor.sample(s)
        q1p, q2p = self.critic(s, a_new)
        qp = torch.min(q1p, q2p)
        a_loss = (self.alpha * logp - qp).mean()
        self.a_opt.zero_grad(); a_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.a_opt.step()

        # ----- 温度更新 -----
        alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad(); alpha_loss.backward(); self.alpha_opt.step()

        # ----- 目标网络软更新 -----
        with torch.no_grad():
            for tp, op in zip(self.critic_t.parameters(), self.critic.parameters()):
                tp.data.mul_(1 - self.tau).add_(self.tau * op.data)
        return float(c_loss.item())

    def decay_epsilon(self):
        pass

    def save(self, path):
        torch.save(self.actor.state_dict(), path)

    def load(self, path):
        self.actor.load_state_dict(torch.load(path, map_location=self.device))
