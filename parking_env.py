"""
ParkingEnv —— 自主泊车强化学习环境（自行车运动学模型）

状态 (7 维连续向量):
    [x, y, theta, v, dx, dy, dtheta]
    (x, y)      : 车辆后轴中心坐标 (m)
    theta       : 航向角 (rad)
    v           : 当前纵向速度 (m/s, 可为负表示倒车)
    (dx, dy)    : 目标车位中心相对后轴中心的位置偏差 (m)
    dtheta      : 目标航向与当前航向的角度偏差 (rad, 已归一化到 [-pi, pi])

动作 (离散):
    由 (纵向加速度 a, 前轮转角 phi) 的笛卡尔积离散化而成。
    默认 3 (加速度) x 5 (转角) = 15 个离散动作。

奖励:
    success_reward   成功泊车一次性奖励
    collision_penalty 碰撞/出界一次性惩罚
    step_penalty     每步恒常惩罚 (鼓励快速完成)
    progress 项       朝目标位姿靠近的稠密引导奖励 (势函数差分)

回合终止:
    成功     : 位置误差 < pos_tol, 角度误差 < ang_tol, |v| < vel_tol
    失败     : 车辆轮廓与边界或静态障碍物碰撞
    截断     : 达到 max_steps

接口与 Gymnasium 风格一致 (reset / step / render)，但不依赖 gymnasium 包。
"""

from __future__ import annotations
import math
import numpy as np


def wrap_to_pi(angle: float) -> float:
    """把角度归一化到 [-pi, pi]。"""
    return (angle + math.pi) % (2 * math.pi) - math.pi


class ParkingEnv:
    # ----------------------------- 初始化 ----------------------------- #
    def __init__(self, config: dict | None = None, seed: int | None = None):
        cfg = dict(self.default_config())
        if config:
            cfg.update(config)
        self.cfg = cfg

        # 场地与车辆几何
        self.x_min, self.x_max = 0.0, cfg["area_width"]
        self.y_min, self.y_max = 0.0, cfg["area_height"]
        self.L = cfg["wheelbase"]                 # 轴距
        self.car_len = cfg["car_length"]          # 车长 (碰撞矩形)
        self.car_wid = cfg["car_width"]           # 车宽
        # 后轴中心到车体几何中心的前向偏移量
        self.center_offset = cfg["car_length"] / 2.0 - cfg["rear_overhang"]

        self.dt = cfg["dt"]
        self.v_max = cfg["v_max"]
        self.max_steps = cfg["max_steps"]

        # 容差
        self.pos_tol = cfg["pos_tol"]
        self.ang_tol = math.radians(cfg["ang_tol_deg"])
        self.vel_tol = cfg["vel_tol"]

        # 奖励权重
        self.success_reward = cfg["success_reward"]
        self.collision_penalty = cfg["collision_penalty"]
        self.step_penalty = cfg["step_penalty"]
        self.k_progress = cfg["k_progress"]
        self.w_ang = cfg["w_ang"]                 # 角度误差在距离度量里的权重
        self.w_vel = cfg["w_vel"]                 # 近目标减速引导权重
        self.basin_bonus = cfg["basin_bonus"]     # 目标基地驻留奖励
        self.c_pos = cfg["c_pos"]                 # 稠密代价: 位置误差系数
        self.c_ang = cfg["c_ang"]                 # 稠密代价: 角度误差系数
        self.c_vel = cfg["c_vel"]                 # 稠密代价: 近目标速度系数
        self.start_dist_min = cfg["start_dist_min"]
        self.start_dist_max = cfg["start_dist_max"]
        self.default_start_dist_min = self.start_dist_min
        self.default_start_dist_max = self.start_dist_max
        self.default_heading_cone_deg = self.cfg["heading_cone_deg"]
        self.default_lateral_range = self.cfg["lateral_range"]

        # 离散动作集合
        accels = np.array(cfg["accel_set"], dtype=np.float32)
        steers = np.radians(np.array(cfg["steer_set_deg"], dtype=np.float32))
        self.actions = np.array([(a, s) for a in accels for s in steers],
                                dtype=np.float32)
        self.n_actions = len(self.actions)
        self.state_dim = 7
        # 连续动作 (SAC) 的物理上界: 与离散集合一致
        self.a_max = float(np.max(np.abs(accels)))
        self.phi_max = float(np.max(np.abs(steers)))
        self.action_dim = 2

        # 状态归一化尺度 (供神经网络使用)
        self._norm = np.array(
            [self.x_max, self.y_max, math.pi, self.v_max,
             self.x_max, self.y_max, math.pi], dtype=np.float32)

        self.rng = np.random.default_rng(seed)

        # 运行时变量
        self.x = self.y = self.theta = self.v = 0.0
        self.goal = np.zeros(3, dtype=np.float32)   # [x_g, y_g, theta_g]
        self.obstacles: list[np.ndarray] = []       # 每个为 (4,2) 角点
        self.steps = 0
        self._prev_dist = 0.0
        self.trajectory: list[tuple] = []

    @staticmethod
    def default_config() -> dict:
        return {
            "area_width": 24.0,
            "area_height": 16.0,
            "wheelbase": 2.5,
            "car_length": 4.0,
            "car_width": 1.8,
            "rear_overhang": 1.0,        # 后轴到车尾距离
            "dt": 0.1,
            "v_max": 1.5,
            "max_steps": 200,
            "pos_tol": 0.3,
            "ang_tol_deg": 10.0,
            "vel_tol": 0.1,
            "success_reward": 40.0,
            "collision_penalty": 30.0,
            "k_progress": 6.0,            # 势函数差分奖励系数
            "w_ang": 2.0,                 # 角度误差在势函数中的权重
            "w_vel": 2.0,                 # 近目标速度项在势函数中的权重
            "c_pos": 0.10, "c_ang": 0.20, "c_vel": 0.30, "step_penalty": 0.05,
            "basin_bonus": 1.5,           # (以下为保留项, 当前奖励未使用)
            "accel_set": [-1.5, -0.5, -0.2, 0.0, 0.2, 0.5, 1.5],
            "steer_set_deg": [-30.0, -15.0, -5.0, 0.0, 5.0, 15.0, 30.0],
            "heading_cone_deg": 12.0,     # 初始朝向相对车位朝向的随机锥角
            "lateral_range": 0.6,         # 起点相对车位中线的横向偏移范围
            "use_obstacles": True,
            "slot_clearance": 1.8,        # 车位两侧障碍间隙
            "start_dist_min": 2.0,        # 起点在车位后方的最小距离
            "start_dist_max": 4.0,        # 起点在车位后方的最大距离
        }

    # ----------------------------- 几何工具 ----------------------------- #
    def _car_corners(self, x: float, y: float, theta: float) -> np.ndarray:
        """返回车体碰撞矩形的 4 个角点 (按后轴参考点 + 前向偏移)。"""
        cx = x + self.center_offset * math.cos(theta)
        cy = y + self.center_offset * math.sin(theta)
        hl, hw = self.car_len / 2.0, self.car_wid / 2.0
        c, s = math.cos(theta), math.sin(theta)
        local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
        rot = np.array([[c, -s], [s, c]])
        return (local @ rot.T) + np.array([cx, cy])

    @staticmethod
    def _polys_overlap(p: np.ndarray, q: np.ndarray) -> bool:
        """分离轴定理 (SAT) 判断两个凸多边形是否相交。"""
        for poly in (p, q):
            n = len(poly)
            for i in range(n):
                edge = poly[(i + 1) % n] - poly[i]
                axis = np.array([-edge[1], edge[0]])
                norm = np.hypot(*axis)
                if norm < 1e-9:
                    continue
                axis = axis / norm
                pp = p @ axis
                qq = q @ axis
                if pp.max() < qq.min() or qq.max() < pp.min():
                    return False
        return True

    def _check_collision(self, x: float, y: float, theta: float) -> bool:
        corners = self._car_corners(x, y, theta)
        # 出界
        if (corners[:, 0].min() < self.x_min or corners[:, 0].max() > self.x_max or
                corners[:, 1].min() < self.y_min or corners[:, 1].max() > self.y_max):
            return True
        # 障碍物
        for obs in self.obstacles:
            if self._polys_overlap(corners, obs):
                return True
        return False

    @staticmethod
    def _rect(cx, cy, theta, length, width) -> np.ndarray:
        hl, hw = length / 2.0, width / 2.0
        c, s = math.cos(theta), math.sin(theta)
        local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
        rot = np.array([[c, -s], [s, c]])
        return (local @ rot.T) + np.array([cx, cy])

    # ----------------------------- 状态/奖励 ----------------------------- #
    def _distance_metric(self) -> float:
        """位姿距离度量: 位置误差 + 角度误差加权 + 近目标减速项 (势函数)。"""
        dx = self.goal[0] - self.x
        dy = self.goal[1] - self.y
        dth = wrap_to_pi(self.goal[2] - self.theta)
        pos_err = math.hypot(dx, dy)
        # 仅在接近目标 (1.5m 内) 时，把速度纳入势函数，鼓励减速停稳
        near = max(0.0, 1.0 - pos_err / 1.5)
        return pos_err + self.w_ang * abs(dth) + self.w_vel * abs(self.v) * near

    def _get_state(self) -> np.ndarray:
        # 相对位姿偏差表示在车体坐标系下:
        #   dx -> 纵向误差 (车头方向), dy -> 横向误差, dth -> 航向误差。
        gdx = self.goal[0] - self.x
        gdy = self.goal[1] - self.y
        c, s = math.cos(self.theta), math.sin(self.theta)
        dx = gdx * c + gdy * s
        dy = -gdx * s + gdy * c
        dth = wrap_to_pi(self.goal[2] - self.theta)
        return np.array([self.x, self.y, self.theta, self.v, dx, dy, dth],
                        dtype=np.float32)

    def normalize(self, state: np.ndarray) -> np.ndarray:
        """把状态缩放到大致 [-1, 1]，供神经网络输入。"""
        return (state / self._norm).astype(np.float32)

    def _is_success(self) -> bool:
        dx = self.goal[0] - self.x
        dy = self.goal[1] - self.y
        dth = wrap_to_pi(self.goal[2] - self.theta)
        return (math.hypot(dx, dy) < self.pos_tol and
                abs(dth) < self.ang_tol and abs(self.v) < self.vel_tol)

    # ----------------------------- 回合控制 ----------------------------- #
    def _sample_pose(self, margin: float) -> tuple:
        x = self.rng.uniform(self.x_min + margin, self.x_max - margin)
        y = self.rng.uniform(self.y_min + margin, self.y_max - margin)
        theta = self.rng.uniform(-math.pi, math.pi)
        return x, y, theta

    def _build_obstacles(self):
        """在目标车位两侧放置静态障碍 (停放的车)，保留可进入的空当。"""
        self.obstacles = []
        if not self.cfg["use_obstacles"]:
            return
        gx, gy, gth = self.goal
        # 车位法向 (垂直于车位朝向)，两侧各放一辆车
        nx, ny = -math.sin(gth), math.cos(gth)
        gap = self.car_wid + self.cfg["slot_clearance"]   # 车位宽度，留出余量
        for sign in (-1, 1):
            ox = gx + sign * gap * nx
            oy = gy + sign * gap * ny
            rect = self._rect(ox, oy, gth, self.car_len, self.car_wid)
            self.obstacles.append(rect)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.steps = 0
        margin = max(self.car_len, self.car_wid)

        # 反复采样目标与起点，确保两者自身无碰撞且彼此有距离 (保证可解)
        for _ in range(200):
            # 目标车位: 朝向接近水平/竖直的标准车位 + 小扰动
            gth = self.rng.choice([0.0, math.pi / 2, math.pi, -math.pi / 2])
            gth = wrap_to_pi(gth + self.rng.uniform(-0.15, 0.15))
            gx = self.rng.uniform(self.x_min + margin + 2, self.x_max - margin - 2)
            gy = self.rng.uniform(self.y_min + margin + 2, self.y_max - margin - 2)
            self.goal = np.array([gx, gy, gth], dtype=np.float32)
            self._build_obstacles()

            # 起点: 放在车位正后方 (沿车位朝向 -gth)，带横向偏移与小角度扰动，
            # 形成"开进车位并停稳"的泊车几何; 初始朝向大致对准车位 ± 锥角。
            fx, fy = math.cos(gth), math.sin(gth)       # 车位前向
            lx, ly = -math.sin(gth), math.cos(gth)      # 车位横向
            cone = math.radians(self.cfg["heading_cone_deg"])
            ok = False
            for _ in range(80):
                back = self.rng.uniform(self.start_dist_min, self.start_dist_max)
                lateral = self.rng.uniform(-self.cfg["lateral_range"],
                                           self.cfg["lateral_range"])
                sx = gx - back * fx + lateral * lx
                sy = gy - back * fy + lateral * ly
                if not (self.x_min + margin < sx < self.x_max - margin and
                        self.y_min + margin < sy < self.y_max - margin):
                    continue
                sth = wrap_to_pi(gth + self.rng.uniform(-cone, cone))
                self.x, self.y, self.theta, self.v = sx, sy, sth, 0.0
                if self._check_collision(sx, sy, sth):
                    continue
                # 目标位姿本身也不应与障碍碰撞
                save = (self.x, self.y, self.theta)
                self.x, self.y, self.theta = gx, gy, gth
                goal_clear = not self._check_collision(gx, gy, gth)
                self.x, self.y, self.theta = save
                if goal_clear:
                    ok = True
                    break
            if ok:
                break

        self.v = 0.0
        self.steps = 0
        self._prev_dist = self._distance_metric()
        self.trajectory = [(self.x, self.y, self.theta)]
        return self._get_state(), {}

    def step(self, action: int):
        """离散动作接口 (供 Q-learning / DQN 使用)。"""
        a, phi = self.actions[int(action)]
        return self._step_core(float(a), float(phi))

    def step_continuous(self, action):
        """连续动作接口 (供 SAC 使用)。action 为 [a_norm, phi_norm] ∈ [-1, 1],
        分别线性映射到 [-a_max, a_max] 与 [-phi_max, phi_max]。"""
        a = float(np.clip(action[0], -1.0, 1.0)) * self.a_max
        phi = float(np.clip(action[1], -1.0, 1.0)) * self.phi_max
        return self._step_core(a, phi)

    def _step_core(self, a: float, phi: float):
        # 自行车运动学模型 (后轴参考点)，半隐式欧拉积分
        self.v = float(np.clip(self.v + a * self.dt, -self.v_max, self.v_max))
        self.x += self.v * math.cos(self.theta) * self.dt
        self.y += self.v * math.sin(self.theta) * self.dt
        self.theta = wrap_to_pi(self.theta + self.v / self.L * math.tan(phi) * self.dt)
        self.steps += 1
        self.trajectory.append((self.x, self.y, self.theta))

        terminated = False
        truncated = False

        # 碰撞检测
        if self._check_collision(self.x, self.y, self.theta):
            reward = -self.collision_penalty
            terminated = True
            return self._get_state(), reward, terminated, truncated, {"event": "collision"}

        # 势函数差分 (potential-based) 奖励:
        #   reward = k * (Phi_prev - Phi_cur), 其中势 Phi = 位姿距离度量
        #   (位置误差 + 角度误差 + 近目标速度项)。
        #   该形式可证明不改变最优策略, 且同时避免两类退化:
        #     - 原地不动: 势不变 => 奖励≈0, 不优于向目标行驶;
        #     - 主动撞墙: 收益有界 (只能获得已靠近的那部分), 叠加碰撞惩罚后为负。
        #   再加上成功一次性奖励, "尽快停稳"成为唯一占优策略。
        cur_dist = self._distance_metric()
        reward = self.k_progress * (self._prev_dist - cur_dist) - self.step_penalty
        self._prev_dist = cur_dist

        # 成功判定
        if self._is_success():
            reward += self.success_reward
            terminated = True
            return self._get_state(), reward, terminated, truncated, {"event": "success"}

        # 超时截断
        if self.steps >= self.max_steps:
            truncated = True
            return self._get_state(), reward, terminated, truncated, {"event": "timeout"}

        return self._get_state(), reward, terminated, truncated, {}

    # ----------------------------- 可视化 ----------------------------- #
    def render(self, ax=None, show_traj: bool = True, title: str | None = None):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon as MplPoly
        created = False
        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 5))
            created = True
        ax.clear()
        ax.set_xlim(self.x_min - 1, self.x_max + 1)
        ax.set_ylim(self.y_min - 1, self.y_max + 1)
        ax.set_aspect("equal")
        # 边界
        ax.plot([self.x_min, self.x_max, self.x_max, self.x_min, self.x_min],
                [self.y_min, self.y_min, self.y_max, self.y_max, self.y_min],
                "k-", lw=1.5)
        # 障碍
        for obs in self.obstacles:
            ax.add_patch(MplPoly(obs, closed=True, facecolor="0.6",
                                 edgecolor="k", alpha=0.8))
        # 目标车位
        gcorners = self._rect(self.goal[0] + self.center_offset * math.cos(self.goal[2]),
                              self.goal[1] + self.center_offset * math.sin(self.goal[2]),
                              self.goal[2], self.car_len, self.car_wid)
        ax.add_patch(MplPoly(gcorners, closed=True, fill=False,
                             edgecolor="green", lw=2, linestyle="--"))
        ax.plot(self.goal[0], self.goal[1], "g*", ms=12)
        # 轨迹
        if show_traj and len(self.trajectory) > 1:
            traj = np.array(self.trajectory)
            ax.plot(traj[:, 0], traj[:, 1], "b-", lw=1, alpha=0.7)
        # 当前车辆
        car = self._car_corners(self.x, self.y, self.theta)
        ax.add_patch(MplPoly(car, closed=True, facecolor="tab:blue",
                             edgecolor="navy", alpha=0.8))
        ax.plot(self.x, self.y, "bo", ms=3)
        if title:
            ax.set_title(title)
        if created:
            return ax.figure, ax
        return ax


if __name__ == "__main__":
    # 简单自检: 随机策略跑若干回合，统计事件分布
    env = ParkingEnv(seed=0)
    print(f"state_dim={env.state_dim}, n_actions={env.n_actions}")
    events = {}
    for ep in range(20):
        s, _ = env.reset()
        assert s.shape == (7,)
        done = False
        while True:
            s, r, term, trunc, info = env.step(env.rng.integers(env.n_actions))
            if term or trunc:
                ev = info.get("event", "none")
                events[ev] = events.get(ev, 0) + 1
                break
    print("random-policy events:", events)
