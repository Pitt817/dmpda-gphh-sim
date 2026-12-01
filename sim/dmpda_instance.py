# -*- coding: utf-8 -*-
"""
灭火场景异构多智能体动态联盟任务分配 —— 实例生成器（模型 v3）
=============================================================
火点模型（v3 式 \ref{eq:fire}）：
    火点 T_j = (t0_j, gamma_j, q0_j, loc_j)
    q_j(t) = max{0, q0_j + gamma_j*(t - t0_j) - A_j(t)}
    A_j(t) = ∫ U(C_j(τ)) dτ      # 累计压制量，U = Σu 线性可加

智能体模型（v3 新增灭火剂与机动异构）：
    u_k  : 灭火速率
    B_k  : 灭火剂容量
    r_k  : 灭火剂消耗速率（仅作业状态消耗）
    s_k  : 移动速度      -> 行驶时间 = 距离 / s_k
    tau_k: 单次补给耗时
    派生: G_k = u_k*B_k/r_k（满剂可压制总量）
          t_work_k = B_k/r_k（不补给可连续作业时长）

零第三方依赖（纯 Python + math + random）。

参考来源映射
------------
  本文件                      原型（相对 codes/refs/）
  -------------------------   -------------------------------------------
  euclid()                    MPDA_Preliminary/instanceGen.py:24
                              EuclideanDis()（原版用 scipy pdist，此处
                              改为 math.hypot 以去掉第三方依赖）
  gen_instance() 参数布局     MPDA_Preliminary/instanceGen.py:33-60
                              robPosLst / robVelLst / robAbiLst 三表、
                              100x100 工作空间、randomSeed 驱动
  depot 置于工作空间中心       MPDA_ACO 算例集（depot 50,50）+ 论文设定
  距离矩阵预计算              MPDA_ACO taskDisMat / rob2taskDisMat
  write_instance() 文本格式   MPDA_ACO/staticMpdaBenchmarkSet/*.txt
                              （rob_abi / task_rate / task_init_demand 等
                              键名沿用，新增 rob_B/rob_r/rob_s/rob_tau）
  t0 检测时刻                 四个开源仓库的算例均无此字段，按论文式(15)
                              自行生成（指数分布间隔）
"""

import math
import random
from typing import List, Tuple

# --------------------------------------------------------------------------- #
# 沿用 Gao et al. IEEE TCYB 2022 第 V 节的设定
# --------------------------------------------------------------------------- #
ABILITY_MEAN = 0.035                # 灭火速率均值 u_bar
ABILITY_VARIANCE = {                # L = 大方差；S = 小方差
    "L": ABILITY_MEAN / 2.0,
    "S": ABILITY_MEAN / 10.0,
}

GAMMA_RANGES = {                    # 火势增长率均值 γ̄ 的均匀区间
    "S": (0.01, 0.02),
    "M": (0.02, 0.05),
    "L": (0.05, 0.08),
}

DEFAULT_Q0 = 2.30                   # 检测到时的初始火势
DEFAULT_N_INIT = 10                 # 前 10 个火点为先验已知（t0 = 0）

# --------------------------------------------------------------------------- #
# v3 新增参数档位
# 取值的依据：t_work = B/r 应与"单个火点执行时长的若干倍"同量级，
# 使补给成为有意义的扰动而非决定性因素。
#   B ∈ [80,120], r ∈ [0.08,0.20]  =>  t_work ∈ [400, 1500]
#   G_k = u_k * t_work ≈ 0.035 * 800 ≈ 28
# --------------------------------------------------------------------------- #
DEFAULT_B_RANGE = (80.0, 120.0)     # 灭火剂容量 B_k
DEFAULT_R_RANGE = (0.08, 0.20)      # 消耗速率 r_k
DEFAULT_S_RANGE = (1.0, 1.0)        # 移动速度 s_k（默认匀速 1.0，与论文一致）
DEFAULT_TAU_RANGE = (5.0, 15.0)     # 单次补给耗时 τ_k


def euclid(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class Instance:
    """一个灭火场景实例。

    属性
    ----
    M, N        : 智能体数、火点数
    u           : list[float] 灭火速率
    B           : list[float] 灭火剂容量
    r           : list[float] 灭火剂消耗速率
    s           : list[float] 移动速度
    tau         : list[float] 单次补给耗时
    gamma       : list[float] 火势增长速率
    q0          : list[float] 初始火势
    t0          : list[float] 检测时刻（DMPDA 的动态来源）
    task_loc    : list[tuple] 火点坐标
    depot       : tuple 补给点坐标
    dist        : list[list[float]] 火点间距离矩阵
    d0_dist     : list[float] 补给点到各火点的距离
    """

    def __init__(self, M, N, u, B, r, s, tau,
                 gamma, q0, t0, task_loc, depot, dist, d0_dist,
                 name="", seed=0, workspace=100.0):
        self.M, self.N = M, N
        self.u, self.B, self.r, self.s, self.tau = u, B, r, s, tau
        self.gamma, self.q0, self.t0 = gamma, q0, t0
        self.task_loc, self.depot = task_loc, depot
        self.dist, self.d0_dist = dist, d0_dist
        self.name, self.seed, self.workspace = name, seed, workspace

    # --- v3 派生量 -------------------------------------------------------- #
    @property
    def G(self) -> List[float]:
        """G_k = u_k*B_k/r_k：满剂状态下可压制的火势总量（式 \ref{eq:budget}）。"""
        return [self.u[k] * self.B[k] / self.r[k] for k in range(self.M)]

    @property
    def t_work(self) -> List[float]:
        """t_k^work = B_k/r_k：不补给可连续作业的时长。"""
        return [self.B[k] / self.r[k] for k in range(self.M)]

    @property
    def ability(self) -> List[float]:
        """兼容旧名的别名，等价于 u。"""
        return self.u

    def travel_time(self, k: int, j: int) -> float:
        """智能体 k 从当前所在节点到火点 j 的行驶时间 = d / s_k。"""
        return self.d0_dist[j] / self.s[k]

    def travel_between(self, k: int, i: int, j: int) -> float:
        return self.dist[i][j] / self.s[k]

    def summary(self) -> str:
        su, gmax = sum(self.u), max(self.gamma)
        sg = sum(self.G)
        tw = self.t_work
        head = (f"{self.name}: M={self.M} N={self.N} | "
                f"Σu={su:.3f} γ̄={sum(self.gamma)/self.N:.4f} γmax={gmax:.4f} | "
                f"q0={self.q0[0]:.2f} | t0∈[{min(self.t0):.1f},{max(self.t0):.1f}]")
        feas = f"可行性 Σu>γmax: {su > gmax}"
        cap = (f" | ΣG={sg:.1f} | t_work∈[{min(tw):.0f},{max(tw):.0f}] "
               f"s∈[{min(self.s):.2f},{max(self.s):.2f}] τ∈[{min(self.tau):.1f},{max(self.tau):.1f}]")
        return head + " | " + feas + cap


def gen_instance(M=10, N=200, abi_var="L", gamma_level="S",
                 q0=DEFAULT_Q0, rho=1.0, n_init=DEFAULT_N_INIT,
                 workspace=100.0, seed=0,
                 b_range=DEFAULT_B_RANGE, r_range=DEFAULT_R_RANGE,
                 s_range=DEFAULT_S_RANGE, tau_range=DEFAULT_TAU_RANGE) -> Instance:
    """生成一个灭火场景实例。

    参数
    ----
    M, N        : 智能体数（10/15/20）、火点数（200/300/500）
    abi_var     : 灭火速率方差档 "L"=N(0.035, 0.035/2) / "S"=N(0.035, 0.035/10)
    gamma_level : 增长率档 "S"=U[.01,.02] / "M"=U[.02,.05] / "L"=U[.05,.08]
                  先采 γ̄_i ~ U[...]，再 γ_i ~ N(γ̄_i, γ̄_i/10)
    q0          : 初始火势（论文固定 2.30）
    rho         : 检测密度参数，见下方说明
    n_init      : 先验已知火点数（t0 = 0）
    b/r/s/tau   : 灭火剂容量、消耗速率、移动速度、补给耗时的采样区间
    """
    rng = random.Random(seed)
    depot = (workspace / 2.0, workspace / 2.0)

    # --- 智能体异构参数 ---
    sigma = ABILITY_VARIANCE[abi_var] if isinstance(abi_var, str) else abi_var
    u = [max(1e-4, rng.gauss(ABILITY_MEAN, sigma)) for _ in range(M)]
    B = [rng.uniform(*b_range) for _ in range(M)]
    r = [rng.uniform(*r_range) for _ in range(M)]
    s = [rng.uniform(*s_range) for _ in range(M)]
    tau = [rng.uniform(*tau_range) for _ in range(M)]

    # --- 火点位置 ---
    task_loc = [(rng.uniform(0, workspace), rng.uniform(0, workspace))
                for _ in range(N)]

    # --- 增长率 ---
    glo, ghi = (GAMMA_RANGES[gamma_level] if isinstance(gamma_level, str)
                else gamma_level)
    gamma = []
    for _ in range(N):
        gbar = rng.uniform(glo, ghi)
        gamma.append(max(1e-6, rng.gauss(gbar, gbar / 10.0)))
    gamma_bar = sum(gamma) / len(gamma)

    # --- 距离矩阵（行驶时间 = 距离 / s_k，故只存距离）---
    dist = [[0.0] * N for _ in range(N)]
    for i in range(N):
        li = task_loc[i]
        row = dist[i]
        for j in range(i + 1, N):
            d = euclid(li, task_loc[j])
            row[j] = d
            dist[j][i] = d
    d0_dist = [euclid(depot, loc) for loc in task_loc]

    # --- 检测时刻 ---
    # 式(15)：一个"平均处置周期"内应检测到 1/rho 个火点
    #   avg_period = (q0 + e_bar*γ̄) / (Σu - γ̄) + e_bar
    off = [dist[i][j] for i in range(N) for j in range(i + 1, N)]
    e_bar = sum(off) / len(off) if off else 0.0
    su = sum(u)
    denom = su - gamma_bar
    # 可行性约束是 Σu > γ_j ∀j，不能用均值 γ̄ 代替：个别火点可能
    # γ_j > Σu 而 γ̄ 仍小于 Σu，生成物理上永远压不住的实例。
    max_gamma = max(gamma)
    if su - max_gamma <= 1e-9:
        raise ValueError(
            f"不可行实例：Σu={su:.4f} <= max γ_j={max_gamma:.4f}"
            f"（γ̄={gamma_bar:.4f}），违反模型约束 6（要求 Σu > γ_j, ∀j）"
        )
    avg_period = (q0 + e_bar * gamma_bar) / denom + e_bar
    lam = 1.0 / (rho * avg_period)

    t0 = [0.0] * N
    acc = 0.0
    for j in range(n_init, N):
        acc += rng.expovariate(lam)
        t0[j] = acc

    av = abi_var if isinstance(abi_var, str) else "C"
    gl = gamma_level if isinstance(gamma_level, str) else "C"
    name = f"r{M}t{N}_{av}_{gl}"
    return Instance(M, N, u, B, r, s, tau, gamma, [q0] * N, t0, task_loc,
                    depot, dist, d0_dist, name=name, seed=seed,
                    workspace=workspace)


# --------------------------------------------------------------------------- #
# 手工构造实例（用于单元测试 / 解析验算）
# --------------------------------------------------------------------------- #
def make_manual(u, B, r, s, tau, gamma, q0, t0, task_loc,
                depot=(0.0, 0.0), name="manual") -> Instance:
    """直接给定全部参数构造实例，不经过随机采样。用于对照解析解。"""
    M, N = len(u), len(gamma)
    dist = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(i + 1, N):
            d = euclid(task_loc[i], task_loc[j])
            dist[i][j] = dist[j][i] = d
    d0_dist = [euclid(depot, loc) for loc in task_loc]
    return Instance(M, N, list(u), list(B), list(r), list(s), list(tau),
                    list(gamma), list(q0), list(t0), list(task_loc), depot,
                    dist, d0_dist, name=name)


# --------------------------------------------------------------------------- #
# 文件读写
# --------------------------------------------------------------------------- #
def write_instance(ins: Instance, path: str) -> str:
    """导出为类 MPDA_ACO 风格的文本文件，便于与其它代码库对照。"""
    lines = [
        f"robNum {ins.M}",
        f"taskNum {ins.N}",
        "depot %.6f %.6f" % ins.depot,
        "rob_u    " + " ".join(f"{x:.12f}" for x in ins.u),
        "rob_B    " + " ".join(f"{x:.12f}" for x in ins.B),
        "rob_r    " + " ".join(f"{x:.12f}" for x in ins.r),
        "rob_s    " + " ".join(f"{x:.12f}" for x in ins.s),
        "rob_tau  " + " ".join(f"{x:.12f}" for x in ins.tau),
        "task_rate " + " ".join(f"{x:.12f}" for x in ins.gamma),
        "task_init_demand " + " ".join(f"{x:.12f}" for x in ins.q0),
        "task_detect_time " + " ".join(f"{x:.12f}" for x in ins.t0),
        "task_x " + " ".join(f"{p[0]:.6f}" for p in ins.task_loc),
        "task_y " + " ".join(f"{p[1]:.6f}" for p in ins.task_loc),
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def read_instance(path: str) -> Instance:
    """读回 write_instance 导出的文件。"""
    d = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 2:
                d[p[0]] = p[1:]
    M, N = int(d["robNum"][0]), int(d["taskNum"][0])
    depot = (float(d["depot"][0]), float(d["depot"][1]))
    f1 = lambda k: [float(x) for x in d[k]]
    u, B, r, s, tau = f1("rob_u"), f1("rob_B"), f1("rob_r"), f1("rob_s"), f1("rob_tau")
    gamma, q0, t0 = f1("task_rate"), f1("task_init_demand"), f1("task_detect_time")
    xs, ys = f1("task_x"), f1("task_y")
    loc = list(zip(xs, ys))
    dist = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(i + 1, N):
            dd = euclid(loc[i], loc[j])
            dist[i][j] = dist[j][i] = dd
    d0 = [euclid(depot, l) for l in loc]
    import os
    return Instance(M, N, u, B, r, s, tau, gamma, q0, t0, loc, depot, dist, d0,
                    name=os.path.basename(path))


if __name__ == "__main__":
    for av in ("L", "S"):
        for gl in ("S", "M", "L"):
            ins = gen_instance(M=10, N=200, abi_var=av, gamma_level=gl, seed=1)
            gap = ins.t0[-1] / (ins.N - DEFAULT_N_INIT)
            print(ins.summary())
            print(f"    平均检测间隔 = {gap:.2f}")
