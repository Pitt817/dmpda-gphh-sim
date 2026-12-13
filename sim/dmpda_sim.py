# -*- coding: utf-8 -*-
"""
灭火场景异构多智能体动态联盟任务分配 —— 事件驱动仿真器（模型 v3）
=================================================================
架构参照 Yi Mei 组 GPHH 的 Java 实现（DecisionProcess + PriorityQueue<Event>
+ RoutingPolicy + PoolFilter + TieBreaker），此处用 heapq 替代 PriorityQueue。

------------------------------------
本文件每个关键结构都能在 refs/ 下的开源实现中找到原型：

  本文件                           原型（相对 codes/refs/）
  ------------------------------   ------------------------------------------
  Simulator 整体架构               maclachlanjj/gphhucarp (Java)
                                   DecisionProcess + PriorityQueue<Event>
                                   + PoolFilter + RoutingPolicy + TieBreaker
  __init__ 状态初始化              MPDA_Preliminary/Decode/decodeBase.py:114
                                   initStates()  —— rob.ability/vel、
                                   task.cState/cRate、decodeTime=0
  _execution_stage 取最早事件      MPDA_ACO/.../mpdaEventDecode.py:276
                                   findActionID() —— 扫描全部机器人取
                                   min(arriveTime, leaveTime)；此处改用
                                   heapq（与 Java 版优先队列同构，O(log n)）
  coalition[j] 联盟集合            MPDA_ACO:307 / decodeBase.py:311
                                   findCoordRobot() —— 取同 taskID 的机器人
  _refresh_task_events 共享 ct     MPDA_ACO:186-191
                                   coordLst = findCoordRobot(actionID)
                                   for coordID in coordLst:
                                       coordRob.leaveTime = leaveTime
                                   —— 同任务协同者共享同一离开时刻
  _on_complete 集体释放            MPDA_ACO:201-207
                                   task.cmpltTime = rob.leaveTime 后为
                                   coordLst 中每个机器人补发 leave 事件
  travel_time                      MPDA_ACO:365 / decodeBase.py:329
                                   calRoadDur() —— roadDur = dis / rob.vel
  _decide + _dispatch              MPDA_ACO:326 updateRobLeaveCond()
                                   —— 顺次找下一个未完成任务，且要求
                                   arriveTime <= cmpltTime（赶得上才去）
  ct = INF（能力不足等待支援）      MPDA_ACO:180 leaveTime = float_info.max
  filter_ / policy 分离            gphhucarp: PoolFilter / RoutingPolicy
                                   两个接口，使替换 RCS 时主循环不动

与原版的三处**必要**偏离（因模型 v3 与旧版 MPDA 不同，不可直接沿用）
--------------------------------------------------------------------
D1 火势模型：原版 cState *= exp(rate*dt)、完成判据为降到阈值 0.1；
   v3 为线性 q = q0 + γ(t-t0) - A(t)，完成判据为降到 0。故动力学重写。
D2 数据结构：原版每步线性扫描全部机器人（O(M)），此处用优先队列，
   以便塞入新增的 DEPLETE / REFILL 两类事件。
D3 新增灭火剂与强制补给、火势反弹、T^un/T^done 拆分：原版无对应实现。

相对论文（Gao et al. TCYB 2022）的三处 v3 扩展
---------------------------------------------
1. 灭火剂与强制补给
   智能体带 (B_k, r_k, tau_k)。仅在作业状态（隶属某联盟）消耗灭火剂：
       b_k(t) = B_k - r_k * w_k(t)          # w_k 为补给以来的累计作业时长
   b_k 归零时**强制**中断作业返回补给点，耗时 d_{k0}/s_k + tau_k，
   补给完成后 b_k 复位为 B_k、w_k 清零。补给不是决策点。

2. 异构移动速度 s_k
   行驶时间 = 距离 / s_k（论文中 s_k ≡ 1，此处为其推广）。

3. 火势反弹
   补给撤离使 |C_j| 减小、U(C_j) 下降，净速率 γ_j - U(C_j) 可能由负转正，
   火势重新上升。仿真器在每次联盟变动时重算扑灭时刻 ct_j。

事件类型（优先级：同时刻按 kind 升序处理）
------------------------------------------
COMPLETE(0) 火点扑灭，联盟集体释放
ARRIVE (1)  智能体抵达火点
DEPLETE(2) 灭火剂耗尽，个体强制撤离
REFILL (3) 补给完成，转为可用

建模假设（模型 v3 未明确之处，此处显式声明）
--------------------------------------------
A1 智能体在联盟中即视为作业状态，即使 U(C_j) <= γ_j（等待支援）也消耗灭火剂。
A2 行驶与补给途中不消耗灭火剂。
A3 联盟能力不足时智能体**原地等待支援**（与论文 Algorithm 2 line 13 一致），
   可用 wait_strategy="release" 改为放弃并释放。
"""

import heapq
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

# 事件类型（数值即同时刻的优先级）
COMPLETE, ARRIVE, DEPLETE, REFILL = 0, 1, 2, 3

# 智能体状态
IDLE, TRAVEL, WORK, BACK, FILLING = 0, 1, 2, 3, 4
STATE_NAME = {IDLE: "待命", TRAVEL: "前往", WORK: "作业",
              BACK: "返程", FILLING: "补给"}

INF = float("inf")
EPS = 1e-12
PENDING_TOL = 1e-9        # pending_u 负值容差（浮点增量累积），超出即判为状态不一致


class DeadlockError(RuntimeError):
    """所有智能体都在等待支援且无可执行事件时抛出。"""


@dataclass
class Event:
    time: float
    rob: int
    task: int
    kind: int
    epoch: int = 0

    def __lt__(self, other):
        return (self.time, self.kind) < (other.time, other.kind)


@dataclass
class SimResult:
    makespan: float = INF
    completed_all: bool = False
    ct: List[float] = field(default_factory=list)
    collab_sizes: List[int] = field(default_factory=list)
    n_events: int = 0
    n_decisions: int = 0
    n_refill: int = 0          # 补给次数
    n_deplete: int = 0         # 灭火剂耗尽次数
    n_rebound: int = 0         # 联盟缩减导致净速率由负转正的次数（火势反弹）
    n_realloc: int = 0         # 全量重分配次数（mode A/B）
    n_redirect: int = 0        # 受控局部改派次数（mode agent_r）
    max_residual: float = 0.0  # max|q(ct)|，应≈0，校验 ct 求解精度
    robot_busy_time: List[float] = field(default_factory=list)
    robot_work_time: List[float] = field(default_factory=list)
    log: List[str] = field(default_factory=list)


class Simulator:
    """反应式仿真器。

    参数
    ----
    ins      : Instance
    policy   : RCS 打分函数 (sim, rob, task, t) -> float，越大越优先
    filter_  : 候选过滤 (sim, rob, t, cands) -> cands，对应 PoolFilter
    mode     : "agent" = 方式一（智能体触发，逐个加入）
               "task"  = 方式二（任务触发，一次性构建联盟）
               "A"/"B" = v3 联盟重构（一般化触发 + 全量重分配）
               "agent_r" = agent + 受控局部改派（新火点出现时不一刀切锁在役者）
    wait_strategy : "stay"（能力不足时原地等待支援，论文一致）
                    "release"（能力不足时放弃并释放）
    lose_filter  : agent_r 的 lose 硬过滤开关（默认 True = 旧行为）。
                   True  = 模板直接禁止"抽走 k 会让原火点失守"的改派；
                   False = 不设禁令，把 lose 交给 GP 的 _t_lose 终端，
                           由 gain > 0 独自决定是否改派。
    """

    def __init__(self, ins, policy: Callable, filter_: Optional[Callable] = None,
                 mode: str = "agent", verbose: bool = False,
                 wait_strategy: str = "stay", phi: int = 10,
                 realloc_on_deplete: bool = True, arch: str = "single",
                 lose_filter: bool = True, paper_fail: bool = True):
        self.ins = ins
        # 三种架构，单树/旧双树路径一行不动：
        #   single: policy = (sim,k,j,t)->float
        #   dual  : policy = (h_P, h_A)，h_P(sim,j,t) 任务级，h_A(sim,k,j,t) 配对级
        #   cogp  : policy = (h_TPH, h_ASH)，h_TPH(sim,j,t) 任务级，
        #           h_ASH(sim,k,t) 智能体级（CoGP / Yu 2025）
        self.arch = arch
        self.dual = (isinstance(policy, (tuple, list)) and len(policy) == 2
                     and arch in ("dual", "cogp"))
        if self.dual:
            if mode != "A":
                raise ValueError("树对策略只支持 mode 'A'（用户拍板：B 保持单树）")
            self.policy_p, self.policy_a = policy
            self.policy = policy[1] if arch == "dual" else None
        else:
            self.policy_p = self.policy_a = None
            self.policy = policy
        if mode == "agent_r" and self.dual:
            raise ValueError("agent_r 只支持单树（受控改派需要一个配对级 f(k,j,t)）")
        self.filter_ = filter_
        self.mode = mode
        self.verbose = verbose
        self.wait_strategy = wait_strategy
        self.phi = phi
        # Q4 消融开关：DEPLETE 撤离是否触发全量重分配（仅 mode A/B 生效）
        self.realloc_on_deplete = realloc_on_deplete
        # agent_r：lose 硬过滤开关。True 保持历史语义（模板禁令），
        # False 把"抽走是否失守"降为 GP 输入特征，让 GP 自己学何时改派。
        self.lose_filter = lose_filter
        # P0（2026-12-12，对齐原文 Algorithm 2）：无增援可能时 U<=γ 即判失败，
        # 见 _hopeless。原行为是纯时钟熔断（tl=3*max(t0)+5000），坏规则会在
        # DEPLETE/REFILL 有限事件间长期空转到时钟到限。诊断脚本显式传
        # paper_fail=False 复现旧行为做改前/改后对照。
        self.paper_fail = paper_fail

        N, M = ins.N, ins.M
        self.N, self.M = N, M

        # --- 火点状态 ---
        self.detected = [False] * N
        self.completed = [False] * N
        # 性能优化(逐位等价)：_is_live[j] == detected[j] and not completed[j]，
        # 供 _sync_all 只推进活跃火点，跳过必然立即 return 的已完成/未检测火点。
        # 与 detected/completed 在同处 O(1) 维护，恒等式由验证脚本断言强制。
        self._is_live = [False] * N
        self.q = [0.0] * N
        self.t_last = [0.0] * N
        self.coalition = [set() for _ in range(N)]
        self.ct = [INF] * N
        self.first_start = [INF] * N
        self.final_coalition = [0] * N
        self.final_q = [0.0] * N
        self.archive: List[float] = []
        # 只读计数探针（2026-12-13）：不改仿真语义，仅记录紧急任务分支是否被
        # 真正激活、archive 达到过的峰值长度。用于验证论文机制是否通电。
        self.n_urgent_hits = 0
        self.archive_peak = 0
        self._cand_cache: Optional[List[int]] = None
        self._n_un_cache = 0          # 决策阶段内缓存的 |T^un(t)|
        self._n_idle_cache = 0        # 决策阶段内缓存的待命智能体数
        self.pending_u = [0.0] * N    # 在途智能体能力之和（增量维护，
                                      # 取代 _pending_power 的 O(M) 扫描）
        self._det_ptr = 0             # t0 升序，检测用指针推进（O(1) 摊还）

        # --- 智能体状态 ---
        self.rob_state = [IDLE] * M
        self.rob_task = [-1] * M             # 当前/目标火点
        self.rob_pos = [ins.depot] * M
        self.rob_epoch = [0] * M
        self.rob_target = [-1] * M           # 在途目标（供 cluster filter 参考）
        self.rob_arrive_t = [INF] * M        # 预计到达时刻
        self.rob_joined_t = [INF] * M        # 加入当前联盟的时刻（WORK 时有效，
                                             # 供原文 LCT 终端取最晚开始时刻）
        self.b = list(ins.B)                 # 剩余灭火剂
        self.b_t = [0.0] * M                 # 灭火剂上次结算时刻
        self.rob_busy = [0.0] * M            # 累计作业+行驶+返程时间
        self.rob_work = [0.0] * M            # 累计作业时间
        self.rob_last_t = [0.0] * M

        # --- 统计 ---
        self.t = 0.0
        self.n_events = 0
        self.n_decisions = 0
        self.n_refill = 0
        self.n_deplete = 0
        self.n_rebound = 0
        self.n_realloc = 0
        self.n_redirect = 0
        self.new_tasks_since_decision: List[int] = []  # agent_r：待评估改派的新火点
        self.log: List[str] = []

    # ===================================================================== #
    # 火势动力学
    # ===================================================================== #
    def _advance(self, j: int, t: float) -> None:
        """把火点 j 的火势推进到 t（分段线性积分）。"""
        if self.completed[j] or not self.detected[j]:
            return
        dt = t - self.t_last[j]
        if dt <= 0:
            return
        self.q[j] = max(0.0, self.q[j] + (self.ins.gamma[j] - self._coalition_power(j)) * dt)
        self.t_last[j] = t

    def _sync_all(self, t: float) -> None:
        # 逐位等价优化：迭代顺序仍按 range(N) 升序（与改前完全一致），
        # 只跳过 detected/completed 均为假的死火点——这些火点改前调用
        # _advance 也是在入口立即 return，无任何状态副作用。
        live = self._is_live
        for j in range(self.N):
            if live[j]:
                self._advance(j, t)

    def _coalition_power(self, j: int) -> float:
        """U(C_j) = Σ_{k∈C_j} u_k（式 \ref{eq:joint}），只含已抵达的智能体。"""
        u = self.ins.u
        return sum(u[k] for k in self.coalition[j])

    def _pending_power(self, j: int) -> float:
        """已指派但仍在途的智能体能力之和（由 pending_u 增量维护，O(1)）。"""
        return self.pending_u[j]

    def _clear_target(self, k: int) -> None:
        """清除在途目标并同步扣减 pending_u。"""
        tgt = self.rob_target[k]
        if tgt >= 0:
            self.pending_u[tgt] -= self.ins.u[k]
            self.rob_target[k] = -1
            # 自检断言：扣减后不得为负。负值意味着有派工路径只调用了本函数
            # 扣减、却没有在 _dispatch/_redispatch 里登记过在途能力——
            # 正是 2026-12-01 修复的 _dispatch 漏加 pending_u 那类 bug。
            assert self.pending_u[tgt] >= -PENDING_TOL, (
                f"pending_u[{tgt}]={self.pending_u[tgt]:.6g} < 0："
                f"r{k} 扣减的在途能力未登记，检查 _dispatch / _redispatch "
                f"是否漏了 pending_u[j] += u[k]")

    def check_invariants(self) -> bool:
        """自检：pending_u 非负且与在途目标严格对账，projected_power 非负。

        原版只查非负，重复登记（只加不减）会被放过；现按 TRAVEL 状态重建
        期望值逐火点核对，能同时抓漏登记和重复登记。
        """
        expected = [0.0] * self.N
        for k in range(self.M):
            if self.rob_state[k] == TRAVEL:
                j = self.rob_target[k]
                assert j >= 0, (
                    f"r{k} 为 TRAVEL 但 rob_target={j}")
                expected[j] += self.ins.u[k]
        for j in range(self.N):
            pu = self.pending_u[j]
            assert pu >= -PENDING_TOL, (
                f"pending_u[{j}]={pu:.6g} < 0")
            assert abs(pu - expected[j]) <= PENDING_TOL, (
                f"pending_u[{j}]={pu:.6g} 与在途目标对账值 {expected[j]:.6g} 不符："
                f"检查派工/改派路径是否漏登记或重复登记")
            u = self.projected_power(j)
            assert u >= -PENDING_TOL, (
                f"projected_power({j})={u:.6g} < 0，联盟能力失效")
        return True

    def projected_power(self, j: int) -> float:
        """含在途智能体的预期联盟能力。"""
        return self._coalition_power(j) + self._pending_power(j)

    def current_demand(self, j: int, t: float) -> float:
        """预测火点 j 在 t 时刻的火势（不改变状态）。"""
        if self.completed[j] or not self.detected[j]:
            return 0.0
        dt = t - self.t_last[j]
        return max(0.0, self.q[j] + (self.ins.gamma[j] - self._coalition_power(j)) * dt)

    # ===================================================================== #
    # 灭火剂
    # ===================================================================== #
    def _consume(self, k: int, t: float) -> None:
        """把智能体 k 的灭火剂结算到时刻 t（仅作业状态消耗，假设 A2）。"""
        if self.rob_state[k] == WORK:
            dt = t - self.b_t[k]
            if dt > 0:
                self.b[k] = max(0.0, self.b[k] - self.ins.r[k] * dt)
        self.b_t[k] = t

    def _deplete_time(self, k: int, t: float) -> float:
        """按当前余量预测灭火剂耗尽时刻。"""
        if self.ins.r[k] <= 0:
            return INF
        return t + self.b[k] / self.ins.r[k]

    def remaining_budget(self, k: int) -> float:
        """G_k^rem(t) = u_k * b_k(t) / r_k：剩余可压制总量。"""
        return self.ins.u[k] * self.b[k] / self.ins.r[k]

    # ===================================================================== #
    # P0：原文失败语义（2026-12-12）
    # ===================================================================== #
    def _hopeless(self) -> bool:
        """全局可用能力耗尽判定：满足时立即判实例失败（原文 Alg.2 的
        "事件推进到 t=∞ 即 return Error"在含灭火剂模型下的等价物）。

        四条同时满足才宣判（保守，宁缺勿滥）：
          1. 存在已检测未扑灭任务；
          2. 每个这样的任务把在途能力全算上仍 projected_power(j) <= γ_j
             —— 当前联盟与全部可用在途能力都压不住；
          3. 无 IDLE 智能体 —— 无立即可派之力；
          4. 无 BACK/FILLING 智能体 —— 无补给归来之力。

        满足时事件堆里不可能再有有效 COMPLETE（条件 2 排除 U>γ 的任务，
        联盟变动产生的事件由 epoch 作废），只剩已计入 pending 的 ARRIVE
        与只会减小联盟的 DEPLETE：没有任何事件能提升任一任务的压制能力，
        而火势持续增长。含灭火剂后 DEPLETE/REFILL 循环使"堆顶事件为 ∞"
        永不出现，故原 DeadlockError 触发不了，真实熔断只剩时钟 ——
        本判定把失败时刻从时钟上限提前到能力耗尽的实际时刻。
        惩罚适应度与时钟熔断同为 tl*3，对训练信号数值无影响。
        """
        tun = None
        for j in range(self.N):
            if self.detected[j] and not self.completed[j]:
                if self.projected_power(j) > self.ins.gamma[j] + EPS:
                    return False                # 条件 2：仍有压得住的任务
                tun = j
        if tun is None:
            return False                        # 条件 1：无已检测未扑灭任务
        for k in range(self.M):
            s = self.rob_state[k]
            if s == IDLE or s == BACK or s == FILLING:
                return False                # 条件 3/4：仍有增援可来
        return True

    def _fail_if_hopeless(self) -> None:
        if self.paper_fail and self._hopeless():
            raise DeadlockError(
                f"全局可用能力耗尽：仍剩 {self.n_un()} 个已检测火点未扑灭，"
                f"含在途均 U<=γ，且无待命/返补智能体（t={self.t:.2f}）")

    # ===================================================================== #
    # 检测
    # ===================================================================== #
    def _detect(self, t: float) -> List[int]:
        """t0 升序，故用指针推进，摊还 O(1)（原版每步全量扫描 O(N)）。"""
        newly = []
        t0, q0 = self.ins.t0, self.ins.q0
        while self._det_ptr < self.N and t0[self._det_ptr] <= t:
            j = self._det_ptr
            self.detected[j] = True
            self._is_live[j] = True
            self.q[j] = q0[j]
            self.t_last[j] = t0[j]
            self._advance(j, t)
            newly.append(j)
            self._det_ptr += 1
        if self.mode == "agent_r" and newly:
            self.new_tasks_since_decision.extend(newly)
        return newly

    def _undetected_next_time(self) -> Optional[float]:
        return self.ins.t0[self._det_ptr] if self._det_ptr < self.N else None

    # ===================================================================== #
    # 任务集合（v3：T^un / T^done 显式拆分）
    # ===================================================================== #
    def T_un(self) -> List[int]:
        """T^{un}(t)：已检测且未扑灭。"""
        return [j for j in range(self.N) if self.detected[j] and not self.completed[j]]

    def T_done(self) -> List[int]:
        """T^{done}(t)：已扑灭。"""
        return [j for j in range(self.N) if self.completed[j]]

    def _candidates(self) -> List[int]:
        return self.T_un()

    def n_un(self) -> int:
        return sum(1 for j in range(self.N)
                   if self.detected[j] and not self.completed[j])

    def n_idle(self) -> int:
        return sum(1 for k in range(self.M) if self.rob_state[k] == IDLE)

    def n_un_fast(self) -> int:
        """|T^un(t)|。决策阶段内由 _decision_stage 缓存，O(1)。

        GP 终端需要它，而每对（智能体, 火点）都重算一次 O(N) 会成为瓶颈。
        """
        return self._n_un_cache

    def n_idle_fast(self) -> int:
        """待命智能体数。决策阶段开始时缓存，O(1)。"""
        return self._n_idle_cache

    # ===================================================================== #
    # GP 终端集访问器（v3 第 IX 节）
    # ===================================================================== #
    def travel_time(self, k: int, j: int) -> float:
        """d_{ij}/s_k：智能体 k 到火点 j 的旅行时间。

        同 MPDA_ACO:365 / decodeBase.py:329 的 calRoadDur()（dis / rob.vel），
        旧版 vel 为每机器人常量，v3 中即 s_k。
        """
        px, py = self.rob_pos[k]
        tx, ty = self.ins.task_loc[j]
        d = ((px - tx) ** 2 + (py - ty) ** 2) ** 0.5
        return d / self.ins.s[k]

    def _travel(self, rob: int, task: int) -> float:
        return self.travel_time(rob, task)

    def elapsed(self, j: int, t: float) -> float:
        """t - t_{0,j}。"""
        return max(0.0, t - self.ins.t0[j])

    def coal_size(self, j: int) -> int:
        """|C_j|。"""
        return len(self.coalition[j])

    def suppression_gap(self, j: int) -> float:
        """γ_j - U(C_j)：>0 表示压不住。终端集中用于引导规则避免过度集中。"""
        return self.ins.gamma[j] - self._coalition_power(j)

    def net_rate(self, j: int) -> float:
        """U(C_j) - γ_j：>0 表示正在压制。"""
        return self._coalition_power(j) - self.ins.gamma[j]

    def release_time(self, k: int) -> float:
        """预计释放时刻（在途=到达时刻，作业=扑灭或耗尽中较早者，返程=补给完成）。"""
        if self.rob_state[k] == IDLE:
            return self.t
        if self.rob_state[k] in (TRAVEL, BACK, FILLING):
            return self.rob_arrive_t[k]
        # WORK
        j = self.rob_task[k]
        U = self._coalition_power(j)
        g = self.ins.gamma[j]
        ct = (self.t + self.q[j] / (U - g)) if U > g + EPS else INF
        return min(ct, self._deplete_time(k, self.t))

    # ===================================================================== #
    # 决策阶段
    # ===================================================================== #
    def _decide(self, rob: int, t: float) -> Optional[int]:
        # 对应 MPDA_ACO:326 updateRobLeaveCond()：顺次找下一个未完成任务，
        # 并要求 arriveTime <= cmpltTime（赶得上才去）。原版由编码序列决定
        # 顺序，此处改为由 policy（即 RCS / GP 树）打分决定。
        cands = self._cand_cache if self._cand_cache is not None \
            else self._candidates()
        if not cands:
            return None
        if self.filter_ is not None:
            cands = self.filter_(self, rob, t, cands)
            if not cands:
                return None
        best, best_score = None, -INF
        for j in cands:
            s = self.policy(self, rob, j, t)
            if s > best_score:
                best, best_score = j, s
        self.n_decisions += 1
        return best

    def _try_redirect(self, t: float, heap: list) -> None:
        """受控局部改派（mode agent_r，2026-12-01 方案 v1）。

        新检测到的火点出现时，在空闲智能体照常接单之后评估在役者：
        只对「抽走后原火点不失守」且「改派净收益 > 0」的在役者改派。
        三道隔离保证不触发 A 模式的全量洗牌正反馈：
          1. 非全量：只针对 new_tasks_since_decision 里的新火点；
          2. lose 硬过滤（lose_filter=True 时启用）：抽走 k 后原联盟
             U−u_k ≤ γ 的直接跳过；开关关闭时不设模板禁令，该信息由
             GP 的 lose 终端（gp_core._t_lose）作为输入特征提供；
          3. 收益门槛：f(k,j_new,t) − f(k,j_old,t) > 0 才改（无人为阈值）。
        """
        targets = [j for j in self.new_tasks_since_decision
                   if self.detected[j] and not self.completed[j]]
        self.new_tasks_since_decision.clear()
        if not targets or self.policy is None:
            return

        # 在役者：WORK / TRAVEL（IDLE 已由 _decision_stage 处理过）
        busy = [k for k in range(self.M)
                if self.rob_state[k] in (WORK, TRAVEL)]
        if not busy:
            return

        for j_new in targets:
            # 每个新火点独立评估；已派去的不再重复
            for k in list(busy):
                st = self.rob_state[k]
                if st not in (WORK, TRAVEL):
                    continue
                j_old = self.rob_task[k]
                if j_old < 0 or self.completed[j_old]:
                    continue
                # 隔离 2（可由 --lose-filter 关闭）：抽走 k 会让原火点失守 → 跳过。
                # 关闭时不做模板禁令，lose 交给 GP 终端，由 gain > 0 独自决定。
                lose = (self.projected_power(j_old) - self.ins.u[k]
                        <= self.ins.gamma[j_old] + EPS)
                if self.lose_filter and lose:
                    continue
                # 隔离 3：改派净收益（同一棵树换 j 调用，终端语义自动切换）
                gain = (self.policy(self, k, j_new, t)
                        - self.policy(self, k, j_old, t))
                if not (gain > 0.0):
                    continue
                # 执行改派：先摘出原联盟/在途，再重派。
                # 反弹快照必须与 _refresh_task_events 的 U_now 同口径
                # （均不含在途），否则 n_rebound 会把在途支援误报成反弹。
                # lose 判定仍用 projected_power（含在途，判是否真失守）。
                prev_U = self._coalition_power(j_old)
                if st == WORK:
                    self.coalition[j_old].discard(k)
                else:
                    self._clear_target(k)      # 扣减 pending_u[j_old]
                self._redispatch(k, j_new, t, heap)
                self.n_redirect += 1
                busy.remove(k)                 # 一个 k 只改派一次
                # 原火点联盟缩减 → 重排事件 + 反弹判定
                self._refresh_task_events(j_old, t, heap, prev_U=prev_U)
                if self.verbose:
                    self.log.append(
                        f"  t={t:8.2f} 受控改派 r{k}: T{j_old} -> T{j_new} "
                        f"(收益 {gain:.4f})")

    def _dispatch(self, k: int, j: int, t: float, heap: list) -> None:
        travel = self.travel_time(k, j)
        arrive_t = t + travel
        self.rob_state[k] = TRAVEL
        self.rob_task[k] = j
        self.rob_target[k] = j
        self.rob_arrive_t[k] = arrive_t
        self.rob_epoch[k] += 1
        self.rob_last_t[k] = t
        # 登记在途能力，与 _on_arrive -> _clear_target 的扣减严格配对。
        # 漏掉这一行会让 pending_u 只减不加变负，projected_power 被抵消成 0。
        self.pending_u[j] += self.ins.u[k]
        heapq.heappush(heap, Event(arrive_t, k, j, ARRIVE, self.rob_epoch[k]))
        if self.verbose:
            self.log.append(f"  t={t:8.2f} 派工 r{k} -> T{j} "
                            f"(行驶 {travel:.2f}, 预期到达 {arrive_t:.2f}, "
                            f"余剂 {self.b[k]:.1f})")

    def _decision_stage(self, idle: List[int], t: float, heap: list) -> List[int]:
        """返回未能指派的智能体列表。"""
        # GP 终端 nun/nidle 的 O(1) 快照。A/B 由 _compute_scores(T,K,t) 写入；
        # agent/agent_r/task 必须在此写入，否则这两个终端恒为 0，
        # 默认模式下训练信号失效（2026-12-01 bug 修复）。
        self._n_un_cache = self.n_un()
        self._n_idle_cache = sum(1 for k in range(self.M)
                                 if self.rob_state[k] == IDLE)
        if self.mode in ("agent", "agent_r"):
            unassigned = []
            # 论文 Algorithm 1 line 5：按能力升序，弱的先挑
            for k in sorted(idle, key=lambda k: self.ins.u[k]):
                j = self._decide(k, t)
                if j is None:
                    unassigned.append(k)
                else:
                    self._dispatch(k, j, t, heap)
            return unassigned

        # ---- 方式二：任务触发，一次性构建联盟 ----
        # 候选火点的**先后顺序**由 RCS 决定（取池中智能体对该火点的最高分），
        # 这样 GP 进化出的规则在方式二下同样有作用；联盟成员则按"最近优先"
        # 逐个加入，直到 U(C_j) 超过 γ_j。
        pool = sorted(idle, key=lambda k: self.ins.u[k], reverse=True)
        cands = self._candidates()
        if pool:
            cands.sort(key=lambda j: -max(self.policy(self, k, j, t)
                                          for k in pool))
        for j in cands:
            if not pool:
                break
            U = self.projected_power(j)
            if U > self.ins.gamma[j] + EPS:
                continue                       # 已有人在管
            chosen = []
            while U <= self.ins.gamma[j] + EPS and pool:
                k = min(pool, key=lambda k: self.travel_time(k, j))
                pool.remove(k)
                chosen.append(k)
                U += self.ins.u[k]
            if U > self.ins.gamma[j] + EPS:
                for k in chosen:
                    self._dispatch(k, j, t, heap)
                if self.verbose:
                    self.log.append(f"  t={t:8.2f} 联盟 T{j} <- {chosen}")
            else:
                # 剩余智能体凑不出足够压制能力：归还 pool，等待后续火点或支援。
                # （此处若直接丢弃 chosen，这些智能体会永久消失，仿真提前终止。）
                pool.extend(chosen)
        return pool

    # ===================================================================== #
    # v3 联盟重构：一般化触发 + 全量重分配（mode "A" / "B"）
    # --------------------------------------------------------------------- #
    # 触发规则（方案 v3 §3.1）：外部环境事件导致 T_un(t) 或 K(t) 变化 ->
    # 对 T_un 全集执行一次全量重分配。实现上不做状态差分，而由
    # _next_event_realloc 的**外部事件白名单**驱动（§3.4 自激排除）：
    # 重分配自身引起的改派 / 状态变化不回触。
    #
    # 火势动力学要求 coalition[j] 始终表示「已抵达作业者」，在途者记在
    # pending_u[j]。故「清空联盟→重建」是逻辑上的（重新求解全部 C_j），
    # 物理上只对**真正变化的指派**做改派，dt=0 不推进火势。
    #
    # 打分必须在清空前用**真实状态**完成：终端 gap / csz / rel 依赖当前
    # 联盟，若先清空会让所有任务的 gap 退化为 γ_j，GP 失去态势感知。
    # ===================================================================== #
    def _compute_scores(self, T, K, t):
        """重分配开始前预计算分数。

        single/dual：对每个 (k,j) 调配对级 policy。
        cogp：ASH 是智能体级，每个 k 只算一次分，对全部 j 复用——这正是
              CoGP 两阶段模板「先按 TPH 选任务、再按 ASH 选智能体」的解码。
        """
        self._cand_cache = T
        self._n_un_cache = len(T)
        self._n_idle_cache = sum(1 for k in K
                                 if self.rob_state[k] == IDLE)
        sc = {}
        if self.arch == "cogp":
            agent_score = {k: self.policy_a(self, k, t) for k in K}
            for k in K:
                for j in T:
                    sc[(k, j)] = agent_score[k]
            return sc
        for k in K:
            for j in T:
                sc[(k, j)] = self.policy(self, k, j, t)
        return sc

    def _build_A(self, T, K, t, sc):
        """方式 A：任务按优先级降序，逐个按 RCS 降序吸纳成员至 U>γ。

        单树：任务优先级 = max_k sc(k,j)（与既有方式二一致，保证结果可比）。
        双树：任务优先级由树 P 独立给出 h_P(sim,j,t)，吸纳顺序仍由树 A
        的 sc 决定——两职责解耦，GP 可分别学"哪个火点更急"与"谁去合适"。
        U(C_j) > γ_j 为硬可行性下界（Q3），「先吸纳谁」全由 RCS 决定。
        """
        u, g = self.ins.u, self.ins.gamma
        if self.dual:
            # dual 与 cogp 都按任务级树（P / TPH）排序；差别只在吸纳用的
            # sc 是配对级（dual）还是智能体级（cogp）。
            order = sorted(T, key=lambda j: (-self.policy_p(self, j, t), j))
        else:
            order = sorted(T, key=lambda j: (-max(sc[(k, j)] for k in K), j))
        pool = set(K)
        assign = {k: -1 for k in K}
        for j in order:
            U = 0.0
            while U <= g[j] + EPS and pool:
                # 同分时按 k 升序，保证确定性
                k = max(pool, key=lambda k: (sc[(k, j)], -k))
                pool.remove(k)
                assign[k] = j
                U += u[k]
        return assign

    def _build_B(self, T, K, t, sc):
        """方式 B：平行联盟（非 overlapping，Q1 定案）。

        阶段 1 任务集构建：每个 k 独立对 T_un 全部任务算 bid，形成偏好；
        阶段 2 冲突解决：全部 (k,j) 按 bid 全局降序依次确立指派，
        「k 只被指派一次」= 非 overlapping，「U[j]>γ_j」= 任务已满。
        这等价于 Tang et al. 的 winning matrix 共识：bid 最高者胜，
        落败者（任务已满或已有归属）自动转投自己的次优任务。
        bid 复用 RCS 打分（不新增 GP 终端），保证 A/B 训练结果可比。
        """
        u, g = self.ins.u, self.ins.gamma
        bids = []
        for k in K:
            for j in T:
                cap = min(1.0, u[k] / max(g[j], EPS))
                bids.append((sc[(k, j)] * cap, k, j))
        # bid 降序；同分按 k（时间戳）升序、j 升序 tie-break
        bids.sort(key=lambda x: (-x[0], x[1], x[2]))
        assign = {k: -1 for k in K}
        U = {j: 0.0 for j in T}
        for _, k, j in bids:
            if assign[k] >= 0:
                continue                  # 已有归属 -> 转次优（非 overlapping）
            if U[j] > g[j] + EPS:
                continue                  # 任务已满（硬下界已达）
            assign[k] = j
            U[j] += u[k]
        return assign

    def _restore(self, k, j):
        """重分配后目标不变：恢复原在途 / 作业状态，不动 rob_epoch。"""
        if self.rob_state[k] == WORK:
            self.coalition[j].add(k)
        elif self.rob_state[k] == TRAVEL:
            self.rob_target[k] = j
            self.pending_u[j] += self.ins.u[k]

    def _redispatch(self, k, j, t, heap):
        """新指派或改派：从当前 rob_pos 重算 travel，作废旧事件。"""
        self._consume(k, t)
        self.rob_busy[k] += t - self.rob_last_t[k]
        self.rob_last_t[k] = t
        self.rob_epoch[k] += 1
        e = self.rob_epoch[k]
        travel = self.travel_time(k, j)
        arrive_t = t + travel
        self.rob_state[k] = TRAVEL
        self.rob_task[k] = j
        self.rob_target[k] = j
        self.rob_arrive_t[k] = arrive_t
        self.rob_joined_t[k] = INF
        self.pending_u[j] += self.ins.u[k]
        heapq.heappush(heap, Event(arrive_t, k, j, ARRIVE, e))
        if self.verbose:
            self.log.append(f"  t={t:8.2f} 重分配 r{k} -> T{j} "
                            f"(行驶 {travel:.2f}, 到达 {arrive_t:.2f})")

    def _release(self, k, t):
        """重分配后未获指派：回 IDLE，作废旧事件。"""
        self._consume(k, t)
        self.rob_busy[k] += t - self.rob_last_t[k]
        self.rob_last_t[k] = t
        self.rob_epoch[k] += 1
        self.rob_state[k] = IDLE
        self.rob_task[k] = -1
        self.rob_joined_t[k] = INF

    def _reallocate(self, t: float, heap: list) -> None:
        """全量重分配：对 T_un 全集重新求解所有联盟（逻辑清空→重建）。"""
        T = self.T_un()
        if not T:
            return
        K = [k for k in range(self.M)
             if self.rob_state[k] not in (BACK, FILLING)]
        if not K:
            return
        self.n_realloc += 1

        sc = self._compute_scores(T, K, t)
        assign = (self._build_A(T, K, t, sc) if self.mode == "A"
                  else self._build_B(T, K, t, sc))

        # 重分配前的目标：WORK 用 rob_task，TRAVEL 用 rob_target，IDLE 用 -1
        old = {}
        for k in K:
            s = self.rob_state[k]
            old[k] = (self.rob_target[k] if s == TRAVEL else
                      self.rob_task[k] if s == WORK else -1)

        prev_U = {j: self._coalition_power(j) for j in T}

        # 逻辑清空：把 K 从各自 coalition / pending 中摘出（dt=0）
        for j in T:
            self.coalition[j].difference_update(K)
        for k in K:
            self._clear_target(k)

        # 重建：只有目标变化的智能体才真正改动物理状态
        for k in K:
            j = assign.get(k, -1)
            if j >= 0 and j == old[k]:
                self._restore(k, j)
            elif j >= 0:
                self._redispatch(k, j, t, heap)
            else:
                self._release(k, t)

        # 事件重排 + 反弹判定（结果，非触发）
        # coalition 为空且原本也压不住的任务跳过，避免把「新任务尚未有人
        # 抵达」误计为反弹（n_rebound 是统计口径，不影响 makespan）。
        for j in T:
            if self.coalition[j] or prev_U[j] > self.ins.gamma[j] + EPS:
                self._refresh_task_events(j, t, heap, prev_U=prev_U[j])
        self._cand_cache = None

    def _next_event_realloc(self, heap: list) -> Optional[str]:
        """推进到下一个**外部事件**，返回触发类型；None 表示无可推进。

        白名单（方案 v3 §3.3）：new_task / complete / idle(抵达即空闲) /
        refill / deplete(受 --realloc-on-deplete 开关)。
        正常 ARRIVE（TRAVEL→WORK）是上次分配的结果，不触发（自激排除）。
        """
        while True:
            nxt_det = self._undetected_next_time()
            if not heap:
                if nxt_det is None:
                    return None
                if nxt_det > self.t:
                    self._sync_all(nxt_det)
                    self.t = nxt_det
                self._detect(nxt_det)
                return "new_task"
            if nxt_det is not None and nxt_det < heap[0].time:
                self._sync_all(nxt_det)
                self._detect(nxt_det)
                self.t = nxt_det
                return "new_task"
            ev = heapq.heappop(heap)
            if ev.epoch != self.rob_epoch[ev.rob]:
                continue                      # 过期事件
            self.n_events += 1
            t = ev.time
            if t == INF:
                raise DeadlockError(
                    f"推进到 ∞：仍剩 {self.n_un()} 个火点未扑灭，"
                    f"且所有智能体都在等待支援（Σu <= γ）")
            self._sync_all(t)
            self.t = t

            if ev.kind == ARRIVE:
                rel = self._on_arrive(ev.rob, ev.task, t, heap)
                if rel:
                    return "idle"
                continue                      # 正常抵达：不触发
            if ev.kind == COMPLETE:
                if self.completed[ev.task]:
                    continue
                self._on_complete(ev.task, t, heap)
                return "complete"
            if ev.kind == DEPLETE:
                if self.rob_state[ev.rob] != WORK or self.completed[ev.task]:
                    continue
                self.n_deplete += 1
                self._send_back(ev.rob, t, heap)
                if self.realloc_on_deplete:
                    return "deplete"
                continue
            # REFILL
            self._on_refill(ev.rob, t)
            return "refill"

    def _run_realloc(self, max_steps: int, time_limit: float) -> SimResult:
        """mode A/B 的独立主循环。旧 run() 分支完全不动，保证回归可验证。"""
        # 防御性兜底：run_gphh.tl_of 与 gphh._time_limit 现统一为有限值
        # 3*max(t0)+5000，正常路径不会再传 INF；这里仅防止未来有人直接以
        # run(time_limit=INF) 调用 A/B 时发散实例空转到 max_steps 上限。
        # 发散实例本就判未完成（惩罚值不变），只是避免空转拖慢评估。
        if time_limit == INF:
            time_limit = 50.0 * max(self.ins.t0) + 1e5
        res = SimResult()
        heap: list = []
        self._detect(0.0)
        self._reallocate(0.0, heap)            # 初始触发（t=0）
        steps = 0
        while not all(self.completed):
            steps += 1
            if steps > max_steps or self.t > time_limit:
                break
            trig = self._next_event_realloc(heap)
            if trig is None:
                break
            self._reallocate(self.t, heap)
            self._fail_if_hopeless()

        # 时限只在循环顶部检查：若最后一个 COMPLETE 发生在 tl 之后，
        # all(completed) 会让循环直接退出而绕过检查。收尾统一按时钟复核。
        completed = all(self.completed) and self.t <= time_limit
        res.completed_all = completed
        res.makespan = max(self.ct) if completed else INF
        res.ct = list(self.ct)
        res.collab_sizes = list(self.final_coalition)
        done = [abs(self.final_q[j]) for j in range(self.N) if self.completed[j]]
        res.max_residual = max(done) if done else 0.0
        res.n_events = self.n_events
        res.n_decisions = self.n_decisions
        res.n_refill = self.n_refill
        res.n_deplete = self.n_deplete
        res.n_rebound = self.n_rebound
        res.n_realloc = self.n_realloc
        res.robot_busy_time = list(self.rob_busy)
        res.robot_work_time = list(self.rob_work)
        # 仿真收尾自检：pending_u / projected_power 非负、TRAVEL 必有目标。
        # 任何派工路径漏登记在途能力都会在这里被抓到，而不是污染适应度。
        self.check_invariants()
        res.log = self.log
        return res

    # ===================================================================== #
    # 联盟事件刷新（v3 核心：联盟变动 -> 重算 ct）
    # ===================================================================== #
    def _refresh_task_events(self, j: int, t: float, heap: list,
                             prev_U: Optional[float] = None) -> None:
        """联盟变动后，为联盟中每个成员重排 COMPLETE 与 DEPLETE 事件。

        同时实现火势反弹（v3 第 5 节）：成员撤离使 U(C_j) 降到 γ_j 以下时，
        净速率 γ_j - U(C_j) 由负转正，火势重新上升，此时不产生 COMPLETE 事件。

        prev_U 为变动**前**的联盟能力快照，用于判定反弹。

        对应 MPDA_ACO:186-191：coordLst = findCoordRobot(actionID) 后
        令每个协同者的 leaveTime 都等于同一个 leaveTime（共享离开时刻）。
        """
        g = self.ins.gamma[j]
        U_now = self._coalition_power(j)

        # 反弹：变动前压得住（U > γ），变动后压不住（U <= γ）
        if prev_U is not None and prev_U > g + EPS and U_now <= g + EPS:
            self.n_rebound += 1
            if self.verbose:
                self.log.append(
                    f"  t={t:8.2f} 反弹 T{j}: U {prev_U:.4f}->{U_now:.4f} "
                    f"<= γ={g:.4f}, 火势回升 q={self.q[j]:.3f}")

        coal = self.coalition[j]
        if not coal:
            return
        for k in coal:
            self._consume(k, t)

        U = U_now
        ct = (t + self.q[j] / (U - g)) if U > g + EPS else INF

        for k in coal:
            self.rob_epoch[k] += 1
            e = self.rob_epoch[k]
            if ct < INF:
                heapq.heappush(heap, Event(ct, k, j, COMPLETE, e))
            dt = self._deplete_time(k, t)
            if dt < INF:
                heapq.heappush(heap, Event(dt, k, j, DEPLETE, e))

    # ===================================================================== #
    # 事件处理
    # ===================================================================== #
    def _on_arrive(self, k: int, j: int, t: float, heap: list) -> List[int]:
        """抵达火点。返回需要重新决策的智能体列表。"""
        self._consume(k, t)                       # 途中不消耗，仅结算时间戳
        self.rob_busy[k] += t - self.rob_last_t[k]
        self.rob_last_t[k] = t
        self._clear_target(k)

        if self.completed[j]:
            self.rob_state[k] = IDLE
            self.rob_task[k] = -1
            if self.verbose:
                self.log.append(f"  t={t:8.2f} 抵达 r{k} -> T{j} 已扑灭，改派")
            return [k]

        # 若余量已空（异常情形），直接去补给
        if self.b[k] <= EPS:
            return self._send_back(k, t, heap)

        if not self.coalition[j]:
            self.first_start[j] = t
        self.coalition[j].add(k)
        self.rob_state[k] = WORK
        self.rob_task[k] = j
        self.rob_pos[k] = self.ins.task_loc[j]
        self.rob_joined_t[k] = t

        U = self._coalition_power(j)
        g = self.ins.gamma[j]
        if U <= g + EPS and self.wait_strategy == "release":
            self.coalition[j].discard(k)
            self.rob_state[k] = IDLE
            self.rob_task[k] = -1
            self.rob_joined_t[k] = INF
            if self.verbose:
                self.log.append(f"  t={t:8.2f} 抵达 r{k} -> T{j} 能力不足，放弃")
            return [k]

        self._refresh_task_events(j, t, heap)
        if self.verbose:
            ct = self.ct_pred(j, t)
            tag = "等待支援" if ct == INF else f"预计扑灭 {ct:.2f}"
            self.log.append(f"  t={t:8.2f} 抵达 r{k} -> T{j} "
                            f"(火势 {self.q[j]:.3f}, |C|={len(self.coalition[j])}, {tag})")
        return []

    def _send_back(self, k: int, t: float, heap: list) -> List[int]:
        """灭火剂耗尽（或抵达时已空）：强制撤离返回补给点。

        v3 第 5 节：补给是强制事件，不作决策点。撤离会使 |C_j| 减小，
        需在撤离**前**取联盟能力快照以判定火势反弹。
        """
        j = self.rob_task[k]
        prev_U = self._coalition_power(j) if j >= 0 else None
        # 撤离前的作业时段此前漏计，导致 busy/work 统计偏小
        # （与 _on_complete 的计时口径一致；TRAVEL 抵达路径 dt=0 不受影响）。
        dt = t - self.rob_last_t[k]
        if dt > 0:
            self.rob_busy[k] += dt
            if self.rob_state[k] == WORK:
                self.rob_work[k] += dt
        self.rob_last_t[k] = t
        if j >= 0 and k in self.coalition[j]:
            self.coalition[j].discard(k)
        self.rob_state[k] = BACK
        self.rob_task[k] = -1
        self.rob_joined_t[k] = INF
        self._clear_target(k)

        px, py = self.rob_pos[k]
        dx, dy = self.ins.depot
        back = ((px - dx) ** 2 + (py - dy) ** 2) ** 0.5 / self.ins.s[k] + self.ins.tau[k]
        done_t = t + back
        self.rob_arrive_t[k] = done_t
        self.rob_epoch[k] += 1
        heapq.heappush(heap, Event(done_t, k, -1, REFILL, self.rob_epoch[k]))
        if self.verbose:
            self.log.append(f"  t={t:8.2f} 耗尽 r{k} <- T{j} 返程补给 "
                            f"(耗时 {back:.2f}, 完成于 {done_t:.2f})")
        # 联盟变动 -> 重算该火点（含火势反弹判定）
        if j >= 0 and not self.completed[j]:
            self._refresh_task_events(j, t, heap, prev_U=prev_U)
        return []

    def _on_complete(self, j: int, t: float, heap: list) -> List[int]:
        # 对应 MPDA_ACO:201-207：task.cmpltTime = rob.leaveTime，
        # 再为 findCoordRobot 得到的每个协同者补发 leave 事件。
        released = sorted(self.coalition[j])
        self.final_q[j] = self.q[j]
        self.completed[j] = True
        self._is_live[j] = False
        self.ct[j] = t
        self.q[j] = 0.0
        self.final_coalition[j] = len(released)
        ep = t - self.first_start[j] if self.first_start[j] < INF else 0.0
        if len(self.archive) >= self.phi:
            self.archive.pop(0)
        self.archive.append(ep)
        if len(self.archive) > self.archive_peak:
            self.archive_peak = len(self.archive)
        self.coalition[j].clear()
        for k in released:
            self._consume(k, t)
            self.rob_epoch[k] += 1           # 作废该智能体的其它事件
            self.rob_busy[k] += t - self.rob_last_t[k]
            self.rob_work[k] += t - self.rob_last_t[k]
            self.rob_last_t[k] = t
            self.rob_state[k] = IDLE
            self.rob_task[k] = -1
            self.rob_joined_t[k] = INF
            self._clear_target(k)
        if self.verbose:
            self.log.append(f"  t={t:8.2f} 扑灭 T{j} (联盟规模 {len(released)}, ct={t:.2f})")
        return released

    def _on_refill(self, k: int, t: float) -> List[int]:
        self.b[k] = self.ins.B[k]
        self.b_t[k] = t
        self.rob_pos[k] = self.ins.depot
        self.rob_state[k] = IDLE
        self.rob_task[k] = -1
        self.rob_arrive_t[k] = INF
        self.rob_busy[k] += t - self.rob_last_t[k]
        self.rob_last_t[k] = t
        self.n_refill += 1
        if self.verbose:
            self.log.append(f"  t={t:8.2f} 补给完成 r{k} (余剂复位 {self.b[k]:.1f})")
        return [k]

    def ct_pred(self, j: int, t: float) -> float:
        """按当前联盟预测的扑灭时刻。"""
        U = self._coalition_power(j)
        g = self.ins.gamma[j]
        if U <= g + EPS:
            return INF
        return t + self.q[j] / (U - g)

    # ===================================================================== #
    # 执行阶段
    # ===================================================================== #
    def _execution_stage(self, heap: list) -> Optional[List[int]]:
        """推进事件，直到有智能体转为待命（可重新决策）或需要检测新火点。

        语义同 MPDA_ACO:276 findActionID()：在全部机器人的
        arriveTime / leaveTime 中取最小者作为下一个事件。
        原版每步线性扫描机器人列表（O(M)），此处用 heapq 优先队列
        （与 gphhucarp 的 PriorityQueue<DecisionProcessEvent> 同构），
        以便容纳 v3 新增的 DEPLETE / REFILL 事件。
        """
        while heap:
            nxt_det = self._undetected_next_time()
            if nxt_det is not None and nxt_det < heap[0].time:
                # 先快进到下一个检测时刻，让决策阶段看到新火点
                self._sync_all(nxt_det)
                self._detect(nxt_det)
                self.t = nxt_det
                return []
            ev = heapq.heappop(heap)
            if ev.epoch != self.rob_epoch[ev.rob]:
                continue                      # 过期事件
            self.n_events += 1
            t = ev.time
            if t == INF:
                raise DeadlockError(
                    f"推进到 ∞：仍剩 {self.n_un()} 个火点未扑灭，"
                    f"且所有智能体都在等待支援（Σu <= γ）")
            self._sync_all(t)
            self.t = t

            if ev.kind == ARRIVE:
                rel = self._on_arrive(ev.rob, ev.task, t, heap)
            elif ev.kind == COMPLETE:
                if self.completed[ev.task]:
                    continue
                rel = self._on_complete(ev.task, t, heap)
            elif ev.kind == DEPLETE:
                if self.rob_state[ev.rob] != WORK or self.completed[ev.task]:
                    continue
                self.n_deplete += 1
                rel = self._send_back(ev.rob, t, heap)
            else:  # REFILL
                rel = self._on_refill(ev.rob, t)

            if rel:
                return rel
        return None

    # ===================================================================== #
    # 主流程
    # ===================================================================== #
    def run(self, max_steps: int = 100000, time_limit: Optional[float] = None) -> SimResult:
        """max_steps  : 迭代步数上限
        time_limit : 仿真时钟上限，超过即判定"未能在时限内全部扑灭"。

        劣质规则下系统会**真实发散**：若任一时刻只有少数火点被处理，
        其余火点的总增长速率 Σγ 远大于总压制速率 Σu，火势累积不可收敛。
        此时 makespan 会趋于天文数字，故需时限熔断，否则空跑到步数上限。
        默认时限 = 50 × 最后一个火点的检测时刻 + 1e5。
        """
        if time_limit is None:
            time_limit = 50.0 * max(self.ins.t0) + 1e5
        if self.mode in ("A", "B"):
            return self._run_realloc(max_steps, time_limit)
        res = SimResult()
        heap: list = []
        self._detect(0.0)
        idle = list(range(self.M))
        steps = 0

        while not all(self.completed):
            steps += 1
            if steps > max_steps or self.t > time_limit:
                break

            self._detect(self.t)
            if idle:
                idle = self._decision_stage(idle, self.t, heap) or []

            # agent_r：空闲者照常接单后，评估新火点是否要抽调在役者
            if self.mode == "agent_r" and self.new_tasks_since_decision:
                self._try_redirect(self.t, heap)

            self._fail_if_hopeless()

            if not heap:
                nxt = self._undetected_next_time()
                if nxt is None:
                    break
                if nxt > self.t:
                    self._sync_all(nxt)
                    self.t = nxt
                continue

            released = self._execution_stage(heap)
            if released is None:
                break
            idle = idle + released

        # 同 _run_realloc：收尾统一复核时钟，防止超限完成被当作按时完成。
        completed = all(self.completed) and self.t <= time_limit
        res.completed_all = completed
        res.makespan = max(self.ct) if completed else INF
        res.ct = list(self.ct)
        res.collab_sizes = list(self.final_coalition)
        done = [abs(self.final_q[j]) for j in range(self.N) if self.completed[j]]
        res.max_residual = max(done) if done else 0.0
        res.n_events = self.n_events
        res.n_decisions = self.n_decisions
        res.n_refill = self.n_refill
        res.n_deplete = self.n_deplete
        res.n_rebound = self.n_rebound
        res.n_redirect = self.n_redirect
        res.robot_busy_time = list(self.rob_busy)
        res.robot_work_time = list(self.rob_work)
        # 仿真收尾自检：pending_u / projected_power 非负、TRAVEL 必有目标。
        # 任何派工路径漏登记在途能力都会在这里被抓到，而不是污染适应度。
        self.check_invariants()
        res.log = self.log
        return res


def makespan(ins, policy, filter_=None, mode="agent",
             wait_strategy="stay", verbose=False,
             realloc_on_deplete=True, arch="single",
             lose_filter=True) -> Tuple[float, SimResult]:
    """便捷入口。"""
    sim = Simulator(ins, policy, filter_=filter_, mode=mode,
                    wait_strategy=wait_strategy, verbose=verbose,
                    realloc_on_deplete=realloc_on_deplete, arch=arch,
                    lose_filter=lose_filter)
    res = sim.run()
    return res.makespan, res
