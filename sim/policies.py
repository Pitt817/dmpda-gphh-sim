# -*- coding: utf-8 -*-
"""
手工 RCS 规则（在 GP 接入前用简单启发式把仿真器跑通）
=====================================================
模型 v3 里 RCS 由一个 GP 树充当：给定智能体与候选火点的状态特征，
输出优先级分值，取 argmax。本模块用手工规则替代 GP 树，接口与 GP 树一致：

    policy(sim, rob, task, t) -> float          # 越大越优先
    filter_(sim, rob, t, candidates) -> cands   # PoolFilter

后续接 GP 时只需替换 policy，仿真主循环不动。
"""

INF = float("inf")
EPS = 1e-12


# ---------------------------------------------------------------------- #
# 通用特征（对应 v3 第 IX 节终端集）
# ---------------------------------------------------------------------- #
def travel_cost(sim, rob, task):
    """TC = d_{ij}/s_k：智能体到候选火点的旅行时间。"""
    return sim.travel_time(rob, task)


def coalition_power(sim, task, rob=None):
    """U(C_j)；传入 rob 时含其加入后的能力。"""
    u = sim._coalition_power(task)
    if rob is not None:
        u += sim.ins.u[rob]
    return u


def net_rate(sim, task, rob=None):
    """(U(C_j) ∪ {rob}) - γ_j：净压制速率，>0 才压得住。

    用 projected_power（含在途智能体）而非仅已抵达联盟，
    使同一决策时刻里后决策的智能体能看到先决策者的指派。
    """
    u = sim.projected_power(task)
    if rob is not None:
        u += sim.ins.u[rob]
    return u - sim.ins.gamma[task]


def suppression_gap(sim, task, rob=None):
    """γ_j - U(C_j)：>0 表示当前压不住（v3 终端集原文形式）。"""
    return -net_rate(sim, task, rob)


def est_exec_period(sim, rob, task, t):
    """加入后的预计执行时长：火势 / 净压制速率。"""
    q = sim.current_demand(task, t)
    nr = net_rate(sim, task, rob)
    if nr <= EPS:
        return INF
    return q / nr


def remaining_budget(sim, rob):
    """G_k^rem(t) = u_k b_k / r_k：剩余可压制的火势总量。"""
    return sim.remaining_budget(rob)


def budget_ratio(sim, rob, task, t):
    """余量 / 该火点当前火势：<1 表示单凭余量压不完（需协同或补给）。"""
    q = sim.current_demand(task, t)
    return sim.remaining_budget(rob) / (q + EPS)


# ---------------------------------------------------------------------- #
# PoolFilter
# ---------------------------------------------------------------------- #
def identity_filter(sim, rob, t, cands):
    return cands


def feasible_filter(sim, rob, t, cands):
    """只保留"我加入后压得住"的火点。

    避免死锁：若所有候选加入后都仍 Σu <= γ，去了也扑不灭，
    只会卡在原地消耗灭火剂。
    """
    feas = [j for j in cands if net_rate(sim, j, rob) > EPS]
    if feas:
        return feas
    return sorted(cands, key=lambda j: net_rate(sim, j, rob))[-1:]


def affordable_filter(sim, rob, t, cands):
    """只保留"余量足以独立压制"的火点；全都不够时退化为火势最小的。

    v3 新增：灭火剂有限时，把余量花在压得完的火点上才有意义。
    """
    feas = [j for j in cands
            if net_rate(sim, j, rob) > EPS and budget_ratio(sim, rob, j, t) >= 1.0]
    if feas:
        return feas
    # 原写法对 min() 返回的 int 做切片，回退分支必抛 TypeError。
    return [min(cands, key=lambda j: sim.current_demand(j, t))]


# ---------------------------------------------------------------------- #
# RCS 规则：分值越大越优先
# ---------------------------------------------------------------------- #
def fifo(sim, rob, task, t):
    """先到先处理：检测时刻越早越优先。"""
    return -sim.ins.t0[task]


def nearest(sim, rob, task, t):
    """最近优先：旅行时间越短越优先。"""
    return -travel_cost(sim, rob, task)


def shortest_exec_time(sim, rob, task, t):
    """最短处理时间优先。"""
    ep = est_exec_period(sim, rob, task, t)
    return -ep if ep < INF else -1e18


def max_demand(sim, rob, task, t):
    """最紧急优先：当前火势最大。"""
    return sim.current_demand(task, t)


def min_demand(sim, rob, task, t):
    """最易扑灭优先：当前火势最小。"""
    return -sim.current_demand(task, t)


def max_demand_over_travel(sim, rob, task, t):
    """火势/旅行时间 比值最大（贪心性价比）。"""
    tc = travel_cost(sim, rob, task)
    return sim.current_demand(task, t) / (tc + EPS)


def min_projected_ct(sim, rob, task, t):
    """最早完工优先：选"我加入后预计扑灭时刻最早"的火点。

    同时权衡旅行时间、抵达时累积的火势、加入后联盟的净压制速率，
    因此不会像 Nearest 那样把智能体全堆到同一个火点。
    """
    U = sim.projected_power(task) + sim.ins.u[rob]
    g = sim.ins.gamma[task]
    if U <= g + EPS:
        return -1e18
    arrive_t = t + travel_cost(sim, rob, task)
    q_at_arrive = sim.current_demand(task, arrive_t)
    return -(arrive_t + q_at_arrive / (U - g))


def budget_aware_ct(sim, rob, task, t):
    """预算感知的最早完工：在 min_projected_ct 基础上惩罚"余量不足"。

    v3 新增。若余量压不完该火点，中途必然因补给撤离、引起火势反弹，
    预测值因此偏乐观，需要打折。
    """
    base = min_projected_ct(sim, rob, task, t)
    if base <= -1e17:
        return base
    br = budget_ratio(sim, rob, task, t)
    return base - (0.0 if br >= 1.0 else (1.0 - br) * 1e4)


def max_gap(sim, rob, task, t):
    """最大缺口优先：优先补 γ_j - U(C_j) 最大的火点（引导联盟去最缺人的地方）。"""
    return sim.suppression_gap(task)


POLICIES = {
    "FIFO(先到先处理)": fifo,
    "Nearest(最近优先)": nearest,
    "SPT(最短处理时间)": shortest_exec_time,
    "MaxDemand(火势最大)": max_demand,
    "MinDemand(火势最小)": min_demand,
    "Demand/Travel(性价比)": max_demand_over_travel,
    "MinProjCT(最早完工)": min_projected_ct,
    "BudgetAwareCT(预算感知)": budget_aware_ct,
    "MaxGap(缺口最大)": max_gap,
}


def make_cluster_filter(omega=10.0, phi=10):
    """论文 Algorithm 3 的 cluster filter（两条规则）。

    规则 1 紧急火点强制分配：archive A 满 φ 条后开始判定；若某火点的预计
           执行时长 ep 超过 ω × archive 中的最大 ep，判为 urgent，
           强制所有智能体去做它。
    规则 2 避免白跑：若某火点在"我抵达之前"就会被现有联盟扑灭，剔除。

    phi 接线（2026-12-13）：判断阈值改为读 sim.phi，与 archive 上限
    （Simulator 里 len(archive) >= self.phi 时 pop(0)）同源。入参 phi 仅作
    没有 sim.phi 属性时的兜底，避免两处各自默认 10 导致设 φ=20 永不触发。
    omega 仍由此闭包持有（判断逻辑用），经 CLI --filter-omega 传入。
    """

    def cluster_filter(sim, rob, t, cands):
        # 严格按论文 Algorithm 3 的行序：规则1（第2–11行）先判，命中即 return；
        # 未命中才走规则2（第12–16行）剔除白跑。两条规则的判据互不混用。

        # 规则1：archive 满 φ 条后启动识别。单一真相源：上限与阈值都取 sim.phi。
        phi_eff = getattr(sim, "phi", phi)
        if len(sim.archive) >= phi_eff:
            ep_max = max(sim.archive)
            # 论文口径 T_e：已被执行过的未完成任务 = cands 中 first_start<INF
            # 的那批（first_start 在首个机器人 ARRIVE 时置位）。旧实现对全部
            # cands 判定，把从未有人去过的火点也当紧急任务，已收窄。
            te = [j for j in cands if sim.first_start[j] < INF]
            urgent = [j for j in te
                      if est_exec_period(sim, rob, j, t) not in (INF,)
                      and est_exec_period(sim, rob, j, t) > omega * ep_max]
            if urgent:
                # 只读计数探针：不改决策，仅记录紧急分支是否被激活
                if hasattr(sim, "n_urgent_hits"):
                    sim.n_urgent_hits += 1
                return [max(urgent, key=lambda j: est_exec_period(sim, rob, j, t))]

        # 规则2：剔除“我抵达前就会被当前联盟扑灭”的火点。判据是预计完成
        # 时刻 ct 与抵达时刻 arrive_t 的比较，不涉及 net_rate。
        kept = []
        for j in cands:
            arrive_t = t + sim.travel_time(rob, j)
            ct_pred = sim.projected_ct(j, t) if hasattr(sim, "projected_ct") \
                else sim.ct_pred(j, t)
            if ct_pred < INF and ct_pred <= arrive_t:
                continue
            kept.append(j)
        return kept if kept else cands

    return cluster_filter


def make_combined_filter(omega=10.0, phi=10, use_budget=False):
    """cluster filter + 可行性过滤（实践中最稳的组合）。"""
    cf = make_cluster_filter(omega, phi)
    tail = affordable_filter if use_budget else feasible_filter

    def combined(sim, rob, t, cands):
        return tail(sim, rob, t, cf(sim, rob, t, cands))
    return combined


def build_filter(name: str, omega: float = 10.0, phi: int = 10):
    """按名字构造 filter，可覆盖 cluster 的 omega/phi。

    FILTERS 里的预置实例用默认 10/10，保证历史行为不变；CLI 需要自定义
    φ/ω（对齐论文 20/20）时走这里动态构造，不影响预置实例。
    """
    if name == "none":
        return identity_filter
    if name == "feasible":
        return feasible_filter
    if name == "affordable":
        return affordable_filter
    if name == "cluster":
        return make_cluster_filter(omega=omega, phi=phi)
    if name == "cluster+feasible":
        return make_combined_filter(omega=omega, phi=phi)
    if name == "cluster+affordable":
        return make_combined_filter(omega=omega, phi=phi, use_budget=True)
    raise ValueError(f"未知 filter 名 {name!r}")


FILTERS = {
    "none": identity_filter,
    "feasible": feasible_filter,
    "affordable": affordable_filter,
    "cluster": make_cluster_filter(),
    "cluster+feasible": make_combined_filter(),
    "cluster+affordable": make_combined_filter(use_budget=True),
}
