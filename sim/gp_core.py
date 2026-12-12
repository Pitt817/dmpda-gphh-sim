# -*- coding: utf-8 -*-
"""
遗传编程核心：终端集、算子集、树结构与遗传操作（模型 v3 第 IX 节）
==================================================================
设计严格对齐 v3 的终端集与算子集：

终端集（12 个）
--------------
  火点   q        火点当前火势 q_j(t)
         gamma    γ_j
         age      t − t_{0,j}
  路径   tt       d_{ij} / s_k   （智能体 r_k 至火点 T_j 的旅行时间）
  智能体 u        u_k
         grem     G_k^rem(t) = u_k·b_k(t)/r_k（剩余可压制总量）
         rel      加入该火点后，本智能体的预计释放时刻 − t
  联盟   csz      |C_j|
         gap      γ_j − U(C_j)，>0 表示压不住（引导规则避免过度集中）
  全局   nun      |T^{un}(t)|
         nidle    待命智能体数
  常量   one      1.0（由此可组合出其它常数）

算子集（6 个，二元，**无条件分支**——v3 修订③）
----------------------------------------------
  add, sub, mul, pdiv（保护性除法，分母≈0 时返回 1）, max, min

实现要点
--------
树用嵌套元组表示：终端为 (name,)，函数为 (op, left, right)。
为提速，树会被**编译成 Python lambda**（一次 eval），
每次评估只做 12 个终端取值 + 一次函数调用。
"""

import random
from typing import Callable, List, Tuple

# 类型别名：树 = 终端 (name,) | 函数 (op, left, right)
Tree = tuple

INF = float("inf")


# --------------------------------------------------------------------------- #
# 算子集
# --------------------------------------------------------------------------- #
def add(a, b):
    return a + b


def sub(a, b):
    return a - b


def mul(a, b):
    return a * b


def pdiv(a, b):
    """保护性除法 ÷_p：分母为零（或极小）时返回 1。"""
    if -1e-9 < b < 1e-9:
        return 1.0
    return a / b


FUNCS = {
    "add": add, "sub": sub, "mul": mul, "pdiv": pdiv,
    "max": max, "min": min,
}
FUNC_NAMES = list(FUNCS)


# --------------------------------------------------------------------------- #
# 终端集
# --------------------------------------------------------------------------- #
def _t_q(sim, k, j, t):
    return sim.current_demand(j, t)


def _t_gamma(sim, k, j, t):
    return sim.ins.gamma[j]


def _t_age(sim, k, j, t):
    return max(0.0, t - sim.ins.t0[j])


def _t_tt(sim, k, j, t):
    return sim.travel_time(k, j)


def _t_u(sim, k, j, t):
    return sim.ins.u[k]


def _t_grem(sim, k, j, t):
    return sim.remaining_budget(k)


def _t_rel(sim, k, j, t):
    """加入火点 j 后，本智能体的预计释放时刻 − t。

    = 旅行时间 + 抵达后的预计作业时长；若联盟能力不足（压不住）返回大值，
    使规则自然回避"去了也扑不灭"的选择。
    """
    tt = sim.travel_time(k, j)
    arrive = t + tt
    q = sim.current_demand(j, arrive)
    U = _u_plus_with_self(sim, k, j)
    g = sim.ins.gamma[j]
    if U - g <= 1e-12:
        return 1e9
    return tt + q / (U - g)


def _t_csz(sim, k, j, t):
    return float(len(sim.coalition[j]))


# gap 终端的口径开关（2026-12-02）。0=旧口径（默认，历史结果逐位可复现）；
# 1=自排除口径：评估的火点恰为 k 当前目标时，从 projected_power 里扣除
# u_k，使"留守 vs 改派"两侧都不含 k 自身能力。
# main / run_seed 各设置一次，终端函数读它，避免改动所有 policy 调用点。
GAP_SYM = 0

# rel/work_dur 自排除口径开关（2026-12-05，终端语义验证 A 项）。
# 0=旧口径（默认，历史 dump 逐位可复现）；1=自排除：当 j==rob_task[k] 时，
# projected_power(j) 已含在途 u_k，分母再加 u_k 会双计，须扣掉一次。
# 与 GAP_SYM 同模式，main/run_seed 各设置一次，终端函数读它。
REL_SYM = 0


def _u_plus_with_self(sim, k, j):
    """k 加入火点 j 后的联盟能力 U⁺，按 REL_SYM 口径处理自排除。

    projected_power(j) 已含在途：若 k 正前往 j（rob_task[k]==j），
    其中已包含 u_k。旧口径再加 u_k 会把 k 算两次；自排除口径扣掉一次，
    使"留守 vs 改派"两侧的能力尺子对称（与 gap_sym 同类修复）。
    """
    U = sim.projected_power(j) + sim.ins.u[k]
    if REL_SYM and k >= 0 and sim.rob_task[k] == j:
        U -= sim.ins.u[k]
    return U

# 终端集口径开关（2026-12-05，E5 方案）："base"=历史 18 终端（默认，
# 逐位可复现）；"sustain"=base + 4 个可持续终端。与 GAP_SYM 同模式，
# 由 run_seed 每种子设置一次，编译/初种群/变异/求值统一读它。
TERM_SET = "base"
# 终端消融用：在 base/sustain 之上追加或删除指定终端（T3~T9）。
TERM_EXTRA = ()
TERM_DROP = ()


def _t_gap(sim, k, j, t):
    """γ_j − U_j^{proj}(t)，>0 表示按当前预期压不住。

    GAP_SYM=0（旧口径）：U^proj 含在途者，用于让同轮后决策者看到先决策者
      的指派；此时若 k 已在 j 上，U^proj 也含 u_k —— 改派时"留"的一侧
      被自身能力压低，形成系统性偏向"离开"的偏置。
    GAP_SYM=1（自排除口径）：当 j == rob_task[k] 时扣除 u_k，两个方向
      的 gap 都不含 k 自身，打分尺子对称。分配阶段 k 为 IDLE
      （rob_task=-1），两种口径完全相同。
    """
    U = sim.projected_power(j)
    if GAP_SYM and k >= 0 and sim.rob_task[k] == j:
        U -= sim.ins.u[k]
    return sim.ins.gamma[j] - U


def _t_nun(sim, k, j, t):
    return float(sim.n_un_fast())


def _t_nidle(sim, k, j, t):
    return float(sim.n_idle_fast())


def _t_ontask(sim, k, j, t):
    """k 当前目标就是 j 则为 1（让 GP 可学出"留守奖励"，抑制无谓改派）。

    rob_task[k] 在 TRAVEL/WORK 下均为当前目标火点，IDLE/BACK/FILLING 为 -1，
    已核实 _on_arrive / _redispatch / _release 的赋值语义。
    """
    return 1.0 if sim.rob_task[k] == j else 0.0


def _t_busy(sim, k, j, t):
    """k 正服役于**别的**任务则为 1（改派它是有代价的）。"""
    cur = sim.rob_task[k]
    # TRAVEL=1, WORK=2（dmpda_sim 的状态码；gp_core 不 import 仿真器）
    return 1.0 if (cur >= 0 and cur != j and sim.rob_state[k] in (1, 2)) else 0.0


def _t_aband(sim, k, j, t):
    """k 当前任务的剩余火势 q_{j'}(t)：抽走它意味着放弃这些已压制的火势。"""
    cur = sim.rob_task[k]
    if cur < 0 or cur == j:
        return 0.0
    return sim.current_demand(cur, t)


def _t_lose(sim, k, j, t):
    """抽走 k 后原联盟 U-u_k <= γ_{j'} 则为 1（反弹风险标志）。

    这是 idx13 灾难实例（改派对调、反弹 306 次）缺失的关键信息：
    把"抽走这个人原火点会回弹"直接变成 GP 可见的特征。
    projected_power 含在途者：k 在途时其 u_k 本就算在内，减去即移除。
    """
    cur = sim.rob_task[k]
    if cur < 0 or cur == j:
        return 0.0
    return 1.0 if sim.projected_power(cur) - sim.ins.u[k] <= sim.ins.gamma[cur] + 1e-12 else 0.0


def _t_prog(sim, k, j, t):
    """k 在当前任务上已投入的时长（沉没成本），空闲或为 j 本身时为 0。

    rob_last_t[k] 在改派/抵达时更新：WORK 状态下即本次作业时长，
    TRAVEL 状态下即出发以来的行驶时长。
    """
    if sim.rob_task[k] < 0 or sim.rob_task[k] == j:
        return 0.0
    return max(0.0, t - sim.rob_last_t[k])


# ---- CoGP 架构（Yu 2025）的 ASH 智能体级终端 ---------------------------- #
# 论文中 ASH 只接收智能体自身状态向量 X^AS_tk（位置/容量/能量/仓库），
# 不含候选任务 j。这里把"改派代价"重定义为智能体自身属性：抽走它会损失
# 什么，与它将被派往哪个火点无关。这样 ASH 可一次给每个 k 打一个分，
# 再由低层模板选 argmax，符合 CoGP 的两阶段解码。
def _a_ontask(sim, k, j, t):
    """k 当前有在身任务（TRAVEL 或 WORK）则为 1。"""
    return 1.0 if sim.rob_task[k] >= 0 else 0.0


def _a_busy(sim, k, j, t):
    """k 正在火点作业（WORK）则为 1；在途 TRAVEL 不算。"""
    return 1.0 if sim.rob_state[k] == 2 else 0.0


def _a_aband(sim, k, j, t):
    """k 当前任务的剩余火势；空闲则为 0。抽走它意味着放弃这些压制。"""
    cur = sim.rob_task[k]
    if cur < 0:
        return 0.0
    return sim.current_demand(cur, t)


def _a_lose(sim, k, j, t):
    """抽走 k 后其原联盟压不住（U−u_k ≤ γ）则为 1；空闲则为 0。"""
    cur = sim.rob_task[k]
    if cur < 0:
        return 0.0
    return 1.0 if sim.projected_power(cur) - sim.ins.u[k] <= sim.ins.gamma[cur] + 1e-12 else 0.0


def _a_prog(sim, k, j, t):
    """k 在当前任务上已投入的时长；空闲为 0。"""
    if sim.rob_task[k] < 0:
        return 0.0
    return max(0.0, t - sim.rob_last_t[k])


def _t_one(sim, k, j, t):
    return 1.0


def _t_zero(sim, k, j, t):
    """常量 0。

    模型 v3 的终端集未列常量；实现上至少需要 `one`（否则规则无法缩放），
    再加 `zero` 是为了让子树化简能表达"恒等于 0"的冗余。二者同属实现级补充。
    """
    return 0.0


# ---- 可持续终端（E5 方案，2026-12-05）-------------------------------- #
# 动机：裸 grem=u·b/r 是"剩余压制总量"，和"这次处置还要多久"不是同一
# 把尺子，GP 因此学不出"余剂能否撑到扑灭"。这四个量把余剂与作业时长
# 放在同一时间轴上，且全部只用时刻 t 可观测的状态。
def _t_trem(sim, k, j, t):
    """不补给时还能连续工作的时长 b_k / r_k。"""
    r = sim.ins.r[k]
    if r <= 0:
        return 1e9
    return sim.b[k] / r


def _t_workdur(sim, k, j, t):
    """预计作业时长：q_j(t+tt) / (U⁺_j − γ_j)。

    tt=travel_time(k,j) 用当前位置；q_j(t+tt) 用 current_demand 把**已检测
    火点 j** 的当前火势外推到抵达时刻；U⁺=projected_power(j)+u_k 是当前
    联盟（含在途）加上被评估智能体。不读未来新火点。
    """
    tt = sim.travel_time(k, j)
    q = sim.current_demand(j, t + tt)
    U = _u_plus_with_self(sim, k, j)
    net = U - sim.ins.gamma[j]
    if net <= 1e-12:
        return 1e9
    return q / net


def _t_cover(sim, k, j, t):
    """余剂覆盖系数 t_rem / work_dur；<1 表示大概率中途耗尽。"""
    trem = _t_trem(sim, k, j, t)
    if trem >= 1e9:
        return 1e9
    wd = _t_workdur(sim, k, j, t)
    if wd <= 1e-12 or wd >= 1e9:   # 压不住时不存在"覆盖"概念
        return 0.0
    return trem / wd


def _t_refillcost(sim, k, j, t):
    """从当前位置返补、再去目标火点的时间成本。"""
    px, py = sim.rob_pos[k]
    dx, dy = sim.ins.depot
    tx, ty = sim.ins.task_loc[j]
    s = sim.ins.s[k]
    back = ((px - dx) ** 2 + (py - dy) ** 2) ** 0.5 / s + sim.ins.tau[k]
    go = ((dx - tx) ** 2 + (dy - ty) ** 2) ** 0.5 / s
    return back + go


TERMINALS = {
    "q":     (_t_q,     "火点当前火势 q_j(t)"),
    "gamma": (_t_gamma, "火势增长速率 γ_j"),
    "age":   (_t_age,   "t − t_{0,j}"),
    "tt":    (_t_tt,    "旅行时间 d_ij/s_k"),
    "u":     (_t_u,     "灭火速率 u_k"),
    "grem":  (_t_grem,  "剩余可压制总量 G_k^rem"),
    "rel":   (_t_rel,   "加入后本智能体预计释放时刻 − t"),
    "csz":   (_t_csz,   "联盟规模 |C_j|"),
    "gap":   (_t_gap,   "γ_j − U(C_j)，>0 压不住"),
    "nun":   (_t_nun,   "|T^{un}(t)|"),
    "nidle": (_t_nidle, "待命智能体数"),
    # ---- 双树方案（2026-11-29）新增：改派代价终端，仅树 A 使用 ----
    "ontask": (_t_ontask, "k 当前目标就是 j 则为 1"),
    "busy":   (_t_busy,   "k 正服役于别的任务则为 1"),
    "aband":  (_t_aband,  "k 当前任务的剩余火势（放弃代价）"),
    "lose":   (_t_lose,   "抽走 k 后原联盟压不住则为 1（反弹风险）"),
    "prog":   (_t_prog,   "k 在当前任务上已投入的时长"),
    "one":   (_t_one,   "常量 1"),
    "zero":  (_t_zero,  "常量 0"),
}
TERM_NAMES = list(TERMINALS)

# 可持续终端注册在 TERM_NAMES 固化**之后**：base 名单仍是历史 18 个，
# 逐个终端的随机序列、编译形参顺序、评分取值全部不变，历史结果可逐位复现。
SUSTAIN_TERMINALS = {
    "t_rem":       (_t_trem,       "不补给时还能连续工作的时长 b/r"),
    "work_dur":    (_t_workdur,    "按当前火势外推到抵达时刻的预计作业时长"),
    "cover":       (_t_cover,      "余剂覆盖系数 t_rem/work_dur，<1 中途耗尽"),
    "refill_cost": (_t_refillcost, "返补再去目标火点的时间成本"),
}
TERMINALS.update(SUSTAIN_TERMINALS)
SUSTAIN_TERM_NAMES = list(SUSTAIN_TERMINALS)

# ---- 原文终端（Gao et al. TCYB 2022 Table II，2026-12-12 方案 v3）-------- #
# 原文 15 符号中 TC/CD/AB/ICR 与现有 tt/q/u/gamma 等价，直接复用；
# 以下 11 个为补齐实现。全部只用时刻 t 可观测信息：已检测火点、当前
# 联盟/在途/余剂状态与当前时刻外推，不读未来检测时刻、位置或事件。
def _t_dam(sim, k, j, t):
    """DAM：到达时刻的需求。按当前净速率把已检测火点 j 外推到 t+tt。"""
    tt = sim.travel_time(k, j)
    return sim.current_demand(j, t + tt)


def _t_cr(sim, k, j, t):
    """CR：候选任务当前变化率 = γ_j − 已到场压制率（>0 表示正在增长）。"""
    return sim.suppression_gap(j)


def _t_frt(sim, k, j, t):
    """FRT：剩余任务比例 = 已检测未扑灭数 / 已检测总数。"""
    n_det = sim._det_ptr
    if n_det <= 0:
        return 0.0
    return sim.n_un() / n_det


def _t_fut(sim, k, j, t):
    """FUT：未分配任务比例 = 已检测未扑灭且无联盟无在途的火点数 / 已检测总数。"""
    n_det = sim._det_ptr
    if n_det <= 0:
        return 0.0
    n_free = 0
    for jj in range(sim.N):
        if (sim.detected[jj] and not sim.completed[jj]
                and not sim.coalition[jj] and sim.pending_u[jj] <= 1e-12):
            n_free += 1
    return n_free / n_det


def _t_nrt(sim, k, j, t):
    """NRT：已分配给候选任务的机器人数，含在途（csz 只数已到场）。"""
    n = len(sim.coalition[j])
    for kk in range(sim.M):
        if sim.rob_state[kk] == 1 and sim.rob_target[kk] == j:  # TRAVEL
            n += 1
    return float(n)


def _t_tab(sim, k, j, t):
    """TAB：已分配总能力 = 已到场 + 在途。"""
    return sim.projected_power(j)


def _t_itab(sim, k, j, t):
    """ITAB：预测变化率 = γ_j − U_proj(j)（>0 表示按当前预期压不住）。"""
    return sim.ins.gamma[j] - sim.projected_power(j)


def _t_tdt(sim, k, j, t):
    """TDT：候选任务的（绝对）检测时刻 t0_j。已检测即已知，不涉未来。"""
    return sim.ins.t0[j]


def _t_lct(sim, k, j, t):
    """LCT：执行该任务的机器人最晚开始时刻 = max(已到场成员的加入时刻,
    在途成员的预计到达时刻)；尚无已分配成员时返回当前时刻 t。"""
    latest = -INF_F
    for kk in sim.coalition[j]:
        if sim.rob_joined_t[kk] > latest:
            latest = sim.rob_joined_t[kk]
    for kk in range(sim.M):
        if sim.rob_state[kk] == 1 and sim.rob_target[kk] == j:  # TRAVEL
            if sim.rob_arrive_t[kk] > latest:
                latest = sim.rob_arrive_t[kk]
    return t if latest == -INF_F else latest


def _t_fep(sim, k, j, t):
    """FEP：执行该任务的最早开始时刻 = 首个到场者的加入时刻；
    尚无到场者时返回 1e9 哨兵（与 rel/work_dur 的哨兵风格一致）。"""
    fs = sim.first_start[j]
    return fs if fs < INF_F else 1e9


def _t_rcmp(sim, k, j, t):
    """RCMP：有无该机器人时的完工时间收益 = ct_without − ct_with。

    ct 按含在途的 projected_power 口径：ct = q(t)/(U−γ)，压不住时取 1e9
    哨兵。U_with = U_proj + u_k，故收益恒 >= 0；without 压不住而 with
    压得住时给出大正值（"救命"信号）；都压不住时为 0。
    """
    q = sim.current_demand(j, t)
    g = sim.ins.gamma[j]
    U_wo = sim.projected_power(j)
    U_wi = U_wo + sim.ins.u[k]
    ct_wo = q / (U_wo - g) if U_wo > g + 1e-12 else 1e9
    ct_wi = q / (U_wi - g) if U_wi > g + 1e-12 else 1e9
    return ct_wo - ct_wi


INF_F = float("inf")

PAPER_NEW_TERMINALS = {
    "dam":  (_t_dam,  "DAM 到达时刻的需求 q_j(t+tt)"),
    "cr":   (_t_cr,   "CR 当前变化率 γ_j−U_coalition"),
    "frt":  (_t_frt,  "FRT 剩余任务比例"),
    "fut":  (_t_fut,  "FUT 未分配任务比例"),
    "nrt":  (_t_nrt,  "NRT 已分配机器人数（含在途）"),
    "tab":  (_t_tab,  "TAB 已分配总能力（含在途）"),
    "itab": (_t_itab, "ITAB 预测变化率 γ_j−U_proj"),
    "tdt":  (_t_tdt,  "TDT 检测时刻 t0_j"),
    "lct":  (_t_lct,  "LCT 最晚开始时刻"),
    "fep":  (_t_fep,  "FEP 最早开始时刻"),
    "rcmp": (_t_rcmp, "RCMP 有无该机器人的完工时间收益"),
}
TERMINALS.update(PAPER_NEW_TERMINALS)

# 原文 15 符号名单（TC/CD/AB/ICR 复用 tt/q/u/gamma），顺序固定。
PAPER_TERM_NAMES = ["tt", "q", "u", "gamma",
                    "dam", "cr", "frt", "fut", "nrt", "tab", "itab",
                    "tdt", "lct", "fep", "rcmp"]
# paper_ext = 原文 15 + 灭火剂 4 终端（方案 v3 §2.2b；work_dur 已证冗余不列）。
PAPER_EXT_TERM_NAMES = PAPER_TERM_NAMES + ["grem", "t_rem", "cover",
                                           "refill_cost"]

# 双树架构的终端集划分：
#   树 P（任务优先级，签名 (j,t)）只用任务级终端，不含任何 k 相关量；
#   树 A（联盟分配，签名 (k,j,t)）用全部终端。
TASK_TERM_NAMES = ["q", "gamma", "age", "csz", "gap", "nun", "nidle",
                   "one", "zero"]

# CoGP 架构（2026-11-30）：ASH 智能体级终端集。
#   树 TPH（签名 (j,t)）用 TASK_TERM_NAMES；
#   树 ASH（签名 (k,t)）用 AGENT_TERM_NAMES，只依赖 k 自身状态，
#   不读候选火点 j——这是与旧双树 A（配对级）的本质区别。
AGENT_TERMINALS = {
    "u":      (_t_u,     "灭火速率 u_k"),
    "grem":   (_t_grem,  "剩余可压制总量 G_k^rem"),
    "ontask": (_a_ontask, "k 有在身任务则为 1"),
    "busy":   (_a_busy,  "k 正作业（WORK）则为 1"),
    "aband":  (_a_aband, "k 当前任务的剩余火势（放弃代价）"),
    "lose":   (_a_lose,  "抽走 k 后原联盟压不住则为 1"),
    "prog":   (_a_prog,  "k 已投入当前任务的时长"),
    "one":    (_t_one,   "常量 1"),
    "zero":   (_t_zero,  "常量 0"),
}
AGENT_TERM_NAMES = list(AGENT_TERMINALS)

# 编译 lambda 时用到的形参顺序
ARGS = ", ".join(TERM_NAMES)


def active_term_names():
    """当前生效的终端名单；默认档返回原 TERM_NAMES 对象，历史逐位不变。"""
    if TERM_SET == "base" and not TERM_EXTRA and not TERM_DROP:
        return TERM_NAMES
    if TERM_SET == "paper":
        names = list(PAPER_TERM_NAMES)
    elif TERM_SET == "paper_ext":
        names = list(PAPER_EXT_TERM_NAMES)
    else:
        names = list(TERM_NAMES)
        if TERM_SET == "sustain":
            names += [n for n in SUSTAIN_TERM_NAMES if n not in names]
        if TERM_SET == "sustain3":
            # 语义验证发现 work_dur == rel − tt（冗余），去掉它，只留 3 个
            names += [n for n in SUSTAIN_TERM_NAMES
                      if n != "work_dur" and n not in names]
    if TERM_EXTRA:
        names += [n for n in TERM_EXTRA if n not in names]
    if TERM_DROP:
        names = [n for n in names if n not in TERM_DROP]
    return names


def is_terminal(node: Tree) -> bool:
    return len(node) == 1


# --------------------------------------------------------------------------- #
# 树生成（ramped half-and-half）
# --------------------------------------------------------------------------- #
def rand_tree(rng: random.Random, max_depth: int, full: bool = False,
              term_names: List[str] = None) -> Tree:
    """随机生成一棵树。full=True 时除叶层外全用函数（满树）。"""
    names = term_names or active_term_names()
    if max_depth <= 0:
        return (rng.choice(names),)
    if not full and rng.random() < 0.35:
        return (rng.choice(names),)               # grow：提前收叶
    op = rng.choice(FUNC_NAMES)
    return (op, rand_tree(rng, max_depth - 1, full, names),
            rand_tree(rng, max_depth - 1, full, names))


def ramped_population(rng: random.Random, n: int, min_d: int = 2,
                      max_d: int = 5, term_names: List[str] = None) -> List[Tree]:
    """Ramped half-and-half 初始种群。"""
    depths = list(range(min_d, max_d + 1))
    pop = []
    for i in range(n):
        d = depths[i % len(depths)]
        full = (i % 2 == 0)                      # 一半满树、一半 grow
        pop.append(rand_tree(rng, d, full, term_names))
    return pop


# --------------------------------------------------------------------------- #
# 树度量与操作
# --------------------------------------------------------------------------- #
def size(node: Tree) -> int:
    if is_terminal(node):
        return 1
    return 1 + size(node[1]) + size(node[2])


def depth(node: Tree) -> int:
    if is_terminal(node):
        return 1
    return 1 + max(depth(node[1]), depth(node[2]))


def all_paths(node: Tree, path: Tuple = ()):
    """枚举全部节点路径。"""
    yield path
    if not is_terminal(node):
        yield from all_paths(node[1], path + (1,))
        yield from all_paths(node[2], path + (2,))


def get_sub(node: Tree, path: Tuple) -> Tree:
    for i in path:
        node = node[i]
    return node


def replace_sub(node: Tree, path: Tuple, new: Tree) -> Tree:
    if not path:
        return new
    i = path[0]
    kids = [node[0], node[1], node[2]]
    kids[i] = replace_sub(node[i], path[1:], new)
    return tuple(kids)


def crossover(rng: random.Random, t1: Tree, t2: Tree,
              max_depth: int = 8) -> Tuple[Tree, Tree]:
    """子树交叉：各随机取一个节点互换。"""
    p1 = rng.choice(list(all_paths(t1)))
    p2 = rng.choice(list(all_paths(t2)))
    c1 = replace_sub(t1, p1, get_sub(t2, p2))
    c2 = replace_sub(t2, p2, get_sub(t1, p1))
    return c1, c2


def mutate(rng: random.Random, t: Tree, max_sub_depth: int = 3,
           term_names: List[str] = None) -> Tree:
    """子树变异：随机节点替换为新随机子树。"""
    paths = list(all_paths(t))
    p = rng.choice(paths)
    return replace_sub(t, p, rand_tree(rng, max_sub_depth, full=False,
                                       term_names=term_names))


# --------------------------------------------------------------------------- #
# 编译（提速关键）
# --------------------------------------------------------------------------- #
def to_source(node: Tree) -> str:
    """把树转成 Python 表达式源码，如 "add(q, pdiv(grem, max(csz, one)))"。"""
    if is_terminal(node):
        return node[0]
    return f"{node[0]}({to_source(node[1])}, {to_source(node[2])})"


def to_infix(node: Tree) -> str:
    """人类可读的中缀表达式，用于打印进化结果。"""
    if is_terminal(node):
        return node[0]
    sym = {"add": "+", "sub": "−", "mul": "×", "pdiv": "÷"}
    op = node[0]
    if op in sym:
        return f"({to_infix(node[1])} {sym[op]} {to_infix(node[2])})"
    return f"{op}({to_infix(node[1])}, {to_infix(node[2])})"


def compile_tree(node: Tree, term_names: List[str] = None) -> Callable:
    """编译成 lambda(len(term_names) 个终端值) -> 分数。"""
    names = term_names or active_term_names()
    src = f"lambda {', '.join(names)}: {to_source(node)}"
    return eval(src, {"add": add, "sub": sub, "mul": mul, "pdiv": pdiv,
                      "max": max, "min": min})


def scores_of(compiled: Callable, sim, k: int, j: int, t: float,
              term_names: List[str] = None,
              terminals: dict = None) -> float:
    """按 term_names 顺序取全部终端值并调用编译好的函数。

    按名字遍历而非硬编码位置，增删终端时不会错位。
    terminals 可覆盖终端表（CoGP 的 ASH 用 AGENT_TERMINALS）。
    """
    names = term_names or active_term_names()
    tbl = terminals or TERMINALS
    v = compiled(*[tbl[name][0](sim, k, j, t) for name in names])
    if v != v:                      # NaN
        return -1e18
    if v > 1e18:
        return 1e18
    if v < -1e18:
        return -1e18
    return v


def simplify(node: Tree, max_iter: int = 12) -> Tree:
    """代数化简，去掉恒零/恒一冗余子树，提升可解释性。

    规则（均在本算子集语义下严格成立）：
        sub(a,a) -> zero          pdiv(a,a) -> one        max/min(a,a) -> a
        add(a,zero) -> a          sub(a,zero) -> a        mul(a,zero) -> zero
        mul(a,one) -> a           pdiv(a,one) -> a
        两个常量子节点 -> 折叠成 one / zero（若结果恰为 1 或 0）
    """
    cur = node
    for _ in range(max_iter):
        nxt = _simplify_once(cur)
        if nxt == cur:
            break
        cur = nxt
    return cur


def _simplify_once(node: Tree) -> Tree:
    if is_terminal(node):
        return node
    op = node[0]
    a = _simplify_once(node[1])
    b = _simplify_once(node[2])

    if a == b:
        if op == "sub":
            return ("zero",)
        if op == "pdiv":
            return ("one",)
        if op in ("max", "min"):
            return a

    # sub(zero, b) = -b，本算子集无取负，故不化简
    if a == ("zero",):
        if op == "add":
            return b
        if op == "mul":
            return ("zero",)
        if op == "min":           # min(0, b) 中 b 恒非负时无意义，保守起见跳过
            pass
    if b == ("zero",):
        if op == "add":
            return a
        if op == "sub":
            return a
        if op == "mul":
            return ("zero",)
        if op == "pdiv":          # 保护性除法：a/0 -> 1
            return ("one",)
    if b == ("one",) and op in ("mul", "pdiv"):
        return a
    if a == ("one",) and op == "mul":
        return b

    # 常量折叠
    if a[0] in ("one", "zero") and b[0] in ("one", "zero"):
        va = 1.0 if a[0] == "one" else 0.0
        vb = 1.0 if b[0] == "one" else 0.0
        v = FUNCS[op](va, vb)
        if v == 1.0:
            return ("one",)
        if v == 0.0:
            return ("zero",)

    return (op, a, b)


def make_policy(tree: Tree, scope: str = "pair") -> Callable:
    """把 GP 树包装成仿真器需要的 policy。

    scope="pair"（默认）：(sim, rob, task, t) -> float，用全部 18 个终端，
        即单树 RCS 与双树中的树 A（联盟分配树）。
    scope="task"：（双树中的树 P / CoGP 的树 TPH，任务优先级树）
        (sim, task, t) -> float，只用 TASK_TERM_NAMES 任务级终端；
        终端函数签名仍是 (sim,k,j,t)，此处 k 传 -1（任务级终端不读 k）。
    scope="agent"：（CoGP 的树 ASH，智能体选择树）
        (sim, rob, t) -> float，只用 AGENT_TERM_NAMES 智能体级终端；
        j 传 -1（智能体级终端不读候选火点）。
    """
    if scope == "task":
        fn = compile_tree(tree, TASK_TERM_NAMES)

        def policy_task(sim, task, t):
            return scores_of(fn, sim, -1, task, t, TASK_TERM_NAMES)

        policy_task.tree = tree
        policy_task.source = to_infix(tree)
        return policy_task

    if scope == "agent":
        fn = compile_tree(tree, AGENT_TERM_NAMES)

        def policy_agent(sim, rob, t):
            return scores_of(fn, sim, rob, -1, t,
                             AGENT_TERM_NAMES, AGENT_TERMINALS)

        policy_agent.tree = tree
        policy_agent.source = to_infix(tree)
        return policy_agent

    fn = compile_tree(tree)

    def policy(sim, rob, task, t):
        return scores_of(fn, sim, rob, task, t)

    policy.tree = tree
    policy.source = to_infix(tree)
    return policy
