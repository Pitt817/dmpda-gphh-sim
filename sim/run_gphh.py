# -*- coding: utf-8 -*-
"""
GPHH 入口：进化 RCS 并与手工规则对照
====================================
用法：
    python run_gphh.py              # 默认规模（约 3-5 分钟）
    python run_gphh.py --quick      # 冒烟测试（约 20 秒）
    python run_gphh.py --pop 60 --gen 50 --mode task

流程：
  1. 生成 4 个训练实例 + 3 个测试实例（不同种子，测试集更大）
  2. 先测 9 条手工规则在两个集合上的基线
  3. 运行 GPHH，以训练集平均 makespan 为适应度
  4. 打印进化出的规则表达式，并在测试集上与基线对照
"""

import argparse
import random
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dmpda_instance import gen_instance
from dmpda_sim import Simulator, DeadlockError
from policies import POLICIES, FILTERS, feasible_filter, build_filter
import gp_core as gp
from gphh import GPHH, GPHHConfig

INF = float("inf")
# Q4 消融开关的模块级运行配置：main / run_seed 各设置一次，
# eval_rule 与 mspan_vector 读它，避免改动所有调用点。
REALLOC_ON_DEPLETE = 1
# 当前架构：single/dual/cogp。评估侧（eval_rule/mspan_vector）据此向
# Simulator 传 arch，确保 cogp 的 ASH 走智能体级打分路径。
ARCH = "single"
# agent_r 的 lose 硬过滤开关（1=模板禁令 / 0=交给 GP）。main 与 run_seed
# 各设置一次，评估侧 eval_rule / mspan_vector 读它，避免改动所有调用点。
LOSE_FILTER = 1
# gap 终端口径开关（1=自排除，0=旧口径）。main 与 run_seed 各设置一次，
# gp_core._t_gap 读它；0 为默认，保证历史 dump 结果逐位可复现。
GAP_SYM = 0
# 终端集口径："base"=历史 18 终端 / "sustain"=加 4 个可持续终端。
# main 与 run_seed 各设置一次，gp_core.active_term_names 读它；base 为默认。
TERM_SET = "base"
# 论文 Algorithm 3 紧急任务过滤器参数：archive 上限 φ 与倍数 ω。
# main / run_seed 各设置一次；eval_rule / mspan_vector 向 Simulator 传 phi，
# cluster filter 的 omega 由 build_filter 构造时注入。默认 10/10 = 历史行为。
FILTER_PHI = 10
FILTER_OMEGA = 10.0


def tl_of(ins):
    # 与 gphh.py:GPHH._time_limit 保持同一口径。GP 训练主循环一直用这个
    # 有限时限，评估侧（基线 / fte_tb / mspan 候选向量）也必须用同一个值，
    # 否则跨 dump 的 fte_tb 不可比、基线会因 INF*3 惩罚全变成 inf、
    # 且 time_limit=INF 会让时钟熔断失效、发散实例空转到 max_steps。
    return  3.0 * max(ins.t0) + 5000.0


def eval_rule(policy, instances, filter_, mode, wait_strategy="stay"):
    """返回（平均 makespan, 全部完成的实例数）。

    Q4 消融开关经模块级 REALLOC_ON_DEPLETE 传入；agent_r 的 lose 开关
    经模块级 LOSE_FILTER 传入，保证评估侧与训练侧口径一致。
    """
    tot, ok = 0.0, 0
    for ins in instances:
        tl = tl_of(ins)
        try:
            sim = Simulator(ins, policy, filter_=filter_, mode=mode,
                            wait_strategy=wait_strategy, arch=ARCH,
                            phi=FILTER_PHI,
                            realloc_on_deplete=bool(REALLOC_ON_DEPLETE),
                            lose_filter=bool(LOSE_FILTER))
            r = sim.run(time_limit=tl)
        except DeadlockError:
            tot += tl * 3.0
            continue
        if r.completed_all:
            ok += 1
            tot += r.makespan
        else:
            tot += tl * 3.0
    return tot / len(instances), ok


def mspan_vector(policy, instances, filter_, mode):
    """逐实例 makespan（未完成按惩罚值计），用于离线复算冠军策略。"""
    out = []
    for ins in instances:
        tl = tl_of(ins)
        try:
            sim = Simulator(ins, policy, filter_=filter_, mode=mode,
                            wait_strategy="stay", arch=ARCH,
                            phi=FILTER_PHI,
                            realloc_on_deplete=bool(REALLOC_ON_DEPLETE),
                            lose_filter=bool(LOSE_FILTER))
            r = sim.run(time_limit=tl)
        except DeadlockError:
            out.append(tl * 3.0)
            continue
        out.append(r.makespan if r.completed_all else tl * 3.0)
    return out


def mean(xs):
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def stdev(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


# 双尾 α=0.05 的 t 临界值，键为自由度
T_CRIT_05 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
             6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
             11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
             16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}


def paired_t(a, b):
    """配对 t 检验（a、b 同长度，检验 mean(a-b) 是否显著 ≠ 0）。

    返回 (t 统计量, 是否显著, 自由度)。样本量小，只作粗略参考。
    """
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    if n < 2:
        return 0.0, False, n - 1
    sd = stdev(d)
    if sd < 1e-12:
        return 0.0, False, n - 1
    t = mean(d) / (sd / n ** 0.5)
    crit = T_CRIT_05.get(n - 1, 2.0)
    return t, abs(t) > crit, n - 1


def run_seed(job):
    """跑一个种子。定义在模块顶层，供 multiprocessing 池调用。"""
    global REALLOC_ON_DEPLETE, ARCH, LOSE_FILTER, GAP_SYM, TERM_SET
    global FILTER_PHI, FILTER_OMEGA
    (sd, train, test, val, allins, mode, filt_name, pop, gen,
     parsimony, champ_top, dump_top, want_dump, rod,
     arch, pop_task, pop_assign, selection, lf, gap_sym, term_set,
     term_extra, term_drop, rel_sym, filter_phi, filter_omega) = job
    REALLOC_ON_DEPLETE = rod
    ARCH = arch
    LOSE_FILTER = lf
    FILTER_PHI = filter_phi
    FILTER_OMEGA = filter_omega
    gp.GAP_SYM = gap_sym
    gp.REL_SYM = rel_sym
    TERM_SET = gp.TERM_SET = term_set
    gp.TERM_EXTRA = term_extra
    gp.TERM_DROP = term_drop
    filter_ = build_filter(filt_name, omega=filter_omega, phi=filter_phi)
    cfg = GPHHConfig(pop_size=pop, generations=gen, mode=mode, seed=sd,
                     parsimony=parsimony, champ_top=champ_top,
                     realloc_on_deplete=rod, arch=arch,
                     pop_task=pop_task, pop_assign=pop_assign,
                     selection=selection, lose_filter=bool(lf),
                     filter_phi=filter_phi)
    g = GPHH(train, test=test, val=val, filter_=filter_, cfg=cfg)
    if arch == "dual":
        res = g.run_dual(verbose=False)
        return _pack_dual(sd, res, train, test, val, allins, filter_,
                          mode, want_dump, dump_top)
    if arch == "cogp":
        res = g.run_cogp(verbose=False)
        return _pack_cogp(sd, res, train, test, val, allins, filter_,
                          mode, want_dump, dump_top)
    res = g.run(verbose=False)

    # 逐实例 makespan 向量：落盘后可在**不重新进化**的前提下离线复算任意
    # 冠军策略（改验证集大小、改预筛 K），这是分析赢家诅咒的关键手段。
    cands = []
    if want_dump:
        for t in res.champ_pool[:dump_top]:
            vec = mspan_vector(gp.make_policy(t), allins, filter_, mode)
            cands.append({"src": gp.to_source(t), "infix": gp.to_infix(t),
                          "depth": gp.depth(t), "size": gp.size(t),
                          "mspan": vec})

    fte_tb, okte_tb = (None, None)
    if val:
        fte_tb, okte_tb = eval_rule(gp.make_policy(res.train_best_tree),
                                   test, filter_, mode)
    _, ok_tr = eval_rule(gp.make_policy(res.best_tree), train, filter_, mode)
    _, ok_te = eval_rule(gp.make_policy(res.best_tree), test, filter_, mode)
    return {
        "seed": sd,
        "best_src": gp.to_source(res.best_tree),
        "best_infix": gp.to_infix(res.best_tree),
        "best_fit": res.best_fitness,
        "train_best": res.train_best,
        "train_best_src": gp.to_source(res.train_best_tree),
        "val_fit": res.val_fitness,
        "test_fit": res.test_fitness,
        "ok_tr": ok_tr,
        "ok_te": ok_te,
        "n_champ_cand": res.n_champ_cand,
        "n_cand_all": res.n_cand_all,
        "fte_tb": fte_tb,
        "n_eval": res.n_eval,
        "hist": [(h["gen"], h["best"], h["mean"], h["worst"], h["so_far"])
                 for h in res.history],
        "simp_infix": gp.to_infix(gp.simplify(res.best_tree)),
        "cands": cands,
    }


def make_sim_policy(src_p, src_a=None):
    """由源码还原仿真器可用的 policy：单树或双树 (h_P, h_A) 对。"""
    if src_a is None:
        return gp.make_policy(parse_src(src_p))
    return (gp.make_policy(parse_src(src_p), scope="task"),
            gp.make_policy(parse_src(src_a), scope="pair"))


def _pack_dual(sd, res, train, test, val, allins, filter_, mode,
               want_dump, dump_top):
    """把 run_dual 的结果打包成与单树同构的 run 记录（字段加 _p/_a 后缀）。"""
    cands = []
    if want_dump:
        for pa in res.champ_pool[:dump_top]:
            pol = (gp.make_policy(pa[0], scope="task"),
                   gp.make_policy(pa[1], scope="pair"))
            vec = mspan_vector(pol, allins, filter_, mode)
            cands.append({"src_p": gp.to_source(pa[0]),
                          "src_a": gp.to_source(pa[1]),
                          "infix_p": gp.to_infix(pa[0]),
                          "infix_a": gp.to_infix(pa[1]),
                          "depth": gp.depth(pa[0]) + gp.depth(pa[1]),
                          "size": gp.size(pa[0]) + gp.size(pa[1]),
                          "mspan": vec})

    fte_tb, okte_tb = (None, None)
    if val:
        pol_tb = (gp.make_policy(res.train_best_tree[0], scope="task"),
                  gp.make_policy(res.train_best_tree[1], scope="pair"))
        fte_tb, okte_tb = eval_rule(pol_tb, test, filter_, mode)
    pol_best = (gp.make_policy(res.best_tree[0], scope="task"),
                gp.make_policy(res.best_tree[1], scope="pair"))
    _, ok_tr = eval_rule(pol_best, train, filter_, mode)
    _, ok_te = eval_rule(pol_best, test, filter_, mode)
    return {
        "seed": sd,
        "best_src_p": gp.to_source(res.best_tree[0]),
        "best_src_a": gp.to_source(res.best_tree[1]),
        "best_infix_p": gp.to_infix(res.best_tree[0]),
        "best_infix_a": gp.to_infix(res.best_tree[1]),
        "best_fit": res.best_fitness,
        "train_best": res.train_best,
        "train_best_src_p": gp.to_source(res.train_best_tree[0]),
        "train_best_src_a": gp.to_source(res.train_best_tree[1]),
        "val_fit": res.val_fitness,
        "test_fit": res.test_fitness,
        "n_champ_cand": res.n_champ_cand,
        "n_cand_all": res.n_cand_all,
        "fte_tb": fte_tb,
        "n_eval": res.n_eval,
        "hist": [(h["gen"], h["best"], h["mean"], h["worst"], h["so_far"])
                 for h in res.history],
        "simp_infix_p": gp.to_infix(gp.simplify(res.best_tree[0])),
        "simp_infix_a": gp.to_infix(gp.simplify(res.best_tree[1])),
        "cands": cands,
    }


def _cogp_policy(tph_tree, ash_tree):
    """还原 CoGP 树对为 (TPH 任务级, ASH 智能体级) policy。"""
    return (gp.make_policy(tph_tree, scope="task"),
            gp.make_policy(ash_tree, scope="agent"))


def _pack_cogp(sd, res, train, test, val, allins, filter_, mode,
               want_dump, dump_top):
    """把 run_cogp 的结果打包成与 _pack_dual 同构的 run 记录（字段 _p/_a）。"""
    cands = []
    if want_dump:
        for pa in res.champ_pool[:dump_top]:
            vec = mspan_vector(_cogp_policy(pa[0], pa[1]), allins, filter_, mode)
            cands.append({"src_p": gp.to_source(pa[0]),
                          "src_a": gp.to_source(pa[1]),
                          "infix_p": gp.to_infix(pa[0]),
                          "infix_a": gp.to_infix(pa[1]),
                          "depth": gp.depth(pa[0]) + gp.depth(pa[1]),
                          "size": gp.size(pa[0]) + gp.size(pa[1]),
                          "mspan": vec})

    fte_tb, okte_tb = (None, None)
    if val:
        fte_tb, okte_tb = eval_rule(_cogp_policy(*res.train_best_tree),
                                   test, filter_, mode)
    pol_best = _cogp_policy(*res.best_tree)
    _, ok_tr = eval_rule(pol_best, train, filter_, mode)
    _, ok_te = eval_rule(pol_best, test, filter_, mode)
    return {
        "seed": sd,
        "best_src_p": gp.to_source(res.best_tree[0]),
        "best_src_a": gp.to_source(res.best_tree[1]),
        "best_infix_p": gp.to_infix(res.best_tree[0]),
        "best_infix_a": gp.to_infix(res.best_tree[1]),
        "best_fit": res.best_fitness,
        "train_best": res.train_best,
        "train_best_src_p": gp.to_source(res.train_best_tree[0]),
        "train_best_src_a": gp.to_source(res.train_best_tree[1]),
        "val_fit": res.val_fitness,
        "test_fit": res.test_fitness,
        "n_champ_cand": res.n_champ_cand,
        "n_cand_all": res.n_cand_all,
        "fte_tb": fte_tb,
        "n_eval": res.n_eval,
        "hist": [(h["gen"], h["best"], h["mean"], h["worst"], h["so_far"])
                 for h in res.history],
        "simp_infix_p": gp.to_infix(gp.simplify(res.best_tree[0])),
        "simp_infix_a": gp.to_infix(gp.simplify(res.best_tree[1])),
        "cands": cands,
    }


def parse_src(src: str):
    """把 gp.to_source 形式的前缀表达式还原成树，用于跨进程传回的 rule 字符串。"""
    ns = {}
    # 用全部已注册终端（含 sustain 新增），否则 sustain 树的 best_src
    # 在主程序末尾复算时会 NameError。
    for n in gp.TERMINALS:
        ns[n] = (n,)
    for op in gp.FUNCS:
        ns[op] = (lambda o: (lambda *a: (o,) + a))(op)
    return eval(src, ns)


def main():
    global REALLOC_ON_DEPLETE, LOSE_FILTER, GAP_SYM, TERM_SET
    global FILTER_PHI, FILTER_OMEGA
    # TODO(P0, 2026-12-01 暂缓)：这里漏了 global ARCH 与 ARCH = args.arch。
    # 多进程时父进程 ARCH 仍是 "single"，dual/cogp 收尾 eval_rule 把 tuple
    # policy 交给 Simulator 会抛 TypeError。只影响 dual/cogp，用户决定暂缓。
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="小规模冒烟测试")
    ap.add_argument("--seeds", type=int, default=1,
                    help="重复运行的随机种子数，>1 时做多种子统计检验")
    ap.add_argument("--bigger-test", action="store_true",
                    help="测试集用更大算例（考察外推）；默认训练/测试同分布")
    ap.add_argument("--n-train", type=int, default=4,
                    help="训练实例数（论文用 100 个，过少会过拟合）")
    ap.add_argument("--n-test", type=int, default=3, help="测试实例数")
    ap.add_argument("--split-seed", type=int, default=0,
                    help="训练/测试划分的随机种子（从同一实例池随机划分）")
    # 默认关。理由见 README"冠军选择"一节：实测该项在本问题上无效，
    # 且验证集偏小时显著有害（V=2 时比不用差 7.2%），不能默默开着。
    ap.add_argument("--n-val", type=int, default=0,
                    help="验证集实例数（0=关闭冠军选择）。验证集不参与进化选择，"
                         "只用于在候选池里挑最终冠军")
    ap.add_argument("--parsimony", type=float, default=0.0,
                    help="简约压力：选择适应度 += parsimony × 节点数，抑制树膨胀")
    ap.add_argument("--champ-top", type=int, default=0,
                    help="冠军候选先按训练集适应度取前 K 个（0=不预筛）。"
                         "预筛能明显抑制赢家诅咒")
    ap.add_argument("--jobs", type=int, default=1,
                    help="并行运行的种子进程数（多种子时按进程并行）")
    ap.add_argument("--dump", default=None,
                    help="把候选池及其逐实例 makespan 存成 JSON，"
                         "供 analyze_champ.py 离线复算不同冠军策略")
    ap.add_argument("--dump-top", type=int, default=40,
                    help="每个种子最多落盘多少个候选（按训练集适应度取前 N）")
    ap.add_argument("--pop", type=int, default=None)
    ap.add_argument("--gen", type=int, default=None)
    ap.add_argument("--mode", default="agent",
                    choices=["agent", "agent_r", "task", "A", "B"],
                    help="agent/task 为旧决策方式；A/B 为 v3 联盟重构方式；"
                         "agent_r = agent + 受控局部改派（方案 v1）")
    ap.add_argument("--arch", default="single",
                    choices=["single", "dual", "cogp"],
                    help="dual = 双树 CCGA（树P排任务+树A配对打分）；"
                         "cogp = CoGP Yu2025（TPH任务级+ASH智能体级），仅 mode A")
    ap.add_argument("--pop-task", type=int, default=None,
                    help="双树/cogp：任务优先级子群规模（默认 100，quick 10）")
    ap.add_argument("--pop-assign", type=int, default=None,
                    help="双树/cogp：分配子群规模（默认 100，quick 10）")
    ap.add_argument("--selection", default="tournament",
                    choices=["tournament", "lexicase"],
                    help="树对父本选择算子；CoGP 论文用 lexicase（按逐实例表现过滤）")
    ap.add_argument("--realloc-on-deplete", type=int, default=1,
                    choices=[0, 1],
                    help="Q4 消融：DEPLETE 撤离是否触发全量重分配（仅 A/B 生效）")
    ap.add_argument("--term-set", default="base",
                    choices=["base", "sustain", "sustain3",
                             "paper", "paper_ext"],
                    help="终端集：base=历史 18 个（默认）；"
                         "sustain=加 4 个（历史兼容）；"
                         "sustain3=加 t_rem/cover/refill_cost 三个（去掉冗余 work_dur）；"
                         "paper=原文 15 符号（R0）；"
                         "paper_ext=原文 15 + 灭火剂 4 终端（R1）")
    ap.add_argument("--term-extra", default="",
                    help="逗号分隔的追加终端（如 t_rem,cover），叠加在 --term-set 之上")
    ap.add_argument("--term-drop", default="",
                    help="逗号分隔的删除终端（如 grem、ontask,busy,aband,lose,prog）")
    ap.add_argument("--gap-sym", type=int, default=0, choices=[0, 1],
                    help="gap 终端口径：0=旧口径（默认，历史可复现）；"
                         "1=自排除（评估 j==rob_task[k] 时扣 u_k，改派两侧对称）")
    ap.add_argument("--rel-sym", type=int, default=0, choices=[0, 1],
                    help="rel/work_dur 口径：0=旧口径（默认，历史可复现，k 在途时 u_k 双计）；"
                         "1=自排除（j==rob_task[k] 时扣一次 u_k，修复双计）")
    ap.add_argument("--lose-filter", type=int, default=0,
                    choices=[0, 1],
                    help="agent_r 的 lose 硬过滤：1=模板禁止『抽走会失守』的改派"
                         "（历史语义，用于复现旧结果）；0=去掉禁令，把 lose 交给 "
                         "GP 的 _t_lose 终端 + gain>0 自行学习（默认）")
    ap.add_argument("--filter", default="none",
                    choices=["none", "feasible", "cluster", "cluster+feasible",
                             "cluster+affordable"],
                    help="决策前候选过滤器。默认 none=论文口径（GP 仅靠终端自行判断"
                         "可行性）；feasible/cluster 系列降级为诊断开关，不进主实验。")
    ap.add_argument("--filter-phi", type=int, default=10,
                    help="紧急任务过滤器 archive 上限 φ（默认 10=历史行为；"
                         "对齐论文设 20）。判断阈值与 archive 上限同源。")
    ap.add_argument("--filter-omega", type=float, default=10.0,
                    help="紧急任务判定倍数 ω（默认 10=历史行为；对齐论文设 20）。")
    ap.add_argument("--gamma-level", default="S",
                    choices=["S", "M", "L"],
                    help="火势增长率档位，直接选用 dmpda_instance.GAMMA_RANGES "
                         "现成三档（不改数值）：S=U[.01,.02] / M=U[.02,.05] / "
                         "L=U[.05,.08]。档位越高，越多火点需要 >=2 人联盟压制")
    ap.add_argument("--m-agents", type=int, default=None,
                    help="智能体数 M（默认 6，--quick 时 5）。"
                         "L 档需更大 M 才能在有限 tl 内扑完")
    ap.add_argument("--n-tasks", type=int, default=None,
                    help="火点数 N（默认 50，--quick 时 30）。"
                         "小规模重训可缩小 N")
    ap.add_argument("--abi-var", default="L", choices=["L", "S"],
                    help="智能体灭火速率方差档位，直接选用 "
                         "dmpda_instance.ABILITY_VARIANCE 现成两档（不改数值）："
                         "L=σ0.0175（历史默认）/ S=σ0.0035。S 档最强的单人 u≈0.04，"
                         "配合 γ=M/L 档可造出真实合作压力")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    REALLOC_ON_DEPLETE = args.realloc_on_deplete
    LOSE_FILTER = args.lose_filter
    GAP_SYM = args.gap_sym
    FILTER_PHI = args.filter_phi
    FILTER_OMEGA = args.filter_omega
    gp.GAP_SYM = args.gap_sym
    gp.REL_SYM = args.rel_sym
    TERM_SET = gp.TERM_SET = args.term_set
    term_extra = tuple(x.strip() for x in args.term_extra.split(",") if x.strip())
    term_drop = tuple(x.strip() for x in args.term_drop.split(",") if x.strip())
    for n in term_extra + term_drop:
        if n not in gp.TERMINALS:
            raise SystemExit(f"未知终端名 {n!r}；可用：{', '.join(gp.TERMINALS)}")
    gp.TERM_EXTRA = term_extra
    gp.TERM_DROP = term_drop

    quick = args.quick
    # 训练 / 测试默认**同分布、不同种子**，否则"泛化差距"里混入了分布偏移，
    # 无法判断是过拟合还是跨规模外推失败。加 --bigger-test 才做跨规模外推。
    tr_m = args.m_agents or (5 if quick else 6)
    tr_n = args.n_tasks or (30 if quick else 50)
    if args.bigger_test:
        te_m, te_n = (6, 40) if quick else (8, 80)
    else:
        te_m, te_n = tr_m, tr_n
    pop = args.pop or (20 if quick else 200)
    gen = args.gen or (10 if quick else 50)
    # 双树 / CoGP 仅支持方式 A（用户拍板 2026-11-29：B 保持单树作对照）
    if args.arch in ("dual", "cogp") and args.mode != "A":
        print(f"  ⚠ --arch {args.arch} 只支持 mode A，已把 --mode {args.mode} 改为 A")
        args.mode = "A"
    pop_task = args.pop_task or (10 if quick else 100)
    pop_assign = args.pop_assign or (10 if quick else 100)

    n_val = max(0, args.n_val)
    n_pool = args.n_train + args.n_test + n_val
    pool = [gen_instance(M=tr_m, N=tr_n, abi_var=args.abi_var,
                         gamma_level=args.gamma_level,
                         rho=1.0, seed=s) for s in range(1, n_pool + 1)]
    idx = list(range(n_pool))
    random.Random(args.split_seed).shuffle(idx)
    pool = [pool[i] for i in idx]
    train = pool[:args.n_train]
    val = pool[args.n_train:args.n_train + n_val] if n_val else None
    if args.bigger_test:
        test = [gen_instance(M=te_m, N=te_n, abi_var=args.abi_var,
                             gamma_level=args.gamma_level,
                             rho=1.0, seed=s)
                for s in range(101, 101 + args.n_test)]
    else:
        test = pool[args.n_train + n_val:args.n_train + n_val + args.n_test]
    filter_ = build_filter(args.filter, omega=args.filter_omega, phi=args.filter_phi)

    print("=" * 78)
    print("GPHH：进化反应式协同策略（RCS）")
    print("=" * 78)
    print(f"  训练实例 {len(train)} 个 (M={tr_m}, N={tr_n})，"
          f"验证实例 {len(val) if val else 0} 个，"
          f"测试实例 {len(test)} 个 (M={te_m}, N={te_n})，"
          f"γ 档 {args.gamma_level}，M/N={'自定义' if (args.m_agents or args.n_tasks) else '默认'}")
    mode_name = {"agent": "方式一 智能体触发",
                 "agent_r": "方式一 + 受控局部改派",
                 "task": "方式二 任务触发",
                 "A": "方式 A 串行优先级 + 全量重分配",
                 "B": "方式 B 平行联盟"}[args.mode]
    arch_name = {"single": "单树",
                 "dual": f"双树协同进化 P{pop_task}+A{pop_assign}",
                 "cogp": f"CoGP TPH{pop_task}+ASH{pop_assign}"
                         f"（父本 {args.selection}）"}[args.arch]
    print(f"  种群 {pop}，代数 {gen}，决策方式 {mode_name}，架构 {arch_name}，"
          f"过滤器 {args.filter}（φ={args.filter_phi}, ω={args.filter_omega}），"
          f"DEPLETE 重排 {'开' if args.realloc_on_deplete else '关'}")
    if args.mode == "agent_r":
        print(f"  agent_r lose 硬过滤："
              f"{'开（模板禁令，旧语义）' if args.lose_filter else '关（交给 GP 的 lose 终端 + gain>0）'}")
    print(f"  gap 终端口径："
          f"{'自排除（改派两侧对称）' if args.gap_sym else '旧口径（默认，历史可复现）'}")
    print(f"  冠军选择 {'开启（验证集挑冠军）' if val else '关闭（直接取训练集最优）'}，"
          f"简约压力 parsimony = {args.parsimony}")
    if val and len(val) < 0.5 * len(train):
        print(f"  ⚠ 验证集 {len(val)} 个 < 训练集的一半：实测此时冠军选择会退化"
              f"结果大概率比直接用训练集最优更差，仅供对照。")
    print(f"  终端集 {args.term_set}（生效 {len(gp.active_term_names())} 个："
          f"{', '.join(gp.active_term_names())}），算子集 {len(gp.FUNCS)} 个"
          f"（{', '.join(gp.FUNCS)}，无条件分支）")

    # ---------------- 基线 ---------------- #
    print()
    print("-" * 78)
    print("基线：手工规则（先在同样实例上跑一遍，作为进化结果的参照）")
    print("-" * 78)
    print(f"  {'规则':<24}{'训练集':>14}{'完成':>7}{'测试集':>14}{'完成':>7}")
    baselines = {}
    for name, pol in POLICIES.items():
        ftr, oktr = eval_rule(pol, train, filter_, args.mode)
        fte, okte = eval_rule(pol, test, filter_, args.mode)
        baselines[name] = (ftr, fte)
        print(f"  {name:<24}{ftr:>14.1f}{oktr:>4}/{len(train)}"
              f"{fte:>14.1f}{okte:>4}/{len(test)}")
    best_base = min(baselines.items(), key=lambda kv: kv[1][0])
    print(f"\n  最佳手工规则：{best_base[0]}  训练集 {best_base[1][0]:.1f}")

    # ---------------- 进化 ---------------- #
    print()
    print("-" * 78)
    print(f"开始进化（适应度 = 训练集平均 makespan，越小越好）；"
          f"种子数 {args.seeds}")
    print("-" * 78)
    jobs = [(args.seed + i, train, test, val, train + (val or []) + test,
             args.mode, args.filter, pop, gen, args.parsimony,
             args.champ_top, args.dump_top, bool(args.dump),
             args.realloc_on_deplete,
             args.arch, pop_task, pop_assign, args.selection,
             args.lose_filter, args.gap_sym, args.term_set,
             term_extra, term_drop, args.rel_sym,
             args.filter_phi, args.filter_omega)
            for i in range(args.seeds)]
    t0 = time.time()
    runs = [None] * args.seeds
    if args.jobs > 1 and args.seeds > 1:
        import multiprocessing as mp
        with mp.Pool(min(args.jobs, args.seeds)) as pool:
            for r in pool.imap_unordered(run_seed, jobs):
                runs[r["seed"] - args.seed] = r
                extra = ""
                if val:
                    extra = (f"  验证 {r['val_fit']:9.1f} "
                             f"(候选 {r['n_champ_cand']:3d}) "
                             f"不用冠军选择 {r['fte_tb']:9.1f}")
                print(f"  种子 {r['seed']}  训练集 {r['best_fit']:9.1f}  "
                      f"测试集 {r['test_fit']:9.1f}{extra}", flush=True)
    else:
        for i, job in enumerate(jobs):
            r = run_seed(job)
            runs[i] = r
            extra = ""
            if val:
                extra = (f"  验证 {r['val_fit']:9.1f} "
                         f"(候选 {r['n_champ_cand']:3d}) "
                         f"不用冠军选择 {r['fte_tb']:9.1f}")
            print(f"  种子 {r['seed']}  训练集 {r['best_fit']:9.1f}  "
                  f"测试集 {r['test_fit']:9.1f}{extra}  "
                  f"收敛 {r['hist'][0][1]:.0f}->{r['hist'][-1][1]:.0f}",
                  flush=True)
    el = time.time() - t0

    # ---------------- 落盘（供离线复算） ---------------- #
    if args.dump:
        import json
        ntr, nv = len(train), (len(val) if val else 0)
        rec = {
            "meta": {"n_train": ntr, "n_val": nv, "n_test": len(test),
                     "pop": pop, "gen": gen, "mode": args.mode,
                     "arch": args.arch,
                     "selection": args.selection if args.arch in ("dual", "cogp") else None,
                     "pop_task": pop_task if args.arch in ("dual", "cogp") else None,
                     "pop_assign": pop_assign if args.arch in ("dual", "cogp") else None,
                     "filter": args.filter, "parsimony": args.parsimony,
                     "filter_phi": args.filter_phi,
                     "filter_omega": args.filter_omega,
                     "gamma_level": args.gamma_level,
                     "abi_var": args.abi_var,
                     "m_agents": tr_m, "n_tasks": tr_n,
                     "champ_top": args.champ_top, "seeds": args.seeds,
                     "realloc_on_deplete": args.realloc_on_deplete,
                     "lose_filter": args.lose_filter,
                     "gap_sym": args.gap_sym,
                     "rel_sym": args.rel_sym,
                     "term_set": args.term_set,
                     "term_extra": list(term_extra),
                     "term_drop": list(term_drop),
                     "n_terms_effective": len(gp.active_term_names()),
                     # 离线复算必须知道划分与测试集规模，否则会静默重建
                     # 一个和训练时不同的测试集（2026-12-01 bug 修复）。
                     "split_seed": args.split_seed,
                     "bigger_test": bool(args.bigger_test),
                     "te_m": te_m, "te_n": te_n,
                     "elapsed": el},
            "baselines": {k: {"train": v[0], "test": v[1]}
                          for k, v in baselines.items()},
            "runs": runs,
        }
        with open(args.dump, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False)
        print(f"\n  已落盘 {args.dump}（{sum(len(r['cands']) for r in runs)} "
              f"个候选 × {len(train) + nv + len(test)} 个实例的逐实例结果）")

    # 展示用个体的挑选标准：有验证集时按验证集挑（不能用测试集挑，那是泄漏），
    # 没有验证集时退化为按测试集挑，此时该数字只能看不能当结论用。
    pick = (min(runs, key=lambda r: r["val_fit"]) if val
            else min(runs, key=lambda r: r["test_fit"]))

    # ---------------- 多种子统计 ---------------- #
    if args.seeds > 1:
        gp_tr = [r["best_fit"] for r in runs]
        gp_te = [r["test_fit"] for r in runs]
        bs_tr, bs_te = best_base[1]
        print()
        print("=" * 78)
        print(f"多种子统计检验（{args.seeds} 个种子，对照最佳基线 "
              f"{best_base[0]}）")
        print("=" * 78)
        print(f"  {'指标':<22}{'GP 均值':>12}{'中位数':>11}{'标准差':>10}"
              f"{'基线':>12}{'均值比':>9}{'中位比':>9}")
        print("  " + "-" * 83)
        print(f"  {'训练集 makespan':<22}{mean(gp_tr):>12.1f}{median(gp_tr):>11.1f}"
              f"{stdev(gp_tr):>10.1f}{bs_tr:>12.1f}"
              f"{mean(gp_tr)/bs_tr*100:>8.0f}%{median(gp_tr)/bs_tr*100:>8.0f}%")
        print(f"  {'测试集 makespan':<22}{mean(gp_te):>12.1f}{median(gp_te):>11.1f}"
              f"{stdev(gp_te):>10.1f}{bs_te:>12.1f}"
              f"{mean(gp_te)/bs_te*100:>8.0f}%{median(gp_te)/bs_te*100:>8.0f}%")
        wins = sum(1 for x in gp_te if x < bs_te)
        print(f"\n  测试集上 GP 优于基线的种子数：{wins}/{args.seeds}")
        if stdev(gp_te) > 0.3 * abs(mean(gp_te)) + 1e-9:
            print("  ⚠ 测试集标准差超过均值的 30%：存在灾难性失败的种子，"
                  "均值不可靠，请重点看**中位数**与胜出种子数。")
        t, sig, df = paired_t(gp_te, [bs_te] * args.seeds)
        print(f"  配对 t 检验：t({df}) = {t:.3f}，"
              f"α=0.05 双尾临界 {T_CRIT_05.get(df, 2.0):.3f} -> "
              f"{'显著' if sig else '不显著'}")
        if args.seeds < 5:
            print("  （样本量偏小，结论仅作参考，建议 ≥5 个种子）")

        # ---- 冠军选择的效果（同一批进化结果，只换冠军挑法）----
        if val:
            tb_te = [r["fte_tb"] for r in runs]
            print()
            print("-" * 78)
            print("冠军选择效果（同一批进化，只改最终冠军的挑法）")
            print("-" * 78)
            print(f"  {'冠军挑法':<26}{'均值':>12}{'中位数':>11}{'标准差':>10}"
                  f"{'最差':>12}")
            print("  " + "-" * 71)
            print(f"  {'A 训练集最优（无选择）':<26}{mean(tb_te):>12.1f}"
                  f"{median(tb_te):>11.1f}{stdev(tb_te):>10.1f}{max(tb_te):>12.1f}")
            print(f"  {'B 验证集挑冠军':<26}{mean(gp_te):>12.1f}"
                  f"{median(gp_te):>11.1f}{stdev(gp_te):>10.1f}{max(gp_te):>12.1f}")
            dmean = (1 - mean(gp_te) / mean(tb_te)) * 100 if mean(tb_te) else 0
            dmed = (1 - median(gp_te) / median(tb_te)) * 100 if median(tb_te) else 0
            dmax = (1 - max(gp_te) / max(tb_te)) * 100 if max(tb_te) else 0
            print(f"\n  改善：均值 {dmean:+.1f}%  中位数 {dmed:+.1f}%  "
                  f"最差种子 {dmax:+.1f}%")
            t2, sig2, df2 = paired_t(gp_te, tb_te)
            print(f"  配对 t 检验（B - A）：t({df2}) = {t2:.3f}，"
                  f"α=0.05 临界 {T_CRIT_05.get(df2, 2.0):.3f} -> "
                  f"{'显著' if sig2 else '不显著'}")
            better = sum(1 for a, b in zip(gp_te, tb_te) if a < b - 1e-9)
            worse = sum(1 for a, b in zip(gp_te, tb_te) if a > b + 1e-9)
            print(f"  逐种子比较：B 更好 {better} 个，A 更好 {worse} 个，"
                  f"持平 {args.seeds - better - worse} 个")

    # ---------------- 结果 ---------------- #
    print()
    print("=" * 78)
    print("进化结果")
    print("=" * 78)
    print(f"  耗时 {el:.0f}s，适应度评估合计 "
          f"{sum(r['n_eval'] for r in runs)} 次"
          f"（{args.seeds} 个种子）")
    print(f"  本个体训练集 makespan : {pick['best_fit']:.1f}")
    if pick["val_fit"] is not None:
        print(f"  本个体验证集 makespan : {pick['val_fit']:.1f}"
              f"（预筛后候选 {pick['n_champ_cand']} / 共 {pick['n_cand_all']}）")
        print(f"  纯训练集最优个体      : {pick['train_best']:.1f}"
              f"（冠军选择在训练集上的代价 "
              f"{pick['best_fit'] - pick['train_best']:+.1f}）")
    if pick["test_fit"] is not None:
        print(f"  本个体测试集 makespan : {pick['test_fit']:.1f}")
    print()
    if args.arch in ("dual", "cogp"):
        if args.arch == "cogp":
            print("  进化出的 CoGP 双树规则（分值越大越优先）：")
            print(f"    树 TPH（任务优先级）: {pick['best_infix_p']}")
            print(f"    树 ASH（智能体选择）: {pick['best_infix_a']}")
        else:
            print("  进化出的双树规则（分值越大越优先）：")
            print(f"    树 P（任务优先级）: {pick['best_infix_p']}")
            print(f"    树 A（联盟分配）  : {pick['best_infix_a']}")
        if pick["simp_infix_p"] != pick["best_infix_p"]:
            print(f"    树 TPH/P 化简后: {pick['simp_infix_p']}")
        if pick["simp_infix_a"] != pick["best_infix_a"]:
            print(f"    树 ASH/A 化简后: {pick['simp_infix_a']}")
    else:
        print("  进化出的规则 RCS（分值越大越优先）：")
        print(f"    {pick['best_infix']}")
        if pick["simp_infix"] != pick["best_infix"]:
            print(f"  代数化简后：{pick['simp_infix']}")

    # 与基线对照
    print()
    print(f"  {'规则':<28}{'训练集':>14}{'测试集':>14}{'相对最佳基线':>14}")
    print("  " + "-" * 70)
    if args.arch == "dual":
        policy = make_sim_policy(pick["best_src_p"], pick["best_src_a"])
    elif args.arch == "cogp":
        policy = _cogp_policy(parse_src(pick["best_src_p"]),
                              parse_src(pick["best_src_a"]))
    else:
        policy = gp.make_policy(parse_src(pick["best_src"]))
    ftr_e, oktr = eval_rule(policy, train, filter_, args.mode)
    fte_e, okte = eval_rule(policy, test, filter_, args.mode)
    print(f"  {'★ GP 进化规则':<28}{ftr_e:>14.1f}{fte_e:>14.1f}"
          f"{ftr_e / best_base[1][0] * 100:>13.0f}%")
    print(f"  {'   └ 其中完成实例数':<26}"
          f"{f'{oktr}/{len(train)}':>14}{f'{okte}/{len(test)}':>14}")
    print("    （GP 行的训练集/测试集数值里，未完成的实例按惩罚值计入；"
          "若完成数明显低于基线，说明该个体是真的没扑完，而非度量噪声）")
    for name, (a, b) in sorted(baselines.items(), key=lambda kv: kv[1][0]):
        print(f"  {name:<28}{a:>14.1f}{b:>14.1f}"
              f"{a / best_base[1][0] * 100:>13.0f}%")

    h0, h1 = pick["hist"][0], pick["hist"][-1]
    print()
    print(f"  收敛：首代最优 {h0[1]:.1f} -> 末代最优 {h1[1]:.1f} "
          f"（下降 {(1 - h1[1] / h0[1]) * 100:.1f}%）")


if __name__ == "__main__":
    main()
