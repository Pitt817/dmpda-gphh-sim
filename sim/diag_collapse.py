# -*- coding: utf-8 -*-
"""
诊断：灾难性种子是不是"打分退化"造成的？
=========================================

假设
----
GP 树里有 protected 除法，某些 (智能体, 火点) 组合上可能溢出到 inf，
再经 inf − inf 变成 NaN。`scores_of` 会把 NaN 钳到 −1e18、把大值截断到
±1e18。钳位是够用的，但**副作用**是：一个决策点上若所有候选都被钳到同一个
极值，`_decide` 里的严格 `>` 比较就永远选第一个候选——RCS 退化成"固定选
最小编号任务"，策略等于随机，makespan 自然崩掉。

本脚本统计三个量，看森林退化的严重程度：

    决策点总数 n
    全同分决策点占比 tie_rate    所有候选分数完全相等
    触界决策点占比 clamp_rate    至少一个候选被钳到 ±1e18 / NaN
    平均候选数

对照组是手工规则（Nearest 等），它们不会触界，用来给出正常基线。

用法
----
    python diag_collapse.py --src "add(q, pdiv(grem, max(csz, one)))"
    python diag_collapse.py --rule nearest
    python diag_collapse.py --src "..." --instances 8
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dmpda_instance import gen_instance
from dmpda_sim import Simulator, DeadlockError
from policies import POLICIES, feasible_filter
import gp_core as gp

BOUND = 1e17


def parse_src(src: str):
    """把 gp.to_source 形式的前缀表达式还原成树，例如 "add(q, rel)"。"""
    ns = {}
    for n in gp.TERM_NAMES:
        ns[n] = (n,)
    for op in gp.FUNCS:
        ns[op] = (lambda o: (lambda *a: (o,) + a))(op)
    return eval(src, ns)


class ProbeSim(Simulator):
    """带探针的仿真器。

    为什么不覆写 `_decide`：方式二（任务触发）压根不走 `_decide`——它直接在
    `_decision_stage` 里对候选火点按 max_{k∈pool} score(k,j) 排序。所以探针
    只能落在 policy 本身，再按**决策阶段**把打分记录分组：

        方式一 agent：一组 = 某智能体对全部候选火点的打分，argmax 选火点
        方式二 task ：一组 = 某火点对池内全部智能体的打分，取 max 后再排序

    只有"组内 ≥2 个候选"才构成真正的选择，单候选组不计入同分率
    （否则公平性会被大量无选择余地的情况稀释，读不出退化信号）。
    """

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.probe = {"n": 0, "usable": 0, "tie": 0, "clamp": 0,
                      "all_clamp": 0, "n_cand": 0}
        self._log = []
        base = self.policy
        self._wrapped = lambda rob, task, t: self._rec(base, rob, task, t)
        self.policy = lambda sim, rob, task, t: self._wrapped(rob, task, t)

    def _rec(self, base, rob, task, t):
        v = base(self, rob, task, t)
        self._log.append((rob, task, v))
        return v

    def _decision_stage(self, idle, t, heap):
        self._log = []
        out = super()._decision_stage(idle, t, heap)
        self._analyze()
        return out

    def _analyze(self):
        if not self._log:
            return
        p = self.probe
        # 方式一按智能体分组，方式二按火点分组
        key_i = 0 if self.mode == "agent" else 1
        groups = {}
        for rob, task, v in self._log:
            groups.setdefault((rob, task)[key_i], []).append(v)

        p["n"] += len(groups)
        p["n_cand"] += sum(len(v) for v in groups.values())
        for vals in groups.values():
            nc = sum(1 for v in vals if abs(v) >= BOUND)
            if nc:
                p["clamp"] += 1
            if nc == len(vals):
                p["all_clamp"] += 1
            if len(vals) < 2:
                continue                       # 没得选，不计入同分率
            p["usable"] += 1
            # 方式二只用组内最大值参与排序，方式一的每个分量都直接参与比较
            rep = vals if self.mode == "agent" else [max(vals)] * len(vals)
            if len(set(rep)) == 1:
                p["tie"] += 1


def probe(policy, instances, mode="task", filter_=feasible_filter):
    agg = {"n": 0, "tie": 0, "clamp": 0, "all_clamp": 0, "n_cand": 0}
    tot, ok = 0.0, 0
    for ins in instances:
        tl = 3.0 * max(ins.t0) + 5000.0
        try:
            sim = ProbeSim(ins, policy, filter_=filter_, mode=mode,
                           wait_strategy="stay")
            r = sim.run(time_limit=tl)
        except DeadlockError:
            tot += tl * 3.0
            continue
        for k in agg:
            agg[k] += sim.probe[k]
        if r.completed_all:
            ok += 1
            tot += r.makespan
        else:
            tot += tl * 3.0
    return tot / len(instances), ok, agg


def report(name, fit, ok, agg, n_ins):
    n = max(1, agg["n"])
    print(f"  {name:<28}{fit:>11.1f}{ok:>4}/{n_ins}"
          f"{agg['n']:>9}{agg['tie']/n*100:>10.1f}%"
          f"{agg['clamp']/n*100:>10.1f}%{agg['all_clamp']/n*100:>11.1f}%"
          f"{agg['n_cand']/n:>9.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", help="GP 树的前缀表达式（gp.to_source 格式）")
    ap.add_argument("--rule", help="对照的手工规则名")
    ap.add_argument("--instances", type=int, default=6)
    ap.add_argument("--mode", default="task", choices=["agent", "task"])
    ap.add_argument("--M", type=int, default=6)
    ap.add_argument("--N", type=int, default=50)
    args = ap.parse_args()

    ins = [gen_instance(M=args.M, N=args.N, abi_var="L", gamma_level="S",
                        rho=1.0, seed=s) for s in range(1, args.instances + 1)]

    print("=" * 104)
    print("打分退化诊断：灾难性策略是否源于「候选同分 → 永远选第一个」")
    print("=" * 104)
    print(f"  实例 {len(ins)} 个 (M={args.M}, N={args.N})，"
          f"决策方式 {'方式二 任务触发' if args.mode == 'task' else '方式一 智能体触发'}")
    print()
    print(f"  {'策略':<28}{'平均makespan':>11}{'完成':>7}"
          f"{'决策点':>9}{'全同分率':>10}{'触界率':>10}{'全触界率':>11}"
          f"{'平均候选':>9}")
    print("  " + "-" * 100)

    if args.src:
        tree = parse_src(args.src)
        pol = gp.make_policy(tree)
        fit, ok, agg = probe(pol, ins, args.mode)
        report("★ 指定 GP 树", fit, ok, agg, len(ins))
    if args.rule:
        fit, ok, agg = probe(POLICIES[args.rule], ins, args.mode)
        report(args.rule, fit, ok, agg, len(ins))
    if not args.src and not args.rule:
        for name, pol in POLICIES.items():
            fit, ok, agg = probe(pol, ins, args.mode)
            report(name, fit, ok, agg, len(ins))

    print()
    print("  判读：'全同分率' 高说明 RCS 在该策略下大量决策点失效（等价于随机选），")
    print("        '触界率' 高说明树存在数值溢出——两者一起高基本可确诊。")


if __name__ == "__main__":
    main()
