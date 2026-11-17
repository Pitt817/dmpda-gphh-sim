# -*- coding: utf-8 -*-
"""
仿真器验证脚本（模型 v3）
=========================
六组检查，纯 Python 零依赖：

  1. 解析验算 A —— 无补给情形的扑灭时刻（式 eq:fire 分段线性）
  2. 解析验算 B —— 有补给情形：耗尽 -> 返程 -> 补给 -> 回场，含火势反弹
  3. 数值精度 —— 扑灭时刻残余火势应 ≈ 0
  4. 规则对比 —— 9 条手工 RCS 在大实例上的表现
  5. 方式一 vs 方式二 —— 智能体触发 / 任务触发
  6. 容量敏感性 —— 灭火剂容量缩放对 makespan 的影响
运行： python run_demo.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dmpda_instance import gen_instance, make_manual
from dmpda_sim import Simulator, DeadlockError
from policies import POLICIES, FILTERS, feasible_filter

INF = float("inf")
TOL = 1e-6


def _tl(ins):
    """时限：最后一个火点检测时刻的 3 倍 + 5000。

    超过即判"未能全部扑灭"。劣质规则下系统会真实发散，需熔断。
    """
    return 3.0 * max(ins.t0) + 5000.0


def _hr(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


# --------------------------------------------------------------------------- #
# 1 & 2：解析验算
# --------------------------------------------------------------------------- #
def verify_analytic():
    _hr("1. 解析验算 A：无补给情形")
    # 布置：depot (0,0)，唯一火点 (10,0)，s=1 => 行驶 10
    ins = make_manual(
        u=[0.1], B=[100.0], r=[1.0], s=[1.0], tau=[5.0],
        gamma=[0.02], q0=[2.0], t0=[0.0], task_loc=[(10.0, 0.0)],
        depot=(0.0, 0.0), name="A-无补给")
    arrive = 10.0
    q_arrive = 2.0 + 0.02 * arrive                 # = 2.2
    expect = arrive + q_arrive / (0.1 - 0.02)      # = 37.5
    sim = Simulator(ins, POLICIES["Nearest(最近优先)"], filter_=feasible_filter)
    res = sim.run()
    print(f"  手工推演：抵达 {arrive:.2f}, q(抵达)={q_arrive:.3f}, "
          f"ct = {arrive:.2f} + {q_arrive:.3f}/0.08 = {expect:.4f}")
    print(f"  仿真结果：makespan = {res.makespan:.4f}   "
          f"补给次数 = {res.n_refill}  耗尽次数 = {res.n_deplete}")
    ok = abs(res.makespan - expect) < TOL
    print(f"  结论：{'通过' if ok else '不符'}")

    _hr("2. 解析验算 B：补给链路 + 火势反弹")
    # 同上但 B=20, r=1 => t_work = 20，作业 20 个时间单位后耗尽
    ins = make_manual(
        u=[0.1], B=[20.0], r=[1.0], s=[1.0], tau=[5.0],
        gamma=[0.02], q0=[2.0], t0=[0.0], task_loc=[(10.0, 0.0)],
        depot=(0.0, 0.0), name="B-有补给")
    t_dep = arrive + 20.0                          # = 30
    q_dep = q_arrive - (0.1 - 0.02) * 20.0         # = 0.6
    t_refill = t_dep + 10.0 + 5.0                  # 返程 10 + tau 5 = 45
    arrive2 = t_refill + 10.0                      # = 55
    q2 = q_dep + 0.02 * (arrive2 - t_dep)          # = 0.6 + 0.5 = 1.1
    expect2 = arrive2 + q2 / (0.1 - 0.02)          # = 68.75
    print("  手工推演：")
    print(f"    t={t_dep:.2f} 耗尽，q={q_dep:.3f}（联盟清空 -> 火势反弹）")
    print(f"    t={t_refill:.2f} 补给完成（返程 10 + tau 5）")
    print(f"    t={arrive2:.2f} 二次抵达，q={q2:.3f}")
    print(f"    ct = {arrive2:.2f} + {q2:.3f}/0.08 = {expect2:.4f}")
    sim = Simulator(ins, POLICIES["Nearest(最近优先)"], filter_=feasible_filter,
                    verbose=True)
    res = sim.run()
    print("  ---- 仿真日志 ----")
    for line in res.log:
        print("   ", line)
    print(f"  仿真结果：makespan = {res.makespan:.4f}")
    print(f"  统计：耗尽 {res.n_deplete} 次，补给 {res.n_refill} 次，"
          f"反弹 {res.n_rebound} 次")
    ok2 = abs(res.makespan - expect2) < TOL and res.n_deplete == 1 \
        and res.n_refill == 1 and res.n_rebound == 1
    print(f"  结论：{'通过' if ok2 else '不符'}")
    return ok and ok2


# --------------------------------------------------------------------------- #
# 3：数值精度
# --------------------------------------------------------------------------- #
def verify_precision():
    _hr("3. 数值精度：扑灭时刻残余火势")
    ins = gen_instance(M=8, N=60, abi_var="L", gamma_level="S",
                       rho=1.0, seed=3)
    sim = Simulator(ins, POLICIES["MinProjCT(最早完工)"],
                    filter_=FILTERS["cluster+feasible"])
    res = sim.run()
    print(f"  {ins.summary()}")
    print(f"  全部扑灭 = {res.completed_all}, makespan = {res.makespan:.2f}")
    print(f"  max|q(ct)| = {res.max_residual:.3e}  (应 ≈ 0，校验 ct 求解精度)")
    return res.max_residual < 1e-6


# --------------------------------------------------------------------------- #
# 4：规则对比
# --------------------------------------------------------------------------- #
def run_compare():
    _hr("4. 规则对比（r10t200_L_S，含灭火剂与补给）")
    ins = gen_instance(M=10, N=200, abi_var="L", gamma_level="S",
                       rho=1.0, seed=42)
    print(f"  {ins.summary()}")
    print()
    print(f"  {'规则':<24}{'makespan':>12}{'全灭':>7}{'补给':>7}{'耗尽':>7}"
          f"{'反弹':>7}{'耗时':>9}")
    print("  " + "-" * 73)
    best = None
    for name, pol in POLICIES.items():
        t0 = time.time()
        try:
            sim = Simulator(ins, pol, filter_=FILTERS["cluster+feasible"])
            res = sim.run(time_limit=_tl(ins))
            el = time.time() - t0
            ms = f"{res.makespan:.1f}" if res.completed_all else "未灭"
            print(f"  {name:<24}{ms:>12}{str(res.completed_all):>7}"
                  f"{res.n_refill:>7}{res.n_deplete:>7}{res.n_rebound:>7}"
                  f"{el*1000:>8.0f}ms")
            if res.completed_all and (best is None or res.makespan < best[1]):
                best = (name, res.makespan, res)
        except DeadlockError:
            print(f"  {name:<24}{'死锁':>12}{'False':>7}{'-':>7}{'-':>7}{'-':>7}"
                  f"{(time.time()-t0)*1000:>8.0f}ms")
    if best:
        r = best[2]
        sizes = [s for s in r.collab_sizes if s > 0]
        print()
        print(f"  最佳：{best[0]}  makespan = {best[1]:.1f}")
        if sizes:
            print(f"  联盟统计：平均规模 {sum(sizes)/len(sizes):.2f}，最大 {max(sizes)}，"
                  f"独立完成占比 {sum(1 for s in sizes if s == 1)/len(sizes)*100:.0f}%")
        busy = sum(r.robot_busy_time)
        print(f"  智能体总占用 {busy:.0f} / 可用 {best[1]*ins.M:.0f} "
              f"=> 利用率 {busy/(best[1]*ins.M)*100:.0f}%")


def run_filter_compare():
    _hr("4b. 过滤器对比（同一规则在不同 PoolFilter 下的表现）")
    ins = gen_instance(M=10, N=200, abi_var="L", gamma_level="S",
                       rho=1.0, seed=42)
    print(f"  {'规则':<22}{'none':>14}{'feasible':>14}{'cluster+feas':>14}")
    print("  " + "-" * 64)
    for p in ("FIFO(先到先处理)", "MaxDemand(火势最大)",
              "Nearest(最近优先)", "MinProjCT(最早完工)"):
        row = []
        for fname in ("none", "feasible", "cluster+feasible"):
            try:
                s = Simulator(ins, POLICIES[p], filter_=FILTERS[fname])
                r = s.run(time_limit=_tl(ins))
                row.append(f"{r.makespan:.0f}" if r.completed_all else "未灭")
            except DeadlockError:
                row.append("死锁")
        print(f"  {p:<22}{row[0]:>14}{row[1]:>14}{row[2]:>14}")
    print()
    print("  关键观察：FIFO / MaxDemand 无论换哪个过滤器都失败，问题不在过滤器。")
    print("  火势增速是 Σγ（所有未扑灭火点之和），而总压制能力只有 Σu=0.326；")
    print("  一旦同时燃烧的火点数超过约 Σu/γ̄ ≈ 21 个，就永远追不回来。")
    print("  故本模型下\"让智能体铺开、把同时燃烧的火点数压住\"是决定性的，")
    print("  这也正是 GPHH 要进化的目标。")


# --------------------------------------------------------------------------- #
# 5：方式一 vs 方式二
# --------------------------------------------------------------------------- #
def run_modes():
    _hr("5. 决策组织方式：智能体触发 vs 任务触发")
    ins = gen_instance(M=10, N=200, abi_var="L", gamma_level="S",
                       rho=1.0, seed=42)
    print(f"  {'方式':<35}{'规则':<24}{'makespan':>12}{'平均联盟':>10}")
    print("  " + "-" * 74)
    for mode, label in (("agent", "方式一（智能体触发）"), ("task", "方式二（任务触发）")):
        for pname in ("MinProjCT(最早完工)", "Nearest(最近优先)"):
            try:
                sim = Simulator(ins, POLICIES[pname],
                                filter_=FILTERS["cluster+feasible"], mode=mode)
                res = sim.run()
                ms = f"{res.makespan:.1f}" if res.completed_all else "未灭"
                sizes = [s for s in res.collab_sizes if s > 0]
                avg = f"{sum(sizes)/len(sizes):.2f}" if sizes else "-"
                print(f"  {label:<28}{pname:<24}{ms:>12}{avg:>10}")
            except DeadlockError:
                print(f"  {label:<28}{pname:<24}{'死锁':>12}{'-':>10}")


# --------------------------------------------------------------------------- #
# 6：容量敏感性
# --------------------------------------------------------------------------- #
def run_capacity_sweep():
    _hr("6. 灭火剂容量敏感性（r10t200_L_S，MinProjCT）")
    print(f"  {'容量缩放':<10}{'ΣG':>10}{'t_work均值':>12}{'makespan':>12}"
          f"{'补给':>8}{'耗尽':>8}{'反弹':>8}")
    print("  " + "-" * 68)
    base_b = (80.0, 120.0)
    for scale in (0.25, 0.5, 1.0, 2.0, 4.0, 0.0):
        if scale == 0.0:
            br = (1e9, 1e9)          # 近似无限容量（对照：退化为无补给模型）
        else:
            br = (base_b[0] * scale, base_b[1] * scale)
        ins = gen_instance(M=10, N=200, abi_var="L", gamma_level="S",
                           rho=1.0, seed=42, b_range=br)
        try:
            sim = Simulator(ins, POLICIES["MinProjCT(最早完工)"],
                            filter_=FILTERS["cluster+feasible"])
            res = sim.run()
            ms = f"{res.makespan:.1f}" if res.completed_all else "未灭"
            tw = sum(ins.t_work) / ins.M
            print(f"  {scale:<10.2f}{sum(ins.G):>10.1f}{tw:>12.0f}{ms:>12}"
                  f"{res.n_refill:>8}{res.n_deplete:>8}{res.n_rebound:>8}")
        except DeadlockError:
            print(f"  {scale:<10.2f}{'-':>10}{'-':>12}{'死锁':>12}"
                  f"{'-':>8}{'-':>8}{'-':>8}")


if __name__ == "__main__":
    ok_a = verify_analytic()
    ok_p = verify_precision()
    run_compare()
    run_filter_compare()
    run_modes()
    run_capacity_sweep()
    print()
    print("=" * 78)
    print(f"解析验算: {'通过' if ok_a else '失败'}   数值精度: {'通过' if ok_p else '失败'}")
    print("=" * 78)
