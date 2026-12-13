#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐位等价验证：优化前后 _sync_all 是否产生完全相同的仿真轨迹。

改前代码在 worktree: BIT_GraduationDesign/codes_baseline/sim
改后代码在当前目录:  BIT_GraduationDesign/codes/sim

对每个 (N, γ, abi, filter, φ/ω, seed) 组合，分别用改前/改后 Simulator
跑同一实例同一策略，逐位比对：
  completed_all / makespan / ct[] / final_q[] / final_coalition[]
  n_events / n_decisions / n_refill / n_deplete / n_rebound / n_redirect
  archive / archive_peak / n_urgent_hits
并断言 _is_live[j] == (detected[j] and not completed[j]) 恒成立。
"""
import sys, os, importlib.util, itertools, time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.normpath(os.path.join(HERE, "..", "..", "codes_baseline", "sim"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def load_stack(prefix, sim_dir):
    """加载一整套仿真模块（instance/sim/policies/gp_core），返回命名空间。"""
    ns = {}
    for mod in ("dmpda_instance", "dmpda_sim", "gp_core", "policies"):
        ns[mod] = load_module(f"{prefix}_{mod}", os.path.join(sim_dir, f"{mod}.py"))
    return ns


def build_policy(ns, src="gap"):
    gp = ns["gp_core"]
    # 用与真实验一致的终端命名空间注入（简化：gap 树只需标准终端）
    return gp.make_policy(gp.parse(src) if hasattr(gp, "parse") else None)


def main():
    new = load_stack("new", HERE)
    old = load_stack("old", BASE)
    print(f"改前模块: {BASE}")
    print(f"改后模块: {HERE}")

    # 用真实 parse_src 构造 gap 树策略（两套 gp_core 各自构造）
    from run_gphh import parse_src
    src = parse_src("gap")
    pol_new = new["gp_core"].make_policy(src)
    pol_old = old["gp_core"].make_policy(src)

    def tl(ins):
        return 3.0 * max(ins.t0) + 5000.0

    def run_one(stack, pol, ins, filt, phi, omega):
        G = stack["gp_core"]
        Sim = stack["dmpda_sim"].Simulator
        Deadlock = stack["dmpda_sim"].DeadlockError
        # 构造 filter：按 phi/omega 构造 cluster+feasible
        if filt == "none":
            f = stack["policies"].FILTERS["none"]
        elif filt == "feasible":
            f = stack["policies"].FILTERS["feasible"]
        else:
            f = stack["policies"].build_filter("cluster+feasible", omega=omega, phi=phi)
        sim = Sim(ins, pol, filter_=f, mode="agent", wait_strategy="stay",
                  paper_fail=True, phi=phi)
        try:
            r = sim.run(time_limit=tl(ins))
            out = dict(
                ok=r.completed_all,
                ms=r.makespan,
                ct=tuple(r.ct),
                fq=tuple(sim.final_q),
                fc=tuple(sim.final_coalition),
                ev=sim.n_events, dec=sim.n_decisions,
                ref=sim.n_refill, dep=sim.n_deplete,
                reb=sim.n_rebound, red=sim.n_redirect,
                arc=tuple(sim.archive), apk=sim.archive_peak,
                urg=sim.n_urgent_hits,
            )
        except Deadlock:
            out = dict(
                ok=False, ms=None,
                ct=tuple(sim.ct), fq=tuple(sim.final_q),
                fc=tuple(sim.final_coalition),
                ev=sim.n_events, dec=sim.n_decisions,
                ref=sim.n_refill, dep=sim.n_deplete,
                reb=sim.n_rebound, red=sim.n_redirect,
                arc=tuple(sim.archive), apk=sim.archive_peak,
                urg=sim.n_urgent_hits,
            )
        return out, sim

    matrix = list(itertools.product(
        (30, 300),            # N
        ("M", "L"),           # gamma_level
        ("S", "L"),           # abi_var
        ("none", "feasible", "cluster+feasible"),  # filter
        ((10, 10), (20, 20)), # phi/omega
        (1, 2, 3),            # 实例种子
    ))
    print(f"验证组合数: {len(matrix)}")

    n_diff = 0
    n_assert = 0
    t0 = time.perf_counter()
    for i, (N, gam, abi, filt, (phi, omega), sd) in enumerate(matrix):
        ins_old = old["dmpda_instance"].gen_instance(
            M=20, N=N, abi_var=abi, gamma_level=gam, rho=1.0, seed=sd)
        ins_new = new["dmpda_instance"].gen_instance(
            M=20, N=N, abi_var=abi, gamma_level=gam, rho=1.0, seed=sd)
        out_old, _ = run_one(old, pol_old, ins_old, filt, phi, omega)
        out_new, sim_new = run_one(new, pol_new, ins_new, filt, phi, omega)
        # 断言 _is_live 恒等式：在结束后对已检测火点校验
        # （completed 全部为 True/False 的末态，live 应恒等于 detected & ~completed）
        assert all(sim_new._is_live[j] == (sim_new.detected[j] and not sim_new.completed[j])
                   for j in range(N)), f"_is_live 不一致 N={N} sd={sd}"
        n_assert += 1
        if out_old != out_new:
            n_diff += 1
            print(f"  DIFF #{i}: N={N} γ={gam} abi={abi} f={filt} φ/ω={phi}/{omega} sd={sd}")
            for k in out_old:
                if out_old[k] != out_new[k]:
                    print(f"    {k}: old={out_old[k]} new={out_new[k]}")
    print(f"\n完成 {len(matrix)} 组合，断言通过 {n_assert}，逐位差异 {n_diff}")
    print(f"耗时 {time.perf_counter()-t0:.1f}s")
    print("PASS" if n_diff == 0 else "FAIL")


if __name__ == "__main__":
    main()
