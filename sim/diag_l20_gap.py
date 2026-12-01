# -*- coding: utf-8 -*-
"""逐实例事件级诊断：L20 avS 三方案在哪些环节拉开差距（只读分析，不改核心代码）

注意：本脚本的"同树换机制"交叉表 ONLY 用于诊断规则-机制配套性，
不能用于比较机制优劣——树是在特定机制下进化出来的，换机制测的是错配。
机制优劣必须用对角线（各自树在各自机制）比较。
"""
import sys, os, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dmpda_sim import Simulator, DeadlockError
import gp_core as gp
from run_gphh import parse_src
from analyze_rebase import build_test, finite_tl

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".workbuddy", "artifacts")
DUMPS = {
    "agent":   ("champ_dump_L20_avS_agent.json",         "agent",   0),
    "r_lose1": ("champ_dump_L20_avS_agent_r_lose1.json", "agent_r", 1),
    "r_lose0": ("champ_dump_L20_avS_agent_r_lose0.json", "agent_r", 0),
}


def load():
    trees, metas = {}, {}
    for name, (fn, _, _) in DUMPS.items():
        d = json.load(open(os.path.join(ART, fn), encoding="utf-8"))
        metas[name] = d["meta"]
        trees[name] = [gp.make_policy(parse_src(r["train_best_src"])) for r in d["runs"]]
    return trees, metas


def run_one(pol, ins, mode, lf, verbose=False):
    tl = finite_tl(ins)
    sim = Simulator(ins, pol, filter_=None, mode=mode, wait_strategy="stay",
                    realloc_on_deplete=True, lose_filter=bool(lf), verbose=verbose)
    res = sim.run(time_limit=tl)
    ms = res.makespan if res.completed_all else tl * 3.0
    return ms, res, sim


def keypath(log):
    tags = ("受控改派", "反弹", "扑灭 T", "耗尽")
    return [ln.strip() for ln in log if any(t in ln for t in tags)]


def main():
    trees, metas = load()
    test = build_test(metas["agent"])
    print(f"test={len(test)} M={test[0].M} N={test[0].N} tl={finite_tl(test[0]):.0f}")

    rows = []
    for tname in DUMPS:
        for si, pol in enumerate(trees[tname]):
            for mname, (_, mmode, mlf) in DUMPS.items():
                per = []
                for ii, ins in enumerate(test):
                    ms, res, _ = run_one(pol, ins, mmode, mlf)
                    per.append(dict(i=ii, ms=round(ms, 1), done=res.completed_all,
                                    rd=res.n_redirect, rb=res.n_rebound))
                rows.append(dict(tree=tname, seed=si, mech=mname, per=per))
    json.dump(rows, open(os.path.join(ART, "diag_l20_gap_matrix.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n=== 对角线：各自树在各自机制（逐实例 ms / rd / rb）===")
    for tname in DUMPS:
        r = next(x for x in rows if x["tree"] == tname and x["mech"] == tname)
        cells = " ".join(f"{p['i']}:{p['ms']:.0f}{'Y' if p['done'] else 'N'}/r{p['rd']}b{p['rb']}"
                         for p in r["per"])
        print(f"[{tname:8s}] {cells}")

    print("\n=== 同树换机制：agent 树 seed0 在三种机制 ===")
    for mname, (_, mmode, mlf) in DUMPS.items():
        r = next(x for x in rows if x["tree"] == "agent" and x["seed"] == 0 and x["mech"] == mname)
        cells = " ".join(f"{p['i']}:{p['ms']:.0f}{'Y' if p['done'] else 'N'}/r{p['rd']}b{p['rb']}"
                         for p in r["per"])
        print(f"[@{mname:8s}] {cells}")

    # 找 agent 树 seed0：agent 机制 vs r_lose1 机制差异最大的实例
    a = next(x for x in rows if x["tree"] == "agent" and x["seed"] == 0 and x["mech"] == "agent")["per"]
    b = next(x for x in rows if x["tree"] == "agent" and x["seed"] == 0 and x["mech"] == "r_lose1")["per"]
    diffs = sorted(range(len(a)), key=lambda i: abs(b[i]["ms"] - a[i]["ms"]), reverse=True)
    print("\n=== 差异最大的实例（agent树 seed0: agent vs r_lose1）===")
    for i in diffs[:4]:
        print(f"  T{i}: agent={a[i]['ms']:.0f}(done={a[i]['done']}) "
              f"r_lose1={b[i]['ms']:.0f}(done={b[i]['done']},rd={b[i]['rd']},rb={b[i]['rb']}) "
              f"Δ={b[i]['ms']-a[i]['ms']:+.0f}")

    # 对差异最大的 2 个实例输出事件轨迹
    pol_agent = trees["agent"][0]
    for i in diffs[:2]:
        ins = test[i]
        print(f"\n######## 实例 T{i} 事件轨迹 ########")
        for mname, (_, mmode, mlf) in DUMPS.items():
            pol = trees[mname][0] if mname != "agent" else pol_agent
            ms, res, _ = run_one(pol, ins, mmode, mlf, verbose=True)
            print(f"\n--- 树={mname} 机制=@{mname}  ms={ms:.0f} done={res.completed_all} "
                  f"rd={res.n_redirect} rb={res.n_rebound} ---")
            for ln in keypath(res.log)[:40]:
                print("   ", ln)


if __name__ == "__main__":
    main()
