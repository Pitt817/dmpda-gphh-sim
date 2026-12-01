# -*- coding: utf-8 -*-
"""对角线口径：agent 树@agent vs r_lose1 树@r_lose1，逐实例决策轨迹对比（只读）"""
import sys, os, json, re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dmpda_sim import Simulator
import gp_core as gp
from run_gphh import parse_src
from analyze_rebase import build_test, finite_tl

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".workbuddy", "artifacts")
DUMPS = {
    "agent":   "champ_dump_L20_avS_agent.json",
    "r_lose1": "champ_dump_L20_avS_agent_r_lose1.json",
}


def load():
    out = {}
    for name, fn in DUMPS.items():
        d = json.load(open(os.path.join(ART, fn), encoding="utf-8"))
        out[name] = dict(
            meta=d["meta"],
            trees=[gp.make_policy(parse_src(r["train_best_src"])) for r in d["runs"]],
        )
    return out


def trace(ins, pol, mode, lf):
    sim = Simulator(ins, pol, filter_=None, mode=mode, wait_strategy="stay",
                    realloc_on_deplete=True, lose_filter=bool(lf), verbose=True)
    res = sim.run(time_limit=finite_tl(ins))
    done, redir, reb = [], [], []
    for ln in res.log:
        m = re.search(r"扑灭 T(\d+) \(联盟规模 (\d+), ct=([\d.]+)\)", ln)
        if m:
            done.append((float(m.group(3)), int(m.group(1)), int(m.group(2))))
            continue
        m = re.search(r"受控改派 r(\d+): T(\d+) -> T(\d+) \(收益 ([\d.]+)\)", ln)
        if m:
            redir.append((float(re.search(r"t=\s*([\d.]+)", ln).group(1)),
                          int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))))
            continue
        if "反弹 T" in ln:
            reb.append(float(re.search(r"t=\s*([\d.]+)", ln).group(1)))
    return res, sorted(done), redir, reb


def main():
    data = load()
    test = build_test(data["agent"]["meta"])
    # (实例, 树seed) —— 对角线口径，同一实例上各方案用各自的树
    cases = [(6, 0, "几乎打平：改派 10 次"), (3, 0, "r 大赢：只改派 2 次"),
             (7, 0, "无分歧：两边都几乎不改派"), (2, 0, "r 小输"),
             (2, 2, "r 大输：改派 69 次"), (0, 1, "agent 大赢：r 改派 31 次")]
    for i, seed, tag in cases:
        ins = test[i]
        print(f"\n{'='*72}\n### 实例 T{i} seed{seed}  [{tag}]")
        for name, (mode, lf) in (("agent", ("agent", 0)), ("r_lose1", ("agent_r", 1))):
            pol = data[name]["trees"][seed]
            res, done, redir, reb = trace(ins, pol, mode, lf)
            dstr = " ".join(f"T{j}:{t:.0f}(|C|{c})" for t, j, c in done)
            rstr = " ".join(f"t={t:.0f} r{k}:T{a}->T{b}(g{g:.1f})"
                            for t, k, a, b, g in redir)
            print(f"\n[{name:8s}] ms={res.makespan:.0f} done={res.completed_all} "
                  f"rd={res.n_redirect} rb={res.n_rebound}")
            print(f"   扑灭序: {dstr}")
            if rstr:
                print(f"   改派:   {rstr}")
            if reb:
                print(f"   反弹时刻: {[round(x) for x in reb]}")


if __name__ == "__main__":
    main()
