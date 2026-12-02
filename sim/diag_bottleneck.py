# -*- coding: utf-8 -*-
"""严谨论证 agent_r 增益瓶颈的可证伪检验（只读诊断，不改核心代码）。

三个竞争假设 -> 可观测判据：
  H2 候选集约束      : 每次 _try_redirect 的 |targets| / |未完成| 很小，且全场最优常不在候选集
  H4 窗口错配        : 改派集中在早期，makespan 由末段收尾任务决定；被改派火点≠收尾火点
  H5 gain 与收益脱节 : 改派时的 GP gain 与该火点后续真实提前量无单调关系
"""
import sys, os, json, re
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gp_core as gp
from dmpda_sim import Simulator, WORK, TRAVEL
from run_gphh import parse_src
from analyze_rebase import build_test, finite_tl

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".workbuddy", "artifacts")
DUMP = "champ_dump_L20_avS_agent_r_lose1_gapsym1.json"


class TracedSim(Simulator):
    """在不改核心的前提下 hook _try_redirect，抓取判定时刻的真实状态。"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.t_calls = []      # (t, n_targets, n_uncompleted, n_busy)
        self.t_cand = []       # (t, k, cand_best, global_best, global_j, j_in_cand, j_old)

    def _try_redirect(self, t, heap):
        targets = [j for j in self.new_tasks_since_decision
                   if self.detected[j] and not self.completed[j]]
        uncomp = [j for j in range(self.N)
                  if self.detected[j] and not self.completed[j]]
        busy = [k for k in range(self.M)
                if self.rob_state[k] in (WORK, TRAVEL)]
        if targets and self.policy is not None and busy:
            self.t_calls.append((t, len(targets), len(uncomp), len(busy)))
            for k in busy:
                j_old = self.rob_task[k]
                if j_old < 0 or self.completed[j_old]:
                    continue
                cb = max(self.policy(self, k, j, t) for j in targets)
                gj = max(uncomp, key=lambda j: self.policy(self, k, j, t))
                gb = self.policy(self, k, gj, t)
                self.t_cand.append((t, k, cb, gb, gj, gj in targets, j_old))
        super()._try_redirect(t, heap)


def trace(ins, pol, lf):
    sim = TracedSim(ins, pol, filter_=None, mode="agent_r", wait_strategy="stay",
                    realloc_on_deplete=True, lose_filter=bool(lf), verbose=True)
    res = sim.run(time_limit=finite_tl(ins))
    done, redir = [], []
    for ln in res.log:
        m = re.search(r"扑灭 T(\d+) \(联盟规模 (\d+), ct=([\d.]+)\)", ln)
        if m:
            done.append((float(m.group(3)), int(m.group(1)), int(m.group(2))))
            continue
        m = re.search(r"t=\s*([\d.]+) 受控改派 r(\d+): T(\d+) -> T(\d+) \(收益 ([\d.]+)\)", ln)
        if m:
            redir.append((float(m.group(1)), int(m.group(2)), int(m.group(3)),
                          int(m.group(4)), float(m.group(5))))
    return res, sorted(done), redir, sim


def main():
    d = json.load(open(os.path.join(ART, DUMP), encoding="utf-8"))
    gp.GAP_SYM = int(d["meta"].get("gap_sym", 0))
    test = build_test(d["meta"])
    rows = []
    for s, r in enumerate(d["runs"]):
        pol = gp.make_policy(parse_src(r["train_best_src"]))
        for i, ins in enumerate(test):
            res, done, redir, sim = trace(ins, pol, d["meta"].get("lose_filter", 1))
            rows.append(dict(seed=s, inst=i, ms=round(res.makespan, 2),
                             rd=res.n_redirect, rb=res.n_rebound,
                             done=res.completed_all,
                             done_seq=[dict(t=round(t, 1), j=j, c=c) for t, j, c in done],
                             redir=[dict(t=round(t, 1), k=k, a=a, b=b, g=round(g, 3))
                                    for t, k, a, b, g in redir],
                             calls=[dict(t=round(t, 1), nt=nt, nu=nu, nb=nb)
                                    for t, nt, nu, nb in sim.t_calls],
                             cand=[dict(t=round(t, 1), k=k, cb=round(cb, 2),
                                        gb=round(gb, 2), gj=gj, inCand=ic, jOld=jo)
                                   for t, k, cb, gb, gj, ic, jo in sim.t_cand]))
    json.dump(rows, open(os.path.join(ART, "bottleneck_trace.json"), "w", encoding="utf-8"),
              ensure_ascii=False)

    # ---- H2 候选集宽度 ----
    calls = [c for r in rows for c in r["calls"]]
    if calls:
        nt = [c["nt"] for c in calls]
        nu = [c["nu"] for c in calls]
        print("=== H2 候选集约束 ===")
        print("判定触发 %d 次: |targets| 均值 %.2f 中位 %d 范围[%d,%d] |未完成| 均值 %.2f 覆盖率 %.1f%%" % (
            len(calls), sum(nt)/len(nt), sorted(nt)[len(nt)//2], min(nt), max(nt),
            sum(nu)/len(nu), 100*sum(nt)/sum(nu)))
        cands = [c for r in rows for c in r["cand"]]
        if cands:
            inc = sum(1 for c in cands if c["inCand"])
            print("全场最优在候选集内: %d/%d = %.1f%%; 分差(gb-cb)均值 %.2f" % (
                inc, len(cands), 100*inc/len(cands),
                sum(c["gb"]-c["cb"] for c in cands)/len(cands)))
    else:
        print("=== H2: 无判定触发 ===")

    # ---- H4 窗口错配 ----
    print("\n=== H4 窗口错配 ===")
    last_red, gaps, hit = [], [], 0
    for r in rows:
        if not r["done"]:
            continue
        t_last_mis = max((x["t"] for x in r["redir"]), default=0.0)
        t_finish = max(x["t"] for x in r["done_seq"])
        j_finish = max(r["done_seq"], key=lambda x: x["t"])["j"]
        touched = set(x["a"] for x in r["redir"]) | set(x["b"] for x in r["redir"])
        if j_finish in touched:
            hit += 1
        if r["redir"]:
            last_red.append(t_last_mis)
            gaps.append(t_finish - t_last_mis)
    print("有改派实例 %d/%d; 末次改派时刻均值 %.1f; makespan 均值 %.1f; 差 %.1f" % (
        len(last_red), len(rows), sum(last_red)/len(last_red),
        sum(r["ms"] for r in rows if r["redir"])/len(last_red),
        sum(gaps)/len(gaps)))
    print("收尾火点曾被改派触及: %d/%d = %.1f%%" % (hit, len(rows), 100*hit/len(rows)))
    allt = [x["t"] for r in rows for x in r["redir"]]
    if allt:
        bins = Counter("0-100" if t < 100 else "100-300" if t < 300 else
                       "300-600" if t < 600 else "600-1000" if t < 1000 else ">1000"
                       for t in allt)
        print("改派时刻分布:", dict(bins))

    # ---- H5 gain 与真实收益 ----
    print("\n=== H5 gain 尺度 ===")
    gs = [x["g"] for r in rows for x in r["redir"]]
    if gs:
        ss = sorted(gs)
        print("改派 %d 次: gain 中位 %.2f p10 %.2f p90 %.2f max %.2f; <1 占 %.1f%%" % (
            len(gs), ss[len(ss)//2], ss[int(len(ss)*.1)], ss[int(len(ss)*.9)], ss[-1],
            100*sum(1 for g in gs if g < 1)/len(gs)))
    gp.GAP_SYM = 0
    print("\n已保存 bottleneck_trace.json")


if __name__ == "__main__":
    main()
