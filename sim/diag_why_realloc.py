# -*- coding: utf-8 -*-
"""
诊断：为什么全量重分配（mode A/B）劣于旧 agent 机制（只读，不改核心代码）

Part 1  交叉评估矩阵：同一棵已进化树分别放进 agent / A / B 三种机制，
        隔离「学到的规则」与「决策机制」的贡献。
Part 2  抽一个实例逐触发追踪 mode A：T_un、K、优先级、改派、反弹。
Part 3  同实例旧 agent 的 verbose 决策日志，对照触发频率。
"""
import sys, os, json, random, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dmpda_instance import gen_instance
from dmpda_sim import (Simulator, DeadlockError, IDLE, TRAVEL, WORK,
                       BACK, FILLING)
from policies import FILTERS
import gp_core as gp
from run_gphh import parse_src

ART = os.path.join(HERE, "..", ".workbuddy", "artifacts")
FILT = FILTERS["feasible"]


def finite_tl(ins):
    return 3.0 * max(ins.t0) + 5000.0


def testset():
    pool = [gen_instance(M=6, N=50, abi_var="L", gamma_level="S",
                         rho=1.0, seed=s) for s in range(1, 73)]
    idx = list(range(72))
    random.Random(0).shuffle(idx)
    return [pool[i] for i in idx[48:72]]


def load_policy(fn, seed=2):
    d = json.load(open(os.path.join(ART, fn), encoding="utf-8"))
    r = next(x for x in d["runs"] if x["seed"] == seed)
    return gp.make_policy(parse_src(r["train_best_src"]))


def evaluate(ins, pol, mode):
    tl = finite_tl(ins)
    try:
        s = Simulator(ins, pol, filter_=FILT, mode=mode,
                      wait_strategy="stay", realloc_on_deplete=True)
        r = s.run(time_limit=tl)
        val = r.makespan if r.completed_all else 3.0 * tl
        return dict(val=val, ok=r.completed_all, events=r.n_events,
                    realloc=r.n_realloc, rebound=r.n_rebound,
                    deplete=r.n_deplete, refill=r.n_refill,
                    busy=sum(r.robot_busy_time), work=sum(r.robot_work_time))
    except DeadlockError:
        return dict(val=3.0 * tl, ok=False, events=0, realloc=0,
                    rebound=0, deplete=0, refill=0, busy=0.0, work=0.0)


class TraceSim(Simulator):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.trace = []
        self._trig = None

    def _next_event_realloc(self, heap):
        self._trig = super()._next_event_realloc(heap)
        return self._trig

    def _reallocate(self, t, heap):
        T = self.T_un()
        K = [k for k in range(self.M)
             if self.rob_state[k] not in (BACK, FILLING)]
        old = {k: (self.rob_target[k] if self.rob_state[k] == TRAVEL else
                   self.rob_task[k] if self.rob_state[k] == WORK else -1)
               for k in K}
        sc = self._compute_scores(T, K, t) if (T and K) else {}
        prio = sorted(T, key=lambda j: (-max(sc[(k, j)] for k in K), j))[:3] if sc else []
        tops = [(j, max(sc[(k, j)] for k in K), self.ins.gamma[j],
                 self._coalition_power(j)) for j in prio]
        nb0 = self.n_rebound
        super()._reallocate(t, heap)
        new = {k: (self.rob_target[k] if self.rob_state[k] == TRAVEL else
                   self.rob_task[k] if self.rob_state[k] == WORK else -1)
               for k in K}
        chg = []
        for k in K:
            if new[k] >= 0 and new[k] != old[k]:
                chg.append("r%d:T%d→T%d" % (k, old[k], new[k]))
            elif new[k] < 0 <= old[k]:
                chg.append("r%d:T%d→空闲" % (k, old[k]))
        self.trace.append(dict(t=t, trig=self._trig, nT=len(T), nK=len(K),
                               tops=tops, chg=chg,
                               rebound=self.n_rebound - nb0))
        return


def fmt_tops(tops):
    return "; ".join("T%d 分%.2f γ%.2f U%.2f" % x for x in tops)


def main():
    T = testset()
    trees = {
        "rebase-agent seed2": load_policy("champ_dump_rebase_agent.json"),
        "A seed2": load_policy("champ_dump_A.json"),
        "B seed2": load_policy("champ_dump_B.json"),
    }
    print("=" * 94)
    print("Part 1  同一棵进化树 × 三种决策机制（24 个测试实例，统一有限口径）")
    print("=" * 94)
    print("%-20s %-6s %9s %7s %8s %8s %8s %8s %8s" %
          ("树", "机制", "均值", "完成", "events", "realloc", "rebound",
           "deplete", "work"))
    detail = {}
    for tn, pol in trees.items():
        for mode in ("agent", "A", "B"):
            rs = [evaluate(ins, pol, mode) for ins in T]
            detail[(tn, mode)] = rs
            print("%-20s %-6s %9.1f %5.1f/24 %8.0f %8.1f %8.1f %8.1f %8.0f" %
                  (tn, mode, st.mean(r["val"] for r in rs),
                   st.mean(r["ok"] for r in rs),
                   st.mean(r["events"] for r in rs),
                   st.mean(r["realloc"] for r in rs),
                   st.mean(r["rebound"] for r in rs),
                   st.mean(r["deplete"] for r in rs),
                   st.mean(r["work"] for r in rs)))
        print()

    print("=" * 94)
    print("Part 2  抽取实例逐触发追踪（A seed2 的树，mode A）")
    print("=" * 94)
    a_pol = trees["A seed2"]
    cand = []
    for i, ins in enumerate(T):
        r = detail[("A seed2", "A")][i]
        if r["ok"] and 3 <= r["realloc"] <= 14:
            cand.append((i, r["realloc"], r["val"]))
    if not cand:
        cand = [(i, r["realloc"], r["val"]) for i, r in
                enumerate(detail[("A seed2", "A")]) if r["ok"]]
    idx = sorted(cand, key=lambda x: (x[1], x[2]))[len(cand) // 2][0]
    ins = T[idx]
    print("测试池序号 %d（seed %d），M=%d N=%d，max(t0)=%.1f" %
          (idx, ins.seed if hasattr(ins, "seed") else -1,
           ins.M, ins.N, max(ins.t0)))
    s = TraceSim(ins, a_pol, filter_=FILT, mode="A",
                 wait_strategy="stay", realloc_on_deplete=True)
    r = s.run(time_limit=finite_tl(ins))
    print("结果：完成=%s makespan=%.1f realloc=%d events=%d rebound=%d" %
          (r.completed_all,
           r.makespan if r.completed_all else 3.0 * finite_tl(ins),
           r.n_realloc, r.n_events, r.n_rebound))
    lim = 14
    for rec in s.trace[:lim]:
        print("t=%8.2f 触发=%-9s T_un=%2d 可用=%d/6" %
              (rec["t"], str(rec["trig"]), rec["nT"], rec["nK"]))
        if rec["tops"]:
            print("   优先级 top3: " + fmt_tops(rec["tops"]))
        print("   改派/释放: %s%s" %
              (", ".join(rec["chg"]) if rec["chg"] else "无",
               "   [反弹+%d]" % rec["rebound"] if rec["rebound"] else ""))
    if len(s.trace) > lim:
        print("   ... 后续 %d 次重分配省略" % (len(s.trace) - lim))

    print()
    print("=" * 94)
    print("Part 3  同实例旧 agent 机制（verbose 决策日志，同一棵树）")
    print("=" * 94)
    s2 = Simulator(ins, a_pol, filter_=FILT, mode="agent",
                   wait_strategy="stay", verbose=True)
    r2 = s2.run(time_limit=finite_tl(ins))
    print("结果：完成=%s makespan=%.1f events=%d rebound=%d" %
          (r2.completed_all,
           r2.makespan if r2.completed_all else 3.0 * finite_tl(ins),
           r2.n_events, r2.n_rebound))
    for line in r2.log[:22]:
        print(line)
    if len(r2.log) > 22:
        print("   ... 后续 %d 条省略" % (len(r2.log) - 22))


if __name__ == "__main__":
    main()
