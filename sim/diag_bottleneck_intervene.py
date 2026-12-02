# -*- coding: utf-8 -*-
"""H2 因果干预：候选集从 new_tasks 放宽到全域，保留 lose 闸门+收益门槛。
只读诊断：仅在本脚本内 monkey-patch targets，不改核心代码文件。

判据：
  若放宽候选集而 lose=1 仍显著提升 -> H2 是瓶颈（约束太紧）
  若放宽后反弹爆炸/性能恶化        -> H2 是必要护栏（不是可移除瓶颈）
"""
import sys, os, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gp_core as gp
from dmpda_sim import Simulator, WORK, TRAVEL
from run_gphh import parse_src
from analyze_rebase import build_test, finite_tl

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".workbuddy", "artifacts")
DUMP = "champ_dump_L20_avS_agent_r_lose1_gapsym1.json"


def make_variant(base, mode):
    """返回打了补丁的 _try_redirect：mode=new(现状)/all(全域)/all_nolose(全域无闸门)"""
    def patched(self, t, heap):
        if mode == "new":
            return base(self, t, heap)
        # 全域候选：所有已检测未完成火点，排除当前目标
        targets = [j for j in range(self.N)
                   if self.detected[j] and not self.completed[j]]
        self.new_tasks_since_decision.clear()
        if not targets or self.policy is None:
            return
        busy = [k for k in range(self.M) if self.rob_state[k] in (WORK, TRAVEL)]
        for j_new in targets:
            for k in list(busy):
                st = self.rob_state[k]
                if st not in (WORK, TRAVEL):
                    continue
                j_old = self.rob_task[k]
                if j_old < 0 or self.completed[j_old] or j_new == j_old:
                    continue
                # 全域版必须加硬性去重护栏，否则同一 k 会在多轮 targets 里反复换
                lose = (self.projected_power(j_old) - self.ins.u[k]
                        <= self.ins.gamma[j_old] + 1e-9)
                if mode == "all" and lose:
                    continue
                gain = (self.policy(self, k, j_new, t)
                        - self.policy(self, k, j_old, t))
                if not (gain > 0.0):
                    continue
                prev_U = self._coalition_power(j_old)
                if st == WORK:
                    self.coalition[j_old].discard(k)
                else:
                    self._clear_target(k)
                self._redispatch(k, j_new, t, heap)
                self.n_redirect += 1
                busy.remove(k)
                self._refresh_task_events(j_old, t, heap, prev_U=prev_U)
    return patched


def run(ins, pol, lf, mode):
    base = Simulator._try_redirect
    Simulator._try_redirect = make_variant(base, mode)
    try:
        sim = Simulator(ins, pol, filter_=None, mode="agent_r", wait_strategy="stay",
                        realloc_on_deplete=True, lose_filter=bool(lf), verbose=False)
        return sim.run(time_limit=finite_tl(ins))
    finally:
        Simulator._try_redirect = base


def main():
    d = json.load(open(os.path.join(ART, DUMP), encoding="utf-8"))
    gp.GAP_SYM = int(d["meta"].get("gap_sym", 0))
    test = build_test(d["meta"])
    out = {}
    for mode in ("new", "all", "all_nolose"):
        rows = []
        for s, r in enumerate(d["runs"]):
            pol = gp.make_policy(parse_src(r["train_best_src"]))
            for i, ins in enumerate(test):
                res = run(ins, pol, d["meta"].get("lose_filter", 1), mode)
                rows.append(dict(seed=s, inst=i, ms=round(res.makespan, 2),
                                 rd=res.n_redirect, rb=res.n_rebound, done=res.completed_all))
        out[mode] = rows
        print("%-12s ms=%8.2f rd=%6.1f rb=%6.1f done=%d/24" % (
            mode, sum(x["ms"] for x in rows) / 24,
            sum(x["rd"] for x in rows) / 24,
            sum(x["rb"] for x in rows) / 24,
            sum(x["done"] for x in rows)))
    json.dump(out, open(os.path.join(ART, "bottleneck_intervene.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    gp.GAP_SYM = 0
    print("saved bottleneck_intervene.json")


if __name__ == "__main__":
    main()
