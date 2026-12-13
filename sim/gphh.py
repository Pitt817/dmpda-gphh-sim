# -*- coding: utf-8 -*-
"""
GPHH：遗传编程超启发式，进化反应式协同策略（RCS）
=================================================
优化目标（v3 式 eq:obj）：

    min_{h∈H}  E_{ξ∼Ξ}[ C(h, ξ) ],   C(h,ξ) = max_j ct_j

即用一组**训练实例**上的平均 makespan 作为 GP 个体的适应度，
再用另一组**测试实例**检验泛化性。GP 树的位置就是 RCS（打分函数），
仿真主循环完全不动——这正是 GPHH 相对"直接进化调度方案"的优势。

用法见 run_gphh.py。
"""

import random
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from dmpda_sim import Simulator, DeadlockError
from policies import FILTERS, feasible_filter
import gp_core as gp


@dataclass
class GPHHConfig:
    pop_size: int = 200
    generations: int = 50
    tournament: int = 5
    cx_rate: float = 0.80          # 交叉率
    mut_rate: float = 0.15         # 变异率
    elite: int = 2                 # 精英保留数
    init_min_depth: int = 2
    init_max_depth: int = 5
    max_depth: int = 8             # 膨胀控制：树深上限
    max_size: int = 60             # 膨胀控制：节点数上限
    parsimony: float = 0.0         # 简约压力：选择适应度 += parsimony * 节点数
    champ_top: int = 0             # 冠军候选数上限（按训练集适应度预筛，0=不限）
    mode: str = "agent"            # "agent" 方式一 / "task" 方式二 /
                                   # "A"/"B" 联盟重构 / "agent_r" 受控改派
    wait_strategy: str = "stay"
    seed: int = 0
    realloc_on_deplete: int = 1    # Q4 消融：DEPLETE 撤离是否触发重分配
    # ---- 双树协同进化（2026-11-29 方案，仅 mode A）----
    arch: str = "single"           # "single" 单树 / "dual" 双树 CCGA / "cogp" CoGP
    pop_task: int = 100            # 双树：树 P（任务优先级）子群规模
    pop_assign: int = 100          # 双树：树 A（联盟分配）子群规模
    # ---- CoGP（Yu 2025）：父本选择算子 ----
    # "tournament" 沿用既有锦标赛；"lexicase" 按随机排列的逐实例表现过滤。
    # 论文用 Lexicase，这里做成开关以便与之前的双树结果做受控对比。
    selection: str = "tournament"
    # agent_r 的 lose 硬过滤开关：True=模板禁令（历史语义），
    # False=交给 GP 的 lose 终端 + gain>0。由 CLI --lose-filter 控制。
    lose_filter: bool = True
    # 论文 Algorithm 3 紧急任务过滤器的 archive 上限 φ。默认 10 = 历史行为；
    # 对齐论文时设 20。判断阈值读 Simulator.phi，与 archive 上限同源。
    filter_phi: int = 10


@dataclass
class GPHHResult:
    best_tree: tuple
    best_fitness: float
    test_fitness: Optional[float] = None
    history: List[dict] = field(default_factory=list)
    n_eval: int = 0
    elapsed: float = 0.0
    val_fitness: Optional[float] = None   # 冠军在验证集上的表现
    n_champ_cand: int = 0                 # 参与冠军选择的候选数
    train_best: Optional[float] = None    # 纯训练集最优（未做冠军选择时）
    train_best_tree: Optional[tuple] = None  # 纯训练集最优个体（对照用）
    champ_pool: List[tuple] = field(default_factory=list)  # 冠军候选池
    n_cand_all: int = 0                       # 训练集预筛前的候选总数


class GPHH:
    def __init__(self, train: list, test: Optional[list] = None,
                 val: Optional[list] = None,
                 filter_: Optional[Callable] = None, cfg: GPHHConfig = None):
        self.train = train
        self.test = test
        self.val = val              # 验证集：不参与进化选择，仅用于挑冠军
        self.filter_ = filter_ if filter_ is not None else feasible_filter
        self.cfg = cfg or GPHHConfig()
        self.rng = random.Random(self.cfg.seed)
        self.n_eval = 0
        self._cache = {}
        self._vec_cache = {}     # 逐实例适应度向量（Lexicase 用），键同 _cache

    # ------------------------------------------------------------------ #
    # 适应度
    # ------------------------------------------------------------------ #
    def _time_limit(self, ins) -> float:
        return 3.0 * max(ins.t0) + 5000.0

    def evaluate(self, tree: tuple, instances=None) -> float:
        """平均 makespan；未全部扑灭或死锁时给重罚。"""
        # 缓存键必须带上实例集，否则训练集与测试集会互相串用结果
        instances = instances if instances is not None else self.train
        key = (tree, tuple(id(x) for x in instances))
        if key in self._cache:
            return self._cache[key]
        total = 0.0
        for ins in instances:
            tl = self._time_limit(ins)
            policy = gp.make_policy(tree)
            try:
                sim = Simulator(ins, policy, filter_=self.filter_,
                                mode=self.cfg.mode,
                                wait_strategy=self.cfg.wait_strategy,
                                phi=self.cfg.filter_phi,
                                realloc_on_deplete=bool(self.cfg.realloc_on_deplete),
                                lose_filter=bool(self.cfg.lose_filter))
                res = sim.run(time_limit=tl)
            except DeadlockError:
                total += tl * 3.0
                continue
            total += res.makespan if res.completed_all else tl * 3.0
        fit = total / len(instances)
        self.n_eval += 1
        self._cache[key] = fit
        return fit

    # ------------------------------------------------------------------ #
    # 双树协同进化（2026-11-29 方案，仅 mode A）
    # ------------------------------------------------------------------ #
    def evaluate_pair(self, ptree: tuple, atree: tuple, instances=None) -> float:
        """双树协作适应度：树对 (h_P, h_A) 在实例集上的平均 makespan。

        口径与 evaluate 完全一致（同一 _time_limit、同一未完成惩罚），
        缓存键为树对，与单树缓存互不串用。
        """
        instances = instances if instances is not None else self.train
        key = (ptree, atree, tuple(id(x) for x in instances))
        if key in self._cache:
            return self._cache[key]
        polP = gp.make_policy(ptree, scope="task")
        polA = gp.make_policy(atree, scope="pair")
        total = 0.0
        for ins in instances:
            tl = self._time_limit(ins)
            try:
                # TODO(P0, 2026-12-01 暂缓)：dual 路径漏传 arch="dual"，
                # Simulator 按 arch="single" 把 tuple policy 当单树，
                # _compute_scores 会抛 TypeError。修法：传入 arch="dual"。
                # 用户决定先不动 dual/cogp，只影响这两条架构。
                sim = Simulator(ins, (polP, polA), filter_=self.filter_,
                                mode="A", wait_strategy=self.cfg.wait_strategy,
                                phi=self.cfg.filter_phi,
                                realloc_on_deplete=bool(self.cfg.realloc_on_deplete),
                                lose_filter=bool(self.cfg.lose_filter))
                res = sim.run(time_limit=tl)
            except DeadlockError:
                total += tl * 3.0
                continue
            total += res.makespan if res.completed_all else tl * 3.0
        fit = total / len(instances)
        self.n_eval += 1
        self._cache[key] = fit
        return fit

    def _case_values(self, sim_run) -> float:
        return sim_run.makespan if sim_run.completed_all else float("inf")

    def evaluate_pair_vec(self, ptree: tuple, atree: tuple,
                          instances=None, arch: str = "cogp") -> List[float]:
        """逐实例适应度向量；CoGP 的 Lexicase 按此向量选父本。

        与 evaluate_pair 共用 n_eval 计数（同一次评估只算一次），
        但分值口径一致（同一 _time_limit、同一未完成惩罚），缓存独立。
        """
        instances = instances if instances is not None else self.train
        key = (ptree, atree, tuple(id(x) for x in instances), arch)
        if key in self._vec_cache:
            return self._vec_cache[key]
        if arch == "cogp":
            polT = gp.make_policy(ptree, scope="task")
            polA = gp.make_policy(atree, scope="agent")
        else:
            polP = gp.make_policy(ptree, scope="task")
            polA = gp.make_policy(atree, scope="pair")
            polT = polP
        vec = []
        for ins in instances:
            tl = self._time_limit(ins)
            policy = (polT, polA)
            try:
                sim = Simulator(ins, policy, filter_=self.filter_,
                                mode="A", wait_strategy=self.cfg.wait_strategy,
                                phi=self.cfg.filter_phi,
                                realloc_on_deplete=bool(self.cfg.realloc_on_deplete),
                                arch=arch,
                                lose_filter=bool(self.cfg.lose_filter))
                res = sim.run(time_limit=tl)
                val = res.makespan if res.completed_all else tl * 3.0
            except DeadlockError:
                val = tl * 3.0
            vec.append(val)
        self.n_eval += 1
        self._vec_cache[key] = vec
        return vec

    def _lexicase(self, pop: List[tuple], vecs: List[List[float]]) -> tuple:
        """Lexicase 父本选择：随机排列训练实例，逐个 case 过滤到单一个体。

        标准做法（Yu 2025 Algorithm 1）：每轮打乱 case 顺序，在当前池内
        保留该 case 上最优（最小 makespan）的个体；池缩到 1 或 case 用完即止。
        平局全部保留（不引入 epsilon，保持确定性可复现）。
        """
        n = len(pop)
        if n == 1:
            return pop[0]
        ncase = len(vecs[0]) if vecs else 0
        order = list(range(ncase))
        self.rng.shuffle(order)
        survivors = list(range(n))
        for c in order:
            if len(survivors) == 1:
                break
            best = min(vecs[i][c] for i in survivors)
            survivors = [i for i in survivors if vecs[i][c] <= best + 1e-9]
        return pop[survivors[0]]

    def _breed_pair(self, pop: List[tuple], vecs: List[List[float]],
                    term_names=None) -> List[tuple]:
        """树对的繁殖：支持 tournament / lexicase 两种父本选择。"""
        cfg = self.cfg
        if cfg.selection == "lexicase":
            pick = lambda: self._lexicase(pop, vecs)
        else:
            fits = [sum(v) / len(v) for v in vecs]
            pick = lambda: self._tournament(pop, fits)
        order = sorted(range(len(pop)), key=lambda i: sum(vecs[i]))
        new_pop = [pop[i] for i in order[:cfg.elite]]
        while len(new_pop) < len(pop):
            r = self.rng.random()
            if r < cfg.cx_rate:
                p1 = pick()
                p2 = pick()
                c1, c2 = gp.crossover(self.rng, p1, p2, cfg.max_depth)
                for c in (c1, c2):
                    if len(new_pop) < len(pop) and self._valid(c):
                        new_pop.append(c)
            elif r < cfg.cx_rate + cfg.mut_rate:
                m = gp.mutate(self.rng, pick(), term_names=term_names)
                if self._valid(m):
                    new_pop.append(m)
            else:
                new_pop.append(pick())
        return new_pop[:len(pop)]

    def run_cogp(self, verbose: bool = True) -> GPHHResult:
        """CoGP（Yu 2025 FITEE）：TPH 任务优先级树 + ASH 智能体选择树协同进化。

        与双树 CCGA 同构：两个子群、best-of-generation 代表、每代评估预算
        pop_task + pop_assign = 200（与单树 pop=200 同预算）；不同点：
          1. ASH 只接收智能体级终端（AGENT_TERM_NAMES），不依赖候选火点；
          2. 父本选择默认为 Lexicase（--selection lexicase），按逐实例表现过滤；
          3. 仿真器 arch="cogp"，低层模板保持 U>γ 硬下界与全量重排触发。
        """
        cfg = self.cfg
        t_start = time.time()
        rng = self.rng
        popT = gp.ramped_population(rng, cfg.pop_task, cfg.init_min_depth,
                                    cfg.init_max_depth, gp.TASK_TERM_NAMES)
        popA = gp.ramped_population(rng, cfg.pop_assign, cfg.init_min_depth,
                                    cfg.init_max_depth, gp.AGENT_TERM_NAMES)
        repT = popT[rng.randrange(len(popT))]
        repA = popA[rng.randrange(len(popA))]
        best_pair, best_fit = None, float("inf")
        history = []

        for gen in range(cfg.generations):
            # TPH 群：以当前 ASH 代表为搭档
            vecsT = [self.evaluate_pair_vec(t, repA) for t in popT]
            fitsT = [sum(v) / len(v) for v in vecsT]
            iT = min(range(len(popT)), key=lambda i: fitsT[i])
            repT = popT[iT]
            pairT, fitT = (popT[iT], repA), fitsT[iT]
            # ASH 群：以新 TPH 代表为搭档
            vecsA = [self.evaluate_pair_vec(repT, a) for a in popA]
            fitsA = [sum(v) / len(v) for v in vecsA]
            iA = min(range(len(popA)), key=lambda i: fitsA[i])
            repA = popA[iA]
            pairA, fitA = (repT, popA[iA]), fitsA[iA]

            cand_pair, gen_best = (pairT, fitT) if fitT <= fitA else (pairA, fitA)
            if gen_best < best_fit:
                best_pair, best_fit = cand_pair, gen_best
            history.append({
                "gen": gen + 1, "best": gen_best,
                "mean": (sum(fitsT) + sum(fitsA)) / (len(fitsT) + len(fitsA)),
                "worst": max(max(fitsT), max(fitsA)),
                "so_far": best_fit, "best_pair": cand_pair,
            })
            if verbose:
                print(f"  gen {gen+1:3d}  最优 {gen_best:10.1f}  "
                      f"TPH优 {fitT:10.1f}  ASH优 {fitA:10.1f}  "
                      f"历史最优 {best_fit:10.1f}")

            popT = self._breed_pair(popT, vecsT, gp.TASK_TERM_NAMES)
            popA = self._breed_pair(popA, vecsA, gp.AGENT_TERM_NAMES)

        # 冠军对选择：与单树/双树同口径（验证集挑冠军，train_best 对照）
        champ = best_pair
        champ_val = None
        n_cand = 0
        train_best = best_fit
        pool_cand = [best_pair]
        if self.val:
            cand = ([best_pair] + [h["best_pair"] for h in history]
                    + [(repT, repA)])
            uniq = {}
            for pa in cand:
                k = (gp.to_source(pa[0]), gp.to_source(pa[1]))
                if k not in uniq:
                    uniq[k] = pa
            cand = list(uniq.values())
            _mean = lambda pa, ins: sum(self.evaluate_pair_vec(
                pa[0], pa[1], ins)) / len(ins)
            cand.sort(key=lambda pa: _mean(pa, self.train))
            pool_cand = list(cand)
            if self.cfg.champ_top and len(cand) > self.cfg.champ_top:
                cand = cand[:self.cfg.champ_top]
            n_cand = len(cand)
            champ = min(cand, key=lambda pa: _mean(pa, self.val))
            champ_val = _mean(champ, self.val)

        fit_train = sum(self.evaluate_pair_vec(champ[0], champ[1], self.train)) / len(self.train)
        res = GPHHResult(best_tree=champ, best_fitness=fit_train,
                         history=[{k: v for k, v in h.items() if k != "best_pair"}
                                  for h in history],
                         n_eval=self.n_eval, elapsed=time.time() - t_start,
                         val_fitness=champ_val, n_champ_cand=n_cand)
        res.n_cand_all = len(pool_cand)
        res.train_best = train_best
        res.train_best_tree = best_pair
        res.champ_pool = pool_cand
        if self.test:
            res.test_fitness = sum(self.evaluate_pair_vec(champ[0], champ[1], self.test)) / len(self.test)
        return res

    def _breed(self, pop: List[tuple], fits: List[float],
               term_names=None) -> List[tuple]:
        """一个子群的繁殖（与 run() 主循环同一组算子，逐行对应）。"""
        cfg = self.cfg
        sel = self._selection_fit(fits, pop)
        order = sorted(range(len(pop)), key=lambda i: sel[i])
        new_pop = [pop[i] for i in order[:cfg.elite]]
        while len(new_pop) < len(pop):
            r = self.rng.random()
            if r < cfg.cx_rate:
                p1 = self._tournament(pop, sel)
                p2 = self._tournament(pop, sel)
                c1, c2 = gp.crossover(self.rng, p1, p2, cfg.max_depth)
                for c in (c1, c2):
                    if len(new_pop) < len(pop) and self._valid(c):
                        new_pop.append(c)
            elif r < cfg.cx_rate + cfg.mut_rate:
                p = self._tournament(pop, sel)
                m = gp.mutate(self.rng, p, term_names=term_names)
                if self._valid(m):
                    new_pop.append(m)
            else:
                new_pop.append(self._tournament(pop, sel))
        return new_pop[:len(pop)]

    def run_dual(self, verbose: bool = True) -> GPHHResult:
        """双树协同进化（CCGA, Potter & De Jong 1994）。

        树 P（任务优先级，任务级终端）与树 A（联盟分配，全终端含改派代价）
        分属两个子群，各自独立执行与单树完全相同的初始化与遗传算子。
        协作适应度：评 P 群时搭档取 A 群代表（best-of-generation，第 0 代
        随机），更新 P 代表后再评 A 群。每代评估预算 pop_task + pop_assign
        = 200，与单树 pop_size=200 相同——这是与单树实验对照的公平性基础。
        返回的 best_tree / train_best_tree / champ_pool 元素均为 (P, A) 树对。
        """
        cfg = self.cfg
        t_start = time.time()
        rng = self.rng
        popP = gp.ramped_population(rng, cfg.pop_task, cfg.init_min_depth,
                                    cfg.init_max_depth, gp.TASK_TERM_NAMES)
        popA = gp.ramped_population(rng, cfg.pop_assign, cfg.init_min_depth,
                                    cfg.init_max_depth)
        repP = popP[rng.randrange(len(popP))]
        repA = popA[rng.randrange(len(popA))]
        best_pair, best_fit = None, float("inf")
        history = []

        for gen in range(cfg.generations):
            # --- P 群：以 A 群代表为搭档 ---
            fitsP = [self.evaluate_pair(p, repA) for p in popP]
            iP = min(range(len(popP)), key=lambda i: fitsP[i])
            pairP, fitP = (popP[iP], repA), fitsP[iP]
            repP = popP[iP]
            # --- A 群：以新 P 代表为搭档 ---
            fitsA = [self.evaluate_pair(repP, a) for a in popA]
            iA = min(range(len(popA)), key=lambda i: fitsA[i])
            pairA, fitA = (repP, popA[iA]), fitsA[iA]
            repA = popA[iA]

            cand_pair, gen_best = (pairP, fitP) if fitP <= fitA else (pairA, fitA)
            if gen_best < best_fit:
                best_pair, best_fit = cand_pair, gen_best
            history.append({
                "gen": gen + 1, "best": gen_best,
                "mean": (sum(fitsP) + sum(fitsA)) / (len(fitsP) + len(fitsA)),
                "worst": max(max(fitsP), max(fitsA)),
                "so_far": best_fit, "best_pair": cand_pair,
            })
            if verbose:
                print(f"  gen {gen+1:3d}  最优 {gen_best:10.1f}  "
                      f"P优 {fitP:10.1f}  A优 {fitA:10.1f}  "
                      f"历史最优 {best_fit:10.1f}")

            popP = self._breed(popP, fitsP, gp.TASK_TERM_NAMES)
            popA = self._breed(popA, fitsA)

        # ------------------------------------------------------------ #
        # 冠军对选择：与单树同一口径（验证集挑冠军，train_best 作对照）
        # 候选 = 全程最优对 + 历代最优对 + 末代代表对。
        # ------------------------------------------------------------ #
        champ = best_pair
        champ_val = None
        n_cand = 0
        train_best = best_fit
        pool_cand = [best_pair]
        if self.val:
            cand = ([best_pair] + [h["best_pair"] for h in history]
                    + [(repP, repA)])
            uniq = {}
            for pa in cand:
                k = (gp.to_source(pa[0]), gp.to_source(pa[1]))
                if k not in uniq:
                    uniq[k] = pa
            cand = list(uniq.values())
            cand.sort(key=lambda pa: self.evaluate_pair(pa[0], pa[1], self.train))
            pool_cand = list(cand)
            if self.cfg.champ_top and len(cand) > self.cfg.champ_top:
                cand = cand[:self.cfg.champ_top]
            n_cand = len(cand)
            champ = min(cand, key=lambda pa: self.evaluate_pair(pa[0], pa[1], self.val))
            champ_val = self.evaluate_pair(champ[0], champ[1], self.val)

        fit_train = self.evaluate_pair(champ[0], champ[1], self.train)
        res = GPHHResult(best_tree=champ, best_fitness=fit_train,
                         history=[{k: v for k, v in h.items() if k != "best_pair"}
                                  for h in history],
                         n_eval=self.n_eval, elapsed=time.time() - t_start,
                         val_fitness=champ_val, n_champ_cand=n_cand)
        res.n_cand_all = len(pool_cand)
        res.train_best = train_best
        res.train_best_tree = best_pair
        res.champ_pool = pool_cand
        if self.test:
            res.test_fitness = self.evaluate_pair(champ[0], champ[1], self.test)
        return res

    # ------------------------------------------------------------------ #
    # 选择
    # ------------------------------------------------------------------ #
    def _selection_fit(self, fits: List[float], pop: List[tuple]) -> List[float]:
        """选择用的适应度 = 原始适应度 + 简约压力 × 节点数。"""
        if self.cfg.parsimony <= 0:
            return list(fits)
        return [f + self.cfg.parsimony * gp.size(t) for f, t in zip(fits, pop)]

    def _tournament(self, pop: List[tuple], fits: List[float]) -> tuple:
        best = None
        bf = float("inf")
        for _ in range(self.cfg.tournament):
            i = self.rng.randrange(len(pop))
            if fits[i] < bf:
                bf, best = fits[i], pop[i]
        return best

    def _valid(self, tree: tuple) -> bool:
        return (gp.depth(tree) <= self.cfg.max_depth
                and gp.size(tree) <= self.cfg.max_size)

    # ------------------------------------------------------------------ #
    # 主循环
    # ------------------------------------------------------------------ #
    def run(self, verbose: bool = True) -> GPHHResult:
        cfg = self.cfg
        t_start = time.time()
        # 单树路径的终端名单随 --term-set 切换；双树/CoGP 各自显式传名单，
        # 不受影响（见 run_dual / run_cogp）。
        term_names = gp.active_term_names()
        pop = gp.ramped_population(self.rng, cfg.pop_size,
                                   cfg.init_min_depth, cfg.init_max_depth,
                                   term_names)
        fits = [self.evaluate(t) for t in pop]
        sel = self._selection_fit(fits, pop)

        best_i = min(range(len(fits)), key=lambda i: fits[i])
        best, best_fit = pop[best_i], fits[best_i]
        history = []

        for gen in range(cfg.generations):
            # --- 精英 ---
            order = sorted(range(len(pop)), key=lambda i: sel[i])
            new_pop = [pop[i] for i in order[:cfg.elite]]

            # --- 繁殖 ---
            while len(new_pop) < cfg.pop_size:
                r = self.rng.random()
                if r < cfg.cx_rate:
                    p1 = self._tournament(pop, sel)
                    p2 = self._tournament(pop, sel)
                    c1, c2 = gp.crossover(self.rng, p1, p2, cfg.max_depth)
                    for c in (c1, c2):
                        if len(new_pop) < cfg.pop_size and self._valid(c):
                            new_pop.append(c)
                elif r < cfg.cx_rate + cfg.mut_rate:
                    p = self._tournament(pop, sel)
                    m = gp.mutate(self.rng, p, term_names=term_names)
                    if self._valid(m):
                        new_pop.append(m)
                else:
                    new_pop.append(self._tournament(pop, sel))

            pop = new_pop[:cfg.pop_size]
            fits = [self.evaluate(t) for t in pop]
            sel = self._selection_fit(fits, pop)
            gi = min(range(len(fits)), key=lambda i: fits[i])
            if fits[gi] < best_fit:
                best, best_fit = pop[gi], fits[gi]

            rec = {
                "gen": gen + 1,
                "best": fits[gi],
                "mean": sum(fits) / len(fits),
                "worst": max(fits),
                "so_far": best_fit,
                "best_tree": pop[gi],
            }
            history.append(rec)
            if verbose:
                print(f"  gen {gen+1:3d}  最优 {fits[gi]:10.1f}  "
                      f"均值 {rec['mean']:10.1f}  最差 {rec['worst']:10.1f}  "
                      f"历史最优 {best_fit:10.1f}")

        # ------------------------------------------------------------ #
        # 冠军选择（champion selection）
        # ------------------------------------------------------------ #
        # 直接用"训练集最优个体"当冠军是 GPHH 里最容易踩的坑：GP 会在训练
        # 实例上钻空子（例如学到"永远等更多智能体"这类在个别实例上恰好成立、
        # 换个种子就崩的策略），表现为少数种子灾难性失败（makespan 翻 2-3 倍），
        # 把多种子均值彻底带偏。
        # ------------------------------------------------------------ #
        # 做法是先在**不参与进化**的验证集上给候选打分，再挑冠军。候选池取自
        # 三个来源，去重后一起比：
        #   1) 全程训练集最优 best（若验证集可信，它自然会被选中）
        #   2) 每一代的当世代最优（保留搜索轨迹上的中间形态）
        #   3) 末代种群（末代整体适应度往往比 best 更稳）
        # 对应 gphhucarp 等 GPHH 实现的 "best-on-validation" 惯例。
        champ = best
        champ_val = None
        n_cand = 0
        train_best = best_fit
        pool_cand = [best]
        if self.val:
            cand = [best] + [h["best_tree"] for h in history] + list(pop)
            uniq = {}
            for t in cand:
                k = gp.to_source(t)
                if k not in uniq:
                    uniq[k] = t
            cand = list(uniq.values())
            # 训练集预筛：只在"训练集上已经够好"的个体里挑冠军。
            # 不预筛时，验证集会从一堆平庸个体里挑出最稳健的那个（往往是重新
            # 发现 Nearest 之类），把真正更好但方差略大的个体当噪声淘汰——
            # 这就是实测到的赢家诅咒，详见 README 的"冠军选择"一节。
            cand.sort(key=lambda t: self.evaluate(t, self.train))
            pool_cand = list(cand)          # 完整候选池（按训练集适应度升序）
            if self.cfg.champ_top and len(cand) > self.cfg.champ_top:
                cand = cand[:self.cfg.champ_top]
            n_cand = len(cand)
            champ = min(cand, key=lambda t: self.evaluate(t, self.val))
            champ_val = self.evaluate(champ, self.val)

        fit_train = self.evaluate(champ, self.train)
        res = GPHHResult(best_tree=champ, best_fitness=fit_train,
                         history=history, n_eval=self.n_eval,
                         elapsed=time.time() - t_start,
                         val_fitness=champ_val, n_champ_cand=n_cand)
        res.n_cand_all = len(pool_cand)          # 预筛前的候选总数
        res.train_best = train_best      # 纯训练集最优（对照冠军选择的影响）
        res.train_best_tree = best
        res.champ_pool = pool_cand       # 按训练集适应度升序的完整候选池
        if self.test:
            res.test_fitness = self.evaluate(champ, self.test)
        return res
