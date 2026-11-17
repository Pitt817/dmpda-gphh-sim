# -*- coding: utf-8 -*-
"""
遗传编程核心：终端集、算子集、树结构与遗传操作（模型 v3 第 IX 节）
==================================================================
设计严格对齐 v3 的终端集与算子集：

终端集（12 个）
--------------
  火点   q        火点当前火势 q_j(t)
         gamma    γ_j
         age      t − t_{0,j}
  路径   tt       d_{ij} / s_k   （智能体 r_k 至火点 T_j 的旅行时间）
  智能体 u        u_k
         grem     G_k^rem(t) = u_k·b_k(t)/r_k（剩余可压制总量）
         rel      加入该火点后，本智能体的预计释放时刻 − t
  联盟   csz      |C_j|
         gap      γ_j − U(C_j)，>0 表示压不住（引导规则避免过度集中）
  全局   nun      |T^{un}(t)|
         nidle    待命智能体数
  常量   one      1.0（由此可组合出其它常数）

算子集（6 个，二元，**无条件分支**——v3 修订③）
----------------------------------------------
  add, sub, mul, pdiv（保护性除法，分母≈0 时返回 1）, max, min

实现要点
--------
树用嵌套元组表示：终端为 (name,)，函数为 (op, left, right)。
为提速，树会被**编译成 Python lambda**（一次 eval），
每次评估只做 12 个终端取值 + 一次函数调用。
"""

import random
from typing import Callable, List, Tuple

# 类型别名：树 = 终端 (name,) | 函数 (op, left, right)
Tree = tuple

INF = float("inf")


# --------------------------------------------------------------------------- #
# 算子集
# --------------------------------------------------------------------------- #
def add(a, b):
    return a + b


def sub(a, b):
    return a - b


def mul(a, b):
    return a * b


def pdiv(a, b):
    """保护性除法 ÷_p：分母为零（或极小）时返回 1。"""
    if -1e-9 < b < 1e-9:
        return 1.0
    return a / b


FUNCS = {
    "add": add, "sub": sub, "mul": mul, "pdiv": pdiv,
    "max": max, "min": min,
}
FUNC_NAMES = list(FUNCS)


# --------------------------------------------------------------------------- #
# 终端集
# --------------------------------------------------------------------------- #
def _t_q(sim, k, j, t):
    return sim.current_demand(j, t)


def _t_gamma(sim, k, j, t):
    return sim.ins.gamma[j]


def _t_age(sim, k, j, t):
    return max(0.0, t - sim.ins.t0[j])


def _t_tt(sim, k, j, t):
    return sim.travel_time(k, j)


def _t_u(sim, k, j, t):
    return sim.ins.u[k]


def _t_grem(sim, k, j, t):
    return sim.remaining_budget(k)


def _t_rel(sim, k, j, t):
    """加入火点 j 后，本智能体的预计释放时刻 − t。

    = 旅行时间 + 抵达后的预计作业时长；若联盟能力不足（压不住）返回大值，
    使规则自然回避"去了也扑不灭"的选择。
    """
    tt = sim.travel_time(k, j)
    arrive = t + tt
    q = sim.current_demand(j, arrive)
    U = sim.projected_power(j) + sim.ins.u[k]
    g = sim.ins.gamma[j]
    if U - g <= 1e-12:
        return 1e9
    return tt + q / (U - g)


def _t_csz(sim, k, j, t):
    return float(len(sim.coalition[j]))


def _t_gap(sim, k, j, t):
    """γ_j − U(C_j)：>0 表示当前压不住。

    用 projected_power（含在途智能体），这样同一决策时刻里后决策的
    智能体能看到先决策者的指派——这正是"避免过度集中"所需的信息。
    """
    return sim.ins.gamma[j] - sim.projected_power(j)


def _t_nun(sim, k, j, t):
    return float(sim.n_un_fast())


def _t_nidle(sim, k, j, t):
    return float(sim.n_idle_fast())


def _t_one(sim, k, j, t):
    return 1.0


def _t_zero(sim, k, j, t):
    """常量 0。

    模型 v3 的终端集未列常量；实现上至少需要 `one`（否则规则无法缩放），
    再加 `zero` 是为了让子树化简能表达"恒等于 0"的冗余。二者同属实现级补充。
    """
    return 0.0


TERMINALS = {
    "q":     (_t_q,     "火点当前火势 q_j(t)"),
    "gamma": (_t_gamma, "火势增长速率 γ_j"),
    "age":   (_t_age,   "t − t_{0,j}"),
    "tt":    (_t_tt,    "旅行时间 d_ij/s_k"),
    "u":     (_t_u,     "灭火速率 u_k"),
    "grem":  (_t_grem,  "剩余可压制总量 G_k^rem"),
    "rel":   (_t_rel,   "加入后本智能体预计释放时刻 − t"),
    "csz":   (_t_csz,   "联盟规模 |C_j|"),
    "gap":   (_t_gap,   "γ_j − U(C_j)，>0 压不住"),
    "nun":   (_t_nun,   "|T^{un}(t)|"),
    "nidle": (_t_nidle, "待命智能体数"),
    "one":   (_t_one,   "常量 1"),
    "zero":  (_t_zero,  "常量 0"),
}
TERM_NAMES = list(TERMINALS)

# 编译 lambda 时用到的形参顺序
ARGS = ", ".join(TERM_NAMES)


def is_terminal(node: Tree) -> bool:
    return len(node) == 1


# --------------------------------------------------------------------------- #
# 树生成（ramped half-and-half）
# --------------------------------------------------------------------------- #
def rand_tree(rng: random.Random, max_depth: int, full: bool = False) -> Tree:
    """随机生成一棵树。full=True 时除叶层外全用函数（满树）。"""
    if max_depth <= 0:
        return (rng.choice(TERM_NAMES),)
    if not full and rng.random() < 0.35:
        return (rng.choice(TERM_NAMES),)          # grow：提前收叶
    op = rng.choice(FUNC_NAMES)
    return (op, rand_tree(rng, max_depth - 1, full),
            rand_tree(rng, max_depth - 1, full))


def ramped_population(rng: random.Random, n: int, min_d: int = 2,
                      max_d: int = 5) -> List[Tree]:
    """Ramped half-and-half 初始种群。"""
    depths = list(range(min_d, max_d + 1))
    pop = []
    for i in range(n):
        d = depths[i % len(depths)]
        full = (i % 2 == 0)                      # 一半满树、一半 grow
        pop.append(rand_tree(rng, d, full))
    return pop


# --------------------------------------------------------------------------- #
# 树度量与操作
# --------------------------------------------------------------------------- #
def size(node: Tree) -> int:
    if is_terminal(node):
        return 1
    return 1 + size(node[1]) + size(node[2])


def depth(node: Tree) -> int:
    if is_terminal(node):
        return 1
    return 1 + max(depth(node[1]), depth(node[2]))


def all_paths(node: Tree, path: Tuple = ()):
    """枚举全部节点路径。"""
    yield path
    if not is_terminal(node):
        yield from all_paths(node[1], path + (1,))
        yield from all_paths(node[2], path + (2,))


def get_sub(node: Tree, path: Tuple) -> Tree:
    for i in path:
        node = node[i]
    return node


def replace_sub(node: Tree, path: Tuple, new: Tree) -> Tree:
    if not path:
        return new
    i = path[0]
    kids = [node[0], node[1], node[2]]
    kids[i] = replace_sub(node[i], path[1:], new)
    return tuple(kids)


def crossover(rng: random.Random, t1: Tree, t2: Tree,
              max_depth: int = 8) -> Tuple[Tree, Tree]:
    """子树交叉：各随机取一个节点互换。"""
    p1 = rng.choice(list(all_paths(t1)))
    p2 = rng.choice(list(all_paths(t2)))
    c1 = replace_sub(t1, p1, get_sub(t2, p2))
    c2 = replace_sub(t2, p2, get_sub(t1, p1))
    return c1, c2


def mutate(rng: random.Random, t: Tree, max_sub_depth: int = 3) -> Tree:
    """子树变异：随机节点替换为新随机子树。"""
    paths = list(all_paths(t))
    p = rng.choice(paths)
    return replace_sub(t, p, rand_tree(rng, max_sub_depth, full=False))


# --------------------------------------------------------------------------- #
# 编译（提速关键）
# --------------------------------------------------------------------------- #
def to_source(node: Tree) -> str:
    """把树转成 Python 表达式源码，如 "add(q, pdiv(grem, max(csz, one)))"。"""
    if is_terminal(node):
        return node[0]
    return f"{node[0]}({to_source(node[1])}, {to_source(node[2])})"


def to_infix(node: Tree) -> str:
    """人类可读的中缀表达式，用于打印进化结果。"""
    if is_terminal(node):
        return node[0]
    sym = {"add": "+", "sub": "−", "mul": "×", "pdiv": "÷"}
    op = node[0]
    if op in sym:
        return f"({to_infix(node[1])} {sym[op]} {to_infix(node[2])})"
    return f"{op}({to_infix(node[1])}, {to_infix(node[2])})"


def compile_tree(node: Tree) -> Callable:
    """编译成 lambda(12 个终端值) -> 分数。"""
    src = f"lambda {ARGS}: {to_source(node)}"
    return eval(src, {"add": add, "sub": sub, "mul": mul, "pdiv": pdiv,
                      "max": max, "min": min})


def scores_of(compiled: Callable, sim, k: int, j: int, t: float) -> float:
    """按 TERM_NAMES 顺序取全部终端值并调用编译好的函数。

    按名字遍历而非硬编码位置，增删终端时不会错位。
    """
    v = compiled(*[TERMINALS[name][0](sim, k, j, t) for name in TERM_NAMES])
    if v != v:                      # NaN
        return -1e18
    if v > 1e18:
        return 1e18
    if v < -1e18:
        return -1e18
    return v


def simplify(node: Tree, max_iter: int = 12) -> Tree:
    """代数化简，去掉恒零/恒一冗余子树，提升可解释性。

    规则（均在本算子集语义下严格成立）：
        sub(a,a) -> zero          pdiv(a,a) -> one        max/min(a,a) -> a
        add(a,zero) -> a          sub(a,zero) -> a        mul(a,zero) -> zero
        mul(a,one) -> a           pdiv(a,one) -> a
        两个常量子节点 -> 折叠成 one / zero（若结果恰为 1 或 0）
    """
    cur = node
    for _ in range(max_iter):
        nxt = _simplify_once(cur)
        if nxt == cur:
            break
        cur = nxt
    return cur


def _simplify_once(node: Tree) -> Tree:
    if is_terminal(node):
        return node
    op = node[0]
    a = _simplify_once(node[1])
    b = _simplify_once(node[2])

    if a == b:
        if op == "sub":
            return ("zero",)
        if op == "pdiv":
            return ("one",)
        if op in ("max", "min"):
            return a

    # sub(zero, b) = -b，本算子集无取负，故不化简
    if a == ("zero",):
        if op == "add":
            return b
        if op == "mul":
            return ("zero",)
        if op == "min":           # min(0, b) 中 b 恒非负时无意义，保守起见跳过
            pass
    if b == ("zero",):
        if op == "add":
            return a
        if op == "sub":
            return a
        if op == "mul":
            return ("zero",)
        if op == "pdiv":          # 保护性除法：a/0 -> 1
            return ("one",)
    if b == ("one",) and op in ("mul", "pdiv"):
        return a
    if a == ("one",) and op == "mul":
        return b

    # 常量折叠
    if a[0] in ("one", "zero") and b[0] in ("one", "zero"):
        va = 1.0 if a[0] == "one" else 0.0
        vb = 1.0 if b[0] == "one" else 0.0
        v = FUNCS[op](va, vb)
        if v == 1.0:
            return ("one",)
        if v == 0.0:
            return ("zero",)

    return (op, a, b)


def make_policy(tree: Tree) -> Callable:
    """把 GP 树包装成仿真器需要的 policy： (sim, rob, task, t) -> float。"""
    fn = compile_tree(tree)

    def policy(sim, rob, task, t):
        return scores_of(fn, sim, rob, task, t)

    policy.tree = tree
    policy.source = to_infix(tree)
    return policy
