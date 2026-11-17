# -*- coding: utf-8 -*-
"""
生成 DMPDA 算例集，导出到 ../instances/
用法：python gen_benchmark.py [每场景实例数]
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dmpda_instance import gen_instance, write_instance

# 论文风格的场景：r{M}t{N}_{能力方差}_{增长率档位}
SCENARIOS = [
    (10, 200, "L", "S"),
    (10, 200, "S", "M"),
    (15, 300, "L", "S"),
    (20, 500, "S", "M"),
]


def main(n_per_scenario=5):
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.normpath(os.path.join(here, "..", "instances"))
    os.makedirs(out_dir, exist_ok=True)

    total = 0
    for M, N, av, gl in SCENARIOS:
        for seed in range(1, n_per_scenario + 1):
            ins = gen_instance(M=M, N=N, abi_var=av, gamma_level=gl, seed=seed)
            path = os.path.join(out_dir, f"{ins.name}_seed{seed}.txt")
            write_instance(ins, path)
            total += 1
        print(f"  {ins.name}: {n_per_scenario} 个实例  -> {path}")
    print(f"\n共生成 {total} 个实例，输出目录: {out_dir}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    main(n)
