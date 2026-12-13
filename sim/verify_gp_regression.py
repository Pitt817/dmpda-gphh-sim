#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第3层：GP 端到端逐位回归。改前(worktree)/改后各跑一次完整 GP，
比对每代 hist 与冠军树。dump 用主工作区绝对路径，避免跨目录路径问题。"""
import os, sys, subprocess, json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
BASE_SIM = os.path.join(ROOT, "codes_baseline", "sim")
NEW_SIM = HERE
ART = os.path.join(ROOT, "codes", ".workbuddy", "artifacts")
os.makedirs(ART, exist_ok=True)

OLD_DUMP = os.path.join(ART, "gp_regress_OLD.json")
NEW_DUMP = os.path.join(ART, "gp_regress_NEW.json")

ARGS = ("--pop 20 --gen 8 --m-agents 20 --n-tasks 30 "
        "--gamma-level L --abi-var S --n-train 8 --n-test 8 --split-seed 0 "
        "--filter cluster+feasible --filter-phi 20 --filter-omega 20 "
        "--gap-sym 1 --rel-sym 1 --seeds 1 --seed 1 --jobs 1 --dump-top 0").split()

env = dict(os.environ)
env["PYTHONIOENCODING"] = "utf-8"

for tag, sim_dir, dump in (("OLD", BASE_SIM, OLD_DUMP), ("NEW", NEW_SIM, NEW_DUMP)):
    cmd = [sys.executable, "run_gphh.py"] + ARGS + ["--dump", dump]
    print(f"=== {tag} 开始: {sim_dir} ===", flush=True)
    p = subprocess.run(cmd, cwd=sim_dir, env=env, capture_output=True, text=True)
    print(f"{tag} rc={p.returncode}", flush=True)
    if p.returncode != 0:
        print(p.stdout[-2000:]); print(p.stderr[-2000:]); sys.exit(1)

a = json.load(open(OLD_DUMP, encoding="utf-8"))
b = json.load(open(NEW_DUMP, encoding="utf-8"))
fields = ["seed", "best_src", "best_infix", "best_fit", "train_best",
          "train_best_src", "val_fit", "test_fit", "ok_tr", "ok_te",
          "n_champ_cand", "n_cand_all", "fte_tb", "n_eval", "hist", "simp_infix"]
all_same = True
for ra, rb in zip(a["runs"], b["runs"]):
    diffs = [f for f in fields if ra.get(f) != rb.get(f)]
    print(f"seed {ra['seed']}: 字段差异={diffs if diffs else '无'} "
          f"hist={'一致' if ra['hist']==rb['hist'] else '不同'}")
    if diffs or ra["hist"] != rb["hist"]:
        all_same = False
# meta 里评估次数
print(f"\nmeta n_eval: OLD={a['meta'].get('n_eval')} NEW={b['meta'].get('n_eval')}")
print("GP端到端逐位一致:" , all_same)
print("PASS" if all_same else "FAIL")
