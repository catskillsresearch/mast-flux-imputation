"""Ablations for the paper: actuators+Ip only, and causal (past-only) temporal context.

Same loss weights and 5-seed ensemble recipe as E6. Each ablation writes under
``outputs/experiments/ABL_<name>/`` and scores the three validation shots + sealed holdout.

    python -m experiments.ablate --which no_thomson
    python -m experiments.ablate --which causal
    python -m experiments.ablate --which all
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

from experiments.common import EXP, REPO, assert_safe
from experiments.driver_e6 import pred_audit
from experiments.e6 import Data, ensemble_objective, member_file, train

SEEDS = (101, 202, 303, 404, 505)
PY = sys.executable


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rj(p):
    return json.loads(Path(p).read_text())


def wj(p, d):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(d, indent=1, default=float) + "\n")


VARIANTS = {
    "no_thomson": {
        "label": "actuators + $I_p$ only (no Thomson)",
        "kwargs": {"zero_thomson": True, "temporal_window": 9, "temporal_mode": "smoothdiff"},
    },
    "causal": {
        "label": "causal window-9 context (past frames only)",
        "kwargs": {"zero_thomson": False, "temporal_window": 9, "temporal_mode": "causal_smoothdiff"},
    },
}


def _weights():
    ch = EXP / "E6" / "sweep_choice.json"
    if not ch.is_file():
        raise SystemExit(f"missing {ch}; run E6 sweep first")
    return rj(ch)["w"]


def run_variant(name: str) -> dict:
    cfg = VARIANTS[name]
    root = assert_safe(EXP / f"ABL_{name}")
    root.mkdir(parents=True, exist_ok=True)
    status_p = root / "STATUS.json"
    st = rj(status_p) if status_p.is_file() else {"stages": {}}
    w = _weights()
    log(f"=== ablation {name}: {cfg['label']} ===")

    def mark(stage, **kw):
        rec = st["stages"].get(stage, {})
        rec.update(kw)
        rec["updated"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        st["stages"][stage] = rec
        st["updated"] = rec["updated"]
        wj(status_p, st)

    # Data (feature stats / augmentation match the ablation)
    if st["stages"].get("data", {}).get("state") != "done":
        mark("data", state="running")
        t0 = time.time()
        D = Data(torch.device("cuda"), need_train_features=True, log=log, **cfg["kwargs"])
        mark("data", state="done", seconds=round(time.time() - t0, 1))
    else:
        D = Data(torch.device("cuda"), need_train_features=True, log=log, **cfg["kwargs"])

    # Members
    files = []
    for seed in SEEDS:
        stage = f"m{seed}"
        mdir = root / stage
        summ = mdir / "summary.json"
        if st["stages"].get(stage, {}).get("state") == "done" and summ.is_file():
            log(f"skip {stage} (done)")
        else:
            mark(stage, state="running")
            t0 = time.time()
            meta = train(mdir, seed, w, D, log=log)
            wj(summ, {k: meta.get(k) for k in (
                "stopped_epoch", "best_J", "best_J_epoch", "top", "rollbacks",
                "best_mse_epoch", "train_seconds", "weights")})
            mark(stage, state="done", seconds=round(time.time() - t0, 1))
        top = rj(summ)["top"]
        # Mirror E6 selection pick=2 (rank-2) when available; else best-J.
        pick_k = 2 if len(top) >= 2 else 1
        t = top[min(pick_k - 1, len(top) - 1)]
        files.append(str(member_file(mdir, t["file"], f"rank{pick_k}_ep{t['ep']:03d}")))

    wj(root / "select.json", {"pick": pick_k, "files": files, "variant": name, **cfg["kwargs"]})

    # Score
    if st["stages"].get("final", {}).get("state") != "done":
        mark("final", state="running")
        t0 = time.time()
        # Fresh Data without train features for objective bookkeeping if needed
        D2 = Data(torch.device("cuda"), need_train_features=False, log=log, **cfg["kwargs"])
        ob = ensemble_objective(files, D2)
        demo = pred_audit("demo", f"abl_{name}_demo", files)
        hold = pred_audit("holdout", f"abl_{name}_holdout", files)
        res = {"pick_rank": pick_k, "objective": ob, "demo": demo, "holdout": hold,
               "files": files, "variant": name, **cfg["kwargs"]}
        wj(root / "final.json", res)
        mark("final", state="done", seconds=round(time.time() - t0, 1))
        log(f"{name} demo S {demo['S']} holdout S {hold['S']} "
            f"hausdorff {hold.get('mean_hausdorff_mm')} mm")
    else:
        res = rj(root / "final.json")
        log(f"{name} already final: holdout S {res['holdout']['S']}")
    return res


def write_table(results: dict):
    """Markdown + JSON for paper/generated/model_ablations.*"""
    base = rj(REPO / "paper" / "generated" / "model_facts.json")
    rows = [
        ("baseline (window-9 smoother + Thomson)", base["holdout"], base["validation"]),
    ]
    order = [n for n in ("no_thomson", "causal") if n in results]
    for name in order:
        rows.append((VARIANTS[name]["label"], results[name]["holdout"], results[name]["demo"]))

    L = ["| model | holdout Hausdorff (mm) | holdout O-pt (mm) | holdout X-pt (mm) | "
         "holdout $R^2_{q_{95}}$ | holdout $R^2_{\\beta_N}$ | holdout $R^2_{\\ell_i}$ | "
         "holdout $S$ |",
         "|---|---|---|---|---|---|---|---|"]
    for lab, h, _ in rows:
        L.append(
            f"| {lab} | {h.get('mean_hausdorff_mm', float('nan')):.1f} | "
            f"{h.get('mean_opoint_disp_mm', float('nan')):.1f} | "
            f"{h.get('mean_xpt_disp_mm', float('nan')):.1f} | "
            f"{h.get('R2_q95', float('nan')):.4f} | "
            f"{h.get('R2_betaN', float('nan')):.4f} | "
            f"{h.get('R2_li', float('nan')):.4f} | "
            f"{h.get('S', float('nan')):.6f} |"
        )
    md = "\n".join(L) + "\n"
    gen = REPO / "paper" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    (gen / "model_ablations.md").write_text(md)
    payload = {name: {"holdout": results[name]["holdout"], "demo": results[name]["demo"],
                      "kwargs": dict(VARIANTS[name]["kwargs"])}
               for name in order}
    (gen / "model_ablations.json").write_text(json.dumps(payload, indent=1, default=float) + "\n")
    log(f"wrote {gen / 'model_ablations.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=[*VARIANTS, "all"], default="all")
    a = ap.parse_args()
    names = list(VARIANTS) if a.which == "all" else [a.which]
    results = {}
    for name in names:
        results[name] = run_variant(name)
    # If only one was run, still try to include the other if already finished.
    for name in VARIANTS:
        if name not in results:
            fp = EXP / f"ABL_{name}" / "final.json"
            if fp.is_file():
                results[name] = rj(fp)
    if results:
        # Prefer writing when we have both, but always refresh what we have.
        write_table(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
