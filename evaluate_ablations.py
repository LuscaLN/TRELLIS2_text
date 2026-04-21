#!/usr/bin/env python3
"""
Aggregate TensorBoard logs from ablation runs and optionally score mesh pairs.

Usage
-----
  # Training curves + throughput (no GPU / no checkpoints needed):
  python evaluate_ablations.py --results_dir results/ablations/slat --model_type slat
  python evaluate_ablations.py --results_dir results/ablations/ss --model_type ss

  # Optional mesh quality (requires trimesh + a CSV of pred/gt GLB paths):
  python evaluate_ablations.py --results_dir results/ablations/slat \\
      --model_type slat --mesh_pairs_csv paths.csv

  # Optional SS voxel IoU (numpy bool/float arrays, shape (16,16,16) or (4096,)):
  python evaluate_ablations.py --results_dir results/ablations/ss \\
      --model_type ss --voxel_pairs_csv vox.csv

CSV format for --mesh_pairs_csv (header required):
  experiment,pred_glb,gt_glb
  A0_baseline,/path/pred.glb,/path/gt.glb

CSV format for --voxel_pairs_csv:
  experiment,pred_npy,gt_npy

Outputs (under --output_dir, default: <results_dir>/eval_report):
  - summary.csv
  - plots/loss_vs_steps.png
  - plots/loss_vs_walltime.png
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError:
    EventAccumulator = None  # type: ignore

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None  # type: ignore


def find_experiment_dirs(results_dir: Path) -> List[Path]:
    """Subdirectories that look like training outputs (tb_logs or config.json)."""
    out: List[Path] = []
    for p in sorted(results_dir.iterdir()):
        if not p.is_dir():
            continue
        if (p / "tb_logs").is_dir() or (p / "config.json").is_file():
            out.append(p)
    return out


def load_scalar_series(tb_dir: Path) -> Tuple[np.ndarray, np.ndarray, str, np.ndarray]:
    """
    Returns steps, wall_times, primary scalar tag name, and values for that tag.
    """
    if EventAccumulator is None:
        raise RuntimeError("Install tensorboard: pip install tensorboard")

    ea = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    if not tags:
        return np.array([]), np.array([]), "", np.array([])

    loss_tags = [t for t in tags if "loss" in t.lower() and "param" not in t.lower()]
    if not loss_tags:
        loss_tags = [t for t in tags if "mse" in t.lower()] or tags[:1]

    primary = loss_tags[0]
    events = ea.Scalars(primary)
    steps = np.array([e.step for e in events], dtype=np.float64)
    wall = np.array([e.wall_time for e in events], dtype=np.float64)
    values = np.array([e.value for e in events], dtype=np.float64)
    return steps, wall, primary, values


def throughput_from_series(steps: np.ndarray, wall: np.ndarray) -> float:
    if len(steps) < 2:
        return float("nan")
    dt = wall[-1] - wall[0]
    ds = steps[-1] - steps[0]
    if dt <= 0:
        return float("nan")
    return float(ds / dt)


def loss_auc(steps: np.ndarray, values: np.ndarray) -> float:
    """Trapezoid integral of loss vs step (lower is better if loss decreases)."""
    if len(steps) < 2:
        return float("nan")
    order = np.argsort(steps)
    s = steps[order]
    v = values[order]
    integrate = getattr(np, "trapezoid", None) or np.trapz  # type: ignore[attr-defined]
    return float(integrate(v, s))


def loss_at_step(steps: np.ndarray, values: np.ndarray, target: int) -> float:
    if len(steps) == 0:
        return float("nan")
    idx = int(np.argmin(np.abs(steps - target)))
    return float(values[idx])


def plot_curves(
    series: List[Tuple[str, np.ndarray, np.ndarray]],
    xlabel: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> None:
    if plt is None:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    for name, x, y in series:
        if len(x) < 2:
            continue
        plt.plot(x, y, label=name, linewidth=1.2)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(fontsize=8, loc="best")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def chamfer_trimesh(pred_path: Path, gt_path: Path, n_samples: int = 2048) -> float:
    import trimesh

    ta = trimesh.load(str(pred_path), force="mesh")
    tb = trimesh.load(str(gt_path), force="mesh")
    if isinstance(ta, trimesh.Scene):
        ta = trimesh.util.concatenate(tuple(ta.geometry.values()))
    if isinstance(tb, trimesh.Scene):
        tb = trimesh.util.concatenate(tuple(tb.geometry.values()))

    sp, _ = trimesh.sample.sample_surface(ta, n_samples)
    sg, _ = trimesh.sample.sample_surface(tb, n_samples)

    # Chamfer: mean min distance both ways (squared L2)
    # Vectorized chunk to limit memory
    def min_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # a: (N,3), b: (M,3) -> (N,) min dist^2 to b
        dmin = np.full((a.shape[0],), np.inf, dtype=np.float64)
        chunk = 512
        for i in range(0, b.shape[0], chunk):
            bb = b[i : i + chunk]
            d2 = np.sum((a[:, None, :] - bb[None, :, :]) ** 2, axis=2)
            dmin = np.minimum(dmin, d2.min(axis=1))
        return dmin

    d_pg = min_dists(sp, sg)
    d_gp = min_dists(sg, sp)
    return float(np.mean(d_pg) + np.mean(d_gp))


def voxel_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    p = (pred > 0.5).astype(np.bool_) if pred.dtype != np.bool_ else pred
    g = (gt > 0.5).astype(np.bool_) if gt.dtype != np.bool_ else gt
    p = np.asarray(p).reshape(-1)
    g = np.asarray(g).reshape(-1)
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    if union == 0:
        return 1.0
    return float(inter / union)


def parse_voxel_pairs_csv(path: Path) -> List[Tuple[str, Path, Path]]:
    rows: List[Tuple[str, Path, Path]] = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            exp = row.get("experiment", "").strip()
            pred = Path(row.get("pred_npy", "").strip())
            gtp = Path(row.get("gt_npy", "").strip())
            if exp and pred.is_file() and gtp.is_file():
                rows.append((exp, pred, gtp))
    return rows


def parse_mesh_pairs_csv(path: Path) -> List[Tuple[str, Path, Path]]:
    rows: List[Tuple[str, Path, Path]] = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            exp = row.get("experiment", "").strip()
            pred = Path(row.get("pred_glb", "").strip())
            gt = Path(row.get("gt_glb", "").strip())
            if exp and pred.is_file() and gt.is_file():
                rows.append((exp, pred, gt))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="TRELLIS.2 ablation report from TensorBoard (+ optional mesh metrics).")
    ap.add_argument("--results_dir", type=str, required=True, help="e.g. results/ablations/slat")
    ap.add_argument("--model_type", type=str, choices=("slat", "ss"), default="slat")
    ap.add_argument("--output_dir", type=str, default=None, help="Default: <results_dir>/eval_report")
    ap.add_argument("--mesh_pairs_csv", type=str, default=None, help="Optional CSV: experiment,pred_glb,gt_glb")
    ap.add_argument("--voxel_pairs_csv", type=str, default=None, help="Optional CSV: experiment,pred_npy,gt_npy (SS IoU)")
    ap.add_argument("--skip_plots", action="store_true")
    args = ap.parse_args()

    results_dir = Path(args.results_dir).resolve()
    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "eval_report"
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"

    exps = find_experiment_dirs(results_dir)
    if not exps:
        print(f"No experiment subdirectories found under {results_dir}", file=sys.stderr)
        sys.exit(1)

    rows_out: List[Dict[str, object]] = []
    plot_vs_steps: List[Tuple[str, np.ndarray, np.ndarray]] = []
    plot_vs_time: List[Tuple[str, np.ndarray, np.ndarray]] = []

    for exp_dir in exps:
        name = exp_dir.name
        tb = exp_dir / "tb_logs"
        row: Dict[str, object] = {"experiment": name, "model_type": args.model_type}

        if tb.is_dir():
            try:
                steps, wall, _tag, primary_vals = load_scalar_series(tb)
                if len(steps) > 0:
                    wall0 = wall[0]
                    t_rel = wall - wall0
                    row["n_log_points"] = len(steps)
                    row["steps_per_sec"] = throughput_from_series(steps, wall)
                    row["loss_auc"] = loss_auc(steps, primary_vals)
                    row["loss@10k"] = loss_at_step(steps, primary_vals, 10000)
                    row["loss@30k"] = loss_at_step(steps, primary_vals, 30000)
                    row["loss@50k"] = loss_at_step(steps, primary_vals, 50000)
                    row["loss_final"] = float(primary_vals[-1])
                    plot_vs_steps.append((name, steps, primary_vals))
                    plot_vs_time.append((name, t_rel, primary_vals))
            except Exception as e:
                row["tb_error"] = str(e)
        else:
            row["tb_error"] = "no tb_logs"

        cfg_path = exp_dir / "config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text())
                den = cfg.get("models", {}).get("denoiser", {}).get("args", {})
                row["num_blocks"] = den.get("num_blocks")
                row["mask_ratio"] = cfg.get("trainer", {}).get("args", {}).get("mask_ratio", "")
                row["has_mixer"] = bool(den.get("patch_mixer_blocks"))
                row["repeat_schedule"] = json.dumps(den.get("repeat_schedule")) if den.get("repeat_schedule") else ""
            except Exception:
                pass

        rows_out.append(row)

    summary_csv = output_dir / "summary.csv"
    if rows_out:
        fieldnames = sorted({k for r in rows_out for k in r.keys()})
        with open(summary_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows_out)
        print(f"Wrote {summary_csv}")

    if not args.skip_plots and plt is not None and plot_vs_steps:
        plot_curves(
            plot_vs_steps,
            "step",
            "loss",
            f"{args.model_type} ablations — loss vs steps",
            plots_dir / "loss_vs_steps.png",
        )
        plot_curves(
            plot_vs_time,
            "wall time (s) from first log",
            "loss",
            f"{args.model_type} ablations — loss vs wall-clock",
            plots_dir / "loss_vs_walltime.png",
        )
        print(f"Wrote plots under {plots_dir}")
    elif not args.skip_plots and plt is None:
        print("matplotlib not installed; skipping plots", file=sys.stderr)

    if args.mesh_pairs_csv:
        pairs_path = Path(args.mesh_pairs_csv)
        if not pairs_path.is_file():
            print(f"mesh_pairs_csv not found: {pairs_path}", file=sys.stderr)
        else:
            by_exp: Dict[str, List[float]] = {}
            for exp, pred, gt in parse_mesh_pairs_csv(pairs_path):
                try:
                    cd = chamfer_trimesh(pred, gt)
                    by_exp.setdefault(exp, []).append(cd)
                except Exception as e:
                    print(f"[warn] chamfer {exp}: {e}", file=sys.stderr)
            qcsv = output_dir / "mesh_quality.csv"
            with open(qcsv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["experiment", "mean_chamfer", "n_pairs"])
                for exp, vals in sorted(by_exp.items()):
                    w.writerow([exp, float(np.mean(vals)), len(vals)])
            print(f"Wrote {qcsv}")

    if args.voxel_pairs_csv:
        vpath = Path(args.voxel_pairs_csv)
        if not vpath.is_file():
            print(f"voxel_pairs_csv not found: {vpath}", file=sys.stderr)
        else:
            by_exp_v: Dict[str, List[float]] = {}
            for exp, pred_p, gt_p in parse_voxel_pairs_csv(vpath):
                try:
                    pr = np.load(pred_p)
                    gr = np.load(gt_p)
                    iou = voxel_iou(pr, gr)
                    by_exp_v.setdefault(exp, []).append(iou)
                except Exception as e:
                    print(f"[warn] voxel IoU {exp}: {e}", file=sys.stderr)
            vcsv = output_dir / "voxel_iou.csv"
            with open(vcsv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["experiment", "mean_iou", "n_pairs"])
                for exp, vals in sorted(by_exp_v.items()):
                    w.writerow([exp, float(np.mean(vals)), len(vals)])
            print(f"Wrote {vcsv}")

    print("Done.")


if __name__ == "__main__":
    main()
