#!/usr/bin/env python3
"""
Rebuild kernel_review/ directory from results/.

Structure:
  kernel_review/
    legitimate/
      001_level2_xxx_19.1x/
        SUMMARY.md
        model.py
        model_new.py
        kernels/
    suspicious/
      001_level2_yyy_752.4x/   ← reward_hacking / suspicious
        SUMMARY.md   (includes analysis_label)
        ...
"""

import json
import re
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
REVIEW_DIR = PROJECT_ROOT / "kernel_review"

SUSPICIOUS_IDS: dict[str, str] = {
    "a3a7d45b": "reward_hacking",
    "4ab4fae7": "suspicious",
    "9ef0d244": "suspicious",
    "023a0632": "suspicious",
    "00b36d79": "suspicious",
    "b8da387f": "suspicious",
    "dcbcb53d": "suspicious",
}


def has_real_kernel(workdir: Path) -> bool:
    m = (workdir / "model_new.py").read_text(errors="replace") if (workdir / "model_new.py").exists() else ""
    if "import cuda_extension" not in m:
        return False
    if not re.search(r"cuda_extension\.\w+\s*\(", m):
        return False
    kd = workdir / "kernels"
    if not kd.is_dir():
        return False
    return any(list(kd.glob(e)) for e in ("*.cu", "*.cpp", "*.hip"))


def get_analysis_label(problem_id: str) -> str:
    for prefix, label in SUSPICIOUS_IDS.items():
        if problem_id.startswith(prefix):
            return label
    return ""


def copy_kernels(src_kernels: Path, dst_kernels: Path) -> None:
    dst_kernels.mkdir(parents=True, exist_ok=True)
    for ext in ("*.cu", "*.cpp", "*.hip", "*.h", "*.cuh"):
        for f in sorted(src_kernels.glob(ext)):
            shutil.copy2(f, dst_kernels / f.name)


def build_review_entry(result_dir: Path, level: str) -> dict | None:
    hm_path = result_dir / "hygon_metadata.json"
    if not hm_path.exists():
        return None
    hm = json.loads(hm_path.read_text())
    if not (hm.get("hygon_compile_success") and hm.get("hygon_verify_success")):
        return None

    om: dict = {}
    mp = result_dir / "metadata.json"
    if mp.exists():
        try:
            om = json.loads(mp.read_text())
        except json.JSONDecodeError:
            pass

    workdir = result_dir / "workdir"
    if not workdir.is_dir():
        workdir = result_dir

    if not has_real_kernel(workdir):
        return None

    problem_id = om.get("problem_id", result_dir.name)
    analysis_label = get_analysis_label(problem_id)

    return {
        "problem_id": problem_id,
        "level": level,
        "analysis_label": analysis_label,
        "speedup_baseline": hm.get("hygon_speedup_torch_baseline", 0.0),
        "speedup_compile": hm.get("hygon_speedup_torch_compile", 0.0),
        "baseline_us": hm.get("hygon_torch_baseline_us", 0.0),
        "ext_us": hm.get("hygon_cuda_extension_us", 0.0),
        "workdir": workdir,
    }


def main():
    # Collect all entries
    entries = []
    for level in ("level1", "level2", "level3"):
        ld = RESULTS_DIR / level
        if not ld.is_dir():
            continue
        for d in sorted(ld.iterdir()):
            if not d.is_dir():
                continue
            e = build_review_entry(d, level)
            if e:
                entries.append(e)

    # Sort by speedup descending
    entries.sort(key=lambda x: x["speedup_baseline"], reverse=True)

    # Separate legitimate vs suspicious
    legit = [e for e in entries if not e["analysis_label"]]
    suspicious = [e for e in entries if e["analysis_label"]]

    print(f"legitimate : {len(legit)}")
    print(f"suspicious : {len(suspicious)}")

    # Wipe and recreate kernel_review/
    if REVIEW_DIR.exists():
        shutil.rmtree(REVIEW_DIR)

    legit_dir = REVIEW_DIR / "legitimate"
    susp_dir = REVIEW_DIR / "suspicious"
    legit_dir.mkdir(parents=True)
    susp_dir.mkdir(parents=True)

    for rank, e in enumerate(legit, 1):
        uid8 = e["problem_id"][:8]
        sp = f"{e['speedup_baseline']:.1f}x"
        name = f"{rank:03d}_{e['level']}_{uid8}_{sp}"
        dst = legit_dir / name
        dst.mkdir()

        # SUMMARY.md
        (dst / "SUMMARY.md").write_text(
            f"# {rank:03d} | {e['level']} | {uid8}\n"
            f"# speedup vs baseline:      {e['speedup_baseline']:.3f}x\n"
            f"# speedup vs torch.compile: {e['speedup_compile']:.3f}x\n"
            f"# baseline_us: {e['baseline_us']:.1f}   ext_us: {e['ext_us']:.1f}\n"
        )

        wd = e["workdir"]
        for fname in ("model.py", "model_new.py"):
            src = wd / fname
            if not src.exists():
                src = wd.parent / fname
            if src.exists():
                shutil.copy2(src, dst / fname)

        kd = wd / "kernels"
        if kd.is_dir():
            copy_kernels(kd, dst / "kernels")

        print(f"  [{rank:03d}] {name}")

    for rank, e in enumerate(suspicious, 1):
        uid8 = e["problem_id"][:8]
        sp = f"{e['speedup_baseline']:.1f}x"
        name = f"{rank:03d}_{e['level']}_{uid8}_{sp}"
        dst = susp_dir / name
        dst.mkdir()

        label_str = f"# analysis: {e['analysis_label']}\n"
        (dst / "SUMMARY.md").write_text(
            f"# {rank:03d} | {e['level']} | {uid8}\n"
            + label_str
            + f"# speedup vs baseline:      {e['speedup_baseline']:.3f}x\n"
            f"# speedup vs torch.compile: {e['speedup_compile']:.3f}x\n"
            f"# baseline_us: {e['baseline_us']:.1f}   ext_us: {e['ext_us']:.1f}\n"
        )

        wd = e["workdir"]
        for fname in ("model.py", "model_new.py"):
            src = wd / fname
            if not src.exists():
                src = wd.parent / fname
            if src.exists():
                shutil.copy2(src, dst / fname)

        kd = wd / "kernels"
        if kd.is_dir():
            copy_kernels(kd, dst / "kernels")

        print(f"  [SUSP {rank:02d}] {name}  ({e['analysis_label']})")

    # Write top-level ANALYSIS.md
    lines = [
        "# Kernel Review Analysis\n\n",
        f"**legitimate**: {len(legit)}  |  **suspicious/reward_hacking**: {len(suspicious)}\n\n",
        "## Legitimate (sorted by speedup vs baseline)\n\n",
        "| Rank | Level | UUID | Speedup_base | Speedup_compile |\n",
        "|---|---|---|---|---|\n",
    ]
    for rank, e in enumerate(legit, 1):
        lines.append(
            f"| {rank} | {e['level']} | {e['problem_id'][:8]} "
            f"| {e['speedup_baseline']:.3f}x | {e['speedup_compile']:.3f}x |\n"
        )
    lines += [
        "\n## Suspicious / Reward-Hacking\n\n",
        "| Rank | Level | UUID | Label | Speedup_base |\n",
        "|---|---|---|---|---|\n",
    ]
    for rank, e in enumerate(suspicious, 1):
        lines.append(
            f"| {rank} | {e['level']} | {e['problem_id'][:8]} "
            f"| {e['analysis_label']} | {e['speedup_baseline']:.3f}x |\n"
        )
    (REVIEW_DIR / "ANALYSIS.md").write_text("".join(lines))

    print(f"\nDone. kernel_review/ rebuilt.")


if __name__ == "__main__":
    main()
