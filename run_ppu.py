#!/usr/bin/env python3
"""
Run compile -> verification -> profiling for every agent workdir under results/,
with a progress bar. Writes ppu_metadata.json next to each metadata.json.
"""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Optional progress bar: pip install tqdm
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

# Paths relative to this script (results/ and agent_workdir/ sit alongside run_ppu.py)
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
AGENT_WORKDIR = PROJECT_ROOT / "agent_workdir"


def find_result_dirs() -> list[Path]:
    """All directories under results/ that contain metadata.json."""
    out = []
    for p in RESULTS_DIR.rglob("metadata.json"):
        out.append(p.parent)
    return sorted(out, key=lambda p: str(p))


def get_model_py_path(result_dir: Path) -> Path | None:
    """model.py in result root or in result/workdir."""
    for candidate in (result_dir / "model.py", result_dir / "workdir" / "model.py"):
        if candidate.exists():
            return candidate
    return None


SYNCED_FILES = ("model.py", "model_new.py", "binding.cpp", "binding_registry.h")


def clean_workdir() -> None:
    """Remove previous result's artefacts so they don't leak into the next run."""
    for name in SYNCED_FILES:
        p = AGENT_WORKDIR / name
        if p.exists():
            p.unlink()
    for artefact in (AGENT_WORKDIR / "kernels", AGENT_WORKDIR / "build"):
        if artefact.exists():
            shutil.rmtree(artefact)
    so = AGENT_WORKDIR / "cuda_extension.so"
    if so.exists():
        so.unlink()


def copy_result_into_workdir(result_dir: Path) -> bool:
    """
    Clean agent_workdir, then copy result's model.py and workdir sources in.
    Returns False if no model.py found.
    """
    clean_workdir()

    model_src = get_model_py_path(result_dir)
    if not model_src:
        return False

    shutil.copy2(model_src, AGENT_WORKDIR / "model.py")

    workdir = result_dir / "workdir"
    if workdir.exists():
        for name in ("model_new.py", "binding.cpp", "binding_registry.h"):
            src = workdir / name
            if src.exists():
                shutil.copy2(src, AGENT_WORKDIR / name)
        kernels_src = workdir / "kernels"
        kernels_dst = AGENT_WORKDIR / "kernels"
        if kernels_src.exists():
            shutil.copytree(kernels_src, kernels_dst)

    return True


def run_cmd(cwd: Path, cmd: list[str], timeout: int | None = 300) -> tuple[int, str, str]:
    """Run command; return (returncode, stdout, stderr)."""
    r = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return r.returncode, r.stdout or "", r.stderr or ""


def run_compile() -> tuple[bool, float, str]:
    """Run utils/compile.sh in agent_workdir. Returns (success, time_sec, combined_output)."""
    code, out, err = run_cmd(AGENT_WORKDIR, ["bash", "utils/compile.sh"])
    combined = (out + "\n" + err).strip()
    # Parse "[TIME] Compilation took X.XXs"
    time_sec = 0.0
    for line in combined.splitlines():
        m = re.search(r"Compilation took ([\d.]+)", line)
        if m:
            time_sec = float(m.group(1))
            break
    return code == 0, time_sec, combined


def run_verification() -> tuple[bool, str]:
    """Run python3 -m utils.verification. Returns (success, combined_output)."""
    code, out, err = run_cmd(AGENT_WORKDIR, [sys.executable, "-m", "utils.verification"])
    combined = (out + "\n" + err).strip()
    return code == 0 and "verify success" in combined, combined


def run_profiling() -> tuple[bool, float, float, float, str]:
    """
    Run python3 -m utils.profiling. Returns (success, torch_us, compile_us, cuda_us, combined_output).
    """
    code, out, err = run_cmd(AGENT_WORKDIR, [sys.executable, "-m", "utils.profiling"])
    combined = (out + "\n" + err).strip()
    torch_us = compile_us = cuda_us = 0.0
    # "Torch Baseline: X.XXXus, Torch Compile: Y.YYYus, CUDA Extension: Z.ZZZus"
    m = re.search(
        r"Torch Baseline:\s*([\d.]+)us.*Torch Compile:\s*([\d.]+)us.*CUDA Extension:\s*([\d.]+)us",
        combined,
        re.DOTALL,
    )
    if m:
        torch_us, compile_us, cuda_us = float(m.group(1)), float(m.group(2)), float(m.group(3))
    return code == 0 and (torch_us > 0 or cuda_us > 0), torch_us, compile_us, cuda_us, combined


def load_metadata(result_dir: Path) -> dict:
    """Load metadata.json; return {} if missing or invalid."""
    p = result_dir / "metadata.json"
    if not p.exists():
        return {}
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def build_ppu_metadata(
    result_dir: Path,
    meta: dict,
    compile_ok: bool,
    compile_time_sec: float,
    verify_ok: bool,
    torch_baseline_us: float,
    torch_compile_us: float,
    cuda_extension_us: float,
) -> dict:
    """Build ppu_metadata dict (same shape as metadata + PPU run fields)."""
    out = dict(meta)
    out["ppu_compile_success"] = compile_ok
    out["ppu_compile_time_sec"] = round(compile_time_sec, 4)
    out["ppu_verify_success"] = verify_ok
    out["ppu_torch_baseline_us"] = round(torch_baseline_us, 4)
    out["ppu_torch_compile_us"] = round(torch_compile_us, 4)
    out["ppu_cuda_extension_us"] = round(cuda_extension_us, 4)
    if cuda_extension_us > 0:
        out["ppu_speedup_torch_baseline"] = round(torch_baseline_us / cuda_extension_us, 6)
        out["ppu_speedup_torch_compile"] = round(torch_compile_us / cuda_extension_us, 6)
    return out


def process_one(result_dir: Path) -> dict | None:
    """
    Sync result into agent_workdir, run compile/verify/profile, return ppu_metadata dict.
    Returns None if no model.py or processing should be skipped.
    """
    if not copy_result_into_workdir(result_dir):
        return None

    compile_ok, compile_time_sec, _ = run_compile()
    if not compile_ok:
        verify_ok = False
        torch_us, compile_us, cuda_us = 0.0, 0.0, 0.0
    else:
        verify_ok, _ = run_verification()
        _, torch_us, compile_us, cuda_us, _ = run_profiling()

    meta = load_metadata(result_dir)
    return build_ppu_metadata(
        result_dir,
        meta,
        compile_ok,
        compile_time_sec,
        verify_ok,
        torch_us,
        compile_us,
        cuda_us,
    )


def main() -> int:
    if not AGENT_WORKDIR.is_dir():
        print(f"Agent workdir not found: {AGENT_WORKDIR}", file=sys.stderr)
        return 1
    if not (AGENT_WORKDIR / "utils" / "compile.sh").exists():
        print("utils/compile.sh not found in agent_workdir", file=sys.stderr)
        return 1

    result_dirs = find_result_dirs()
    if not result_dirs:
        print("No result dirs (metadata.json) found under results/")
        return 0

    iterator = tqdm(result_dirs, desc="PPU", unit="result") if tqdm else result_dirs
    written = 0
    skipped = 0

    for result_dir in iterator:
        if tqdm:
            iterator.set_postfix_str(str(result_dir.relative_to(RESULTS_DIR)))
        ppu = process_one(result_dir)
        if ppu is None:
            skipped += 1
            continue
        out_path = result_dir / "ppu_metadata.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(ppu, f, indent=4, ensure_ascii=False)
        written += 1

    print(f"Done: wrote ppu_metadata.json for {written} results, skipped {skipped} (no model.py).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
