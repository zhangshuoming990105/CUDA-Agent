#!/usr/bin/env python3
"""
Run compile -> verification -> profiling for every result directory under results/,
by cd into each result's own workdir. Targeting Hygon K100 (DCU) environment.
Writes hygon_metadata.json next to each metadata.json.

Each GPU runs at most ONE task at a time: we create N permanent worker threads,
each hard-bound to one GPU (via HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES).
Tasks are dispatched via a thread-safe queue to these workers.

Usage:
    python3 run_hygon.py                        # all levels, 8 workers
    python3 run_hygon.py --level level1
    python3 run_hygon.py --level level1 --limit 10
    python3 run_hygon.py --skip-existing        # skip already-done results
    python3 run_hygon.py --skip-compile         # skip compile when .so exists
    python3 run_hygon.py --workers 4            # use 4 GPUs (GPU 0-3)
"""

import argparse
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"

MAX_ERROR_LEN = 3000

# Sentinel value to signal a worker to exit
_STOP = object()


def parse_args():
    parser = argparse.ArgumentParser(description="Batch eval on Hygon K100 (DCU)")
    parser.add_argument("--level", type=str, default=None,
                        help="Only run a specific level, e.g. level1")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max number of results to process")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip results that already have hygon_metadata.json")
    parser.add_argument("--skip-compile", action="store_true",
                        help="Skip compilation when cuda_extension.so already exists in workdir")
    parser.add_argument("--workers", type=int, default=8,
                        help="Number of parallel GPU workers (default: 8, one per GPU)")
    parser.add_argument("--gpus", type=str, default=None,
                        help="Comma-separated GPU IDs to use, e.g. '1,2,3,4,5,6,7'. "
                             "Overrides --workers if specified.")
    parser.add_argument("--timeout", type=int, default=600,
                        help="Per-command timeout in seconds (default: 600)")
    return parser.parse_args()


def find_result_dirs(level: str | None = None) -> list[Path]:
    """All directories under results/ (optionally filtered by level) that contain metadata.json."""
    search_root = RESULTS_DIR / level if level else RESULTS_DIR
    if not search_root.exists():
        return []
    out = []
    for p in search_root.rglob("metadata.json"):
        out.append(p.parent)
    return sorted(out, key=lambda p: str(p))


def run_cmd(cwd: Path, cmd: list[str], timeout: int,
            gpu_id: int) -> tuple[int, str, str]:
    """Run a subprocess pinned to gpu_id via HIP_VISIBLE_DEVICES."""
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = str(gpu_id)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                           timeout=timeout, env=env)
        return r.returncode, r.stdout or "", r.stderr or ""
    except subprocess.TimeoutExpired:
        return -1, "", f"Command timed out after {timeout}s"
    except Exception as e:
        return -1, "", str(e)


def truncate(text: str, limit: int = MAX_ERROR_LEN) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "\n...[truncated]...\n" + text[-half:]


def run_compile(cwd: Path, timeout: int, gpu_id: int) -> tuple[bool, float, str]:
    code, out, err = run_cmd(cwd, ["bash", "utils/compile.sh"], timeout, gpu_id)
    combined = (out + "\n" + err).strip()
    time_sec = 0.0
    for line in combined.splitlines():
        m = re.search(r"Compilation took ([\d.]+)", line)
        if m:
            time_sec = float(m.group(1))
            break
    return code == 0, time_sec, combined


def run_verification(cwd: Path, timeout: int, gpu_id: int) -> tuple[bool, str]:
    code, out, err = run_cmd(
        cwd, [sys.executable, "-m", "utils.verification"], timeout, gpu_id)
    combined = (out + "\n" + err).strip()
    return code == 0 and "verify success" in combined, combined


def run_profiling(cwd: Path, timeout: int,
                  gpu_id: int) -> tuple[bool, float, float, float, str]:
    code, out, err = run_cmd(
        cwd, [sys.executable, "-m", "utils.profiling"], timeout, gpu_id)
    combined = (out + "\n" + err).strip()
    torch_us = compile_us = cuda_us = 0.0
    m = re.search(
        r"Torch Baseline:\s*([\d.]+)us.*Torch Compile:\s*([\d.]+)us.*CUDA Extension:\s*([\d.]+)us",
        combined, re.DOTALL,
    )
    if m:
        torch_us, compile_us, cuda_us = float(m.group(1)), float(m.group(2)), float(m.group(3))
    return code == 0 and (torch_us > 0 or cuda_us > 0), torch_us, compile_us, cuda_us, combined


def load_metadata(result_dir: Path) -> dict:
    p = result_dir / "metadata.json"
    if not p.exists():
        return {}
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def build_hygon_metadata(
    meta: dict,
    compile_ok: bool,
    compile_time_sec: float,
    verify_ok: bool,
    torch_baseline_us: float,
    torch_compile_us: float,
    cuda_extension_us: float,
    compile_error: str | None,
    verify_error: str | None,
    profiling_error: str | None,
) -> dict:
    out = dict(meta)
    out["hygon_compile_success"] = compile_ok
    out["hygon_compile_time_sec"] = round(compile_time_sec, 4)
    out["hygon_verify_success"] = verify_ok
    out["hygon_torch_baseline_us"] = round(torch_baseline_us, 4)
    out["hygon_torch_compile_us"] = round(torch_compile_us, 4)
    out["hygon_cuda_extension_us"] = round(cuda_extension_us, 4)

    if cuda_extension_us > 0:
        out["hygon_speedup_torch_baseline"] = round(torch_baseline_us / cuda_extension_us, 6)
        out["hygon_speedup_torch_compile"] = round(torch_compile_us / cuda_extension_us, 6)

    if compile_error:
        out["hygon_compile_error"] = truncate(compile_error)
    if verify_error:
        out["hygon_verify_error"] = truncate(verify_error)
    if profiling_error:
        out["hygon_profiling_error"] = truncate(profiling_error)

    return out


def process_one(result_dir: Path, timeout: int, skip_compile: bool,
                gpu_id: int) -> dict | None:
    """Run compile/verify/profile for one result dir, pinned to gpu_id."""
    workdir = result_dir / "workdir"
    cwd = workdir if workdir.is_dir() else result_dir

    if not (cwd / "utils" / "compile.sh").exists():
        return None

    compile_error = verify_error = profiling_error = None

    so_exists = (cwd / "cuda_extension.so").exists()
    if skip_compile and so_exists:
        compile_ok, compile_time_sec = True, 0.0
    else:
        compile_ok, compile_time_sec, compile_out = run_compile(cwd, timeout, gpu_id)
        if not compile_ok:
            compile_error = compile_out

    if not compile_ok:
        verify_ok = False
        torch_us = compile_us = cuda_us = 0.0
    else:
        verify_ok, verify_out = run_verification(cwd, timeout, gpu_id)
        if not verify_ok:
            verify_error = verify_out

        prof_ok, torch_us, compile_us, cuda_us, prof_out = run_profiling(
            cwd, timeout, gpu_id)
        if not prof_ok:
            profiling_error = prof_out

    meta = load_metadata(result_dir)
    return build_hygon_metadata(
        meta, compile_ok, compile_time_sec, verify_ok,
        torch_us, compile_us, cuda_us,
        compile_error, verify_error, profiling_error,
    )


def gpu_worker(gpu_id: int, task_queue: "queue.Queue[Path | object]",
               args, stats: dict, stats_lock: threading.Lock,
               pbar, pbar_lock: threading.Lock,
               results_dir: Path) -> None:
    """
    Permanent worker thread for gpu_id.
    Pulls tasks from task_queue one at a time, processes them, writes output.
    Each GPU runs exactly one task at a time.
    """
    while True:
        item = task_queue.get()
        if item is _STOP:
            task_queue.task_done()
            break

        result_dir: Path = item
        label = str(result_dir.relative_to(results_dir))

        hygon = process_one(result_dir, args.timeout,
                            skip_compile=args.skip_compile,
                            gpu_id=gpu_id)

        if hygon is not None:
            out_path = result_dir / "hygon_metadata.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(hygon, f, indent=4, ensure_ascii=False)

            with stats_lock:
                stats["written"] += 1
                if hygon["hygon_compile_success"]:
                    stats["compile_pass"] += 1
                else:
                    stats["compile_fail"] += 1
                if hygon["hygon_verify_success"]:
                    stats["verify_pass"] += 1
                else:
                    stats["verify_fail"] += 1
        else:
            with stats_lock:
                stats["skipped"] += 1

        if pbar is not None:
            with pbar_lock:
                # show level + first 8 chars of uuid, e.g. "GPU3 level1/04f69595"
                short = label[:20]
                pbar.set_postfix_str(f"GPU{gpu_id} {short}")
                pbar.update(1)

        task_queue.task_done()


def main() -> int:
    args = parse_args()
    result_dirs = find_result_dirs(level=args.level)
    if not result_dirs:
        print(f"No result dirs found under results/{args.level or ''}")
        return 0

    if args.skip_existing:
        before = len(result_dirs)
        result_dirs = [d for d in result_dirs if not (d / "hygon_metadata.json").exists()]
        print(f"Skipping {before - len(result_dirs)} already-processed results")

    if args.limit:
        result_dirs = result_dirs[:args.limit]

    total = len(result_dirs)

    if args.gpus:
        gpu_ids = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    else:
        gpu_ids = list(range(args.workers))
    gpu_ids = gpu_ids[:total]  # don't create more workers than tasks
    num_workers = len(gpu_ids)

    print(f"Processing {total} results with {num_workers} GPU workers "
          f"(GPUs: {gpu_ids}, timeout={args.timeout}s per command)")
    print(f"Each GPU runs ONE task at a time.")

    stats = {"written": 0, "skipped": 0,
             "compile_pass": 0, "compile_fail": 0,
             "verify_pass": 0, "verify_fail": 0}
    stats_lock = threading.Lock()

    pbar = tqdm(total=total, desc="Progress", unit="result",
                dynamic_ncols=True) if tqdm else None
    pbar_lock = threading.Lock()

    task_queue: queue.Queue = queue.Queue()

    # Enqueue all tasks
    for d in result_dirs:
        task_queue.put(d)
    # Enqueue stop sentinels (one per worker)
    for _ in range(num_workers):
        task_queue.put(_STOP)

    wall_start = time.time()

    # Spawn one thread per GPU
    threads = []
    for gpu_id in gpu_ids:
        t = threading.Thread(
            target=gpu_worker,
            args=(gpu_id, task_queue, args, stats, stats_lock, pbar, pbar_lock, RESULTS_DIR),
            name=f"GPU-{gpu_id}",
            daemon=True,
        )
        t.start()
        threads.append(t)

    # Wait for all tasks to be processed
    task_queue.join()
    for t in threads:
        t.join()

    if pbar:
        pbar.close()

    elapsed = time.time() - wall_start
    minutes = int(elapsed // 60)
    seconds = elapsed % 60

    print(f"\n{'=' * 60}")
    print(f"Done in {minutes}m {seconds:.1f}s")
    print(f"  Written:  {stats['written']}")
    print(f"  Skipped:  {stats['skipped']} (no workdir/compile.sh)")
    print(f"  Compile:  {stats['compile_pass']} pass / {stats['compile_fail']} fail")
    print(f"  Verify:   {stats['verify_pass']} pass / {stats['verify_fail']} fail")
    print(f"{'=' * 60}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
