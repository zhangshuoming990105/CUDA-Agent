#!/usr/bin/env python3
"""
Build a HuggingFace dataset from Hygon K100 benchmark results.

Splits:
  - kernel_legitimate:   verified + real custom kernel + not suspicious
  - kernel_suspicious:   verified + real custom kernel + suspicious / reward-hacking
  - non_kernel_verified: verified but no genuine custom kernel call
  - failed:              compile_failed OR verify_failed

Push to: mistral0105/hygon_cuda_agent
"""

import json
import re
import statistics
from pathlib import Path

from datasets import Dataset, DatasetDict

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"

# ── Manually reviewed suspicious / reward-hacking problem IDs ──────────────
# Each entry: (problem_id_prefix_8, label)
_SUSPICIOUS_IDS: dict[str, str] = {
    "a3a7d45b": "reward_hacking",   # 001 – returns hardcoded zero tensor
    "4ab4fae7": "suspicious",        # 010 – h0/c0 init changed randn→zeros
    "9ef0d244": "suspicious",        # 032 – BN(Wx)+b instead of BN(Wx+b)
    "023a0632": "suspicious",        # 036 – training BN replaced with running stats
    "00b36d79": "suspicious",        # 042 – training BN replaced with running stats
    "b8da387f": "suspicious",        # 048 – training BN replaced with running stats
    "dcbcb53d": "suspicious",        # 055 – dropout silently dropped
}


def _get_analysis_label(problem_id: str) -> str | None:
    """Return analysis label if problem_id matches a reviewed suspicious case."""
    for prefix, label in _SUSPICIOUS_IDS.items():
        if problem_id.startswith(prefix):
            return label
    return None


# ── File helpers ───────────────────────────────────────────────────────────

def read_file(path: Path) -> str | None:
    if path.exists():
        return path.read_text(encoding="utf-8", errors="replace")
    return None


def collect_kernel_files(kernels_dir: Path) -> dict[str, str]:
    """Collect all source files in kernels/ as {filename: content}."""
    if not kernels_dir.is_dir():
        return {}
    out = {}
    for ext in ("*.cu", "*.cpp", "*.hip", "*.h", "*.cuh"):
        for p in sorted(kernels_dir.glob(ext)):
            out[p.name] = p.read_text(encoding="utf-8", errors="replace")
    return out


def has_real_kernel(workdir: Path) -> bool:
    """
    Strict check: model_new.py must import cuda_extension, call at least one
    cuda_extension.xxx() function, AND kernels/ must contain at least one source file.
    """
    model_new = read_file(workdir / "model_new.py") or ""
    if "import cuda_extension" not in model_new:
        return False
    if not re.search(r"cuda_extension\.\w+\s*\(", model_new):
        return False
    kernels_dir = workdir / "kernels"
    if not kernels_dir.is_dir():
        return False
    for ext in ("*.cu", "*.cpp", "*.hip"):
        if any(kernels_dir.glob(ext)):
            return True
    return False


# ── Error classification ───────────────────────────────────────────────────

def classify_compile_error(error_text: str, compilation_log: str = "") -> str:
    combined = error_text + "\n" + compilation_log
    if not combined.strip():
        return "unknown"
    checks = [
        ("build/forced_compile/lock",               "lock_file_missing"),
        ("binding_registry.h: No such file",        "binding_registry_path"),
        (".shape",                                  "tensor_shape_api"),
        ("cudnn.h",                                 "cudnn_missing"),
        ("half.h",                                  "half_h_missing"),
        ("cooperative_groups",                      "cooperative_groups"),
        ('"rcp"',                                   "rcp_undefined"),
        ("FLT_MAX",                                 "FLT_MAX_undefined"),
        ("wmma",                                    "wmma_tensor_core"),
        ("__shfl",                                  "warp_shuffle"),
        ("cudaFloatMode",                           "cuda_tf32_api"),
        ("use_fast_math",                           "use_fast_math_flag"),
        ("register name",                           "inline_asm"),
        ("cublasGet",                               "cublas_api"),
        ("no matching function",                    "api_mismatch"),
        ("No source files",                         "no_source_files"),
    ]
    for needle, label in checks:
        if needle in combined:
            return label
    if "undeclared" in combined or "undefined" in combined or "not declared" in combined:
        return "symbol_undefined"
    if ("blockIdx" in combined or "threadIdx" in combined) and "not declared" in combined:
        return "cuda_builtins_in_cpp"
    if "cublas" in combined.lower():
        return "cublas_api"
    return "other_compile_error"


# ── Sample builder ─────────────────────────────────────────────────────────

def build_sample(result_dir: Path, level: str) -> dict | None:
    hygon_meta_path = result_dir / "hygon_metadata.json"
    if not hygon_meta_path.exists():
        return None

    hygon_meta = json.loads(hygon_meta_path.read_text(encoding="utf-8"))
    orig_meta: dict = {}
    meta_path = result_dir / "metadata.json"
    if meta_path.exists():
        try:
            orig_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    workdir = result_dir / "workdir"
    if not workdir.is_dir():
        workdir = result_dir

    kernel_files = collect_kernel_files(workdir / "kernels")
    compile_log = read_file(workdir / "compilation_full.log")
    compile_error = hygon_meta.get("hygon_compile_error", "")
    error_category = (
        classify_compile_error(compile_error, compile_log or "")
        if not hygon_meta.get("hygon_compile_success") else ""
    )

    problem_id = orig_meta.get("problem_id", result_dir.name)
    analysis_label = _get_analysis_label(problem_id) or ""

    return {
        "problem_id":                  problem_id,
        "level":                       level,
        "has_real_kernel":             has_real_kernel(workdir),
        "analysis_label":              analysis_label,   # "reward_hacking"|"suspicious"|""
        "model_py":                    read_file(workdir / "model.py") or read_file(result_dir / "model.py") or "",
        "model_new_py":                read_file(workdir / "model_new.py") or "",
        "binding_cpp":                 read_file(workdir / "binding.cpp") or "",
        "binding_registry_h":          read_file(workdir / "binding_registry.h") or "",
        "kernel_files":                json.dumps(kernel_files, ensure_ascii=False),
        "compilation_log":             compile_log or "",
        "metadata_json":               json.dumps(orig_meta, ensure_ascii=False),
        "hygon_metadata_json":         json.dumps(hygon_meta, ensure_ascii=False),
        "hygon_compile_success":       hygon_meta.get("hygon_compile_success", False),
        "hygon_verify_success":        hygon_meta.get("hygon_verify_success", False),
        "hygon_compile_time_sec":      hygon_meta.get("hygon_compile_time_sec", 0.0),
        "hygon_torch_baseline_us":     hygon_meta.get("hygon_torch_baseline_us", 0.0),
        "hygon_torch_compile_us":      hygon_meta.get("hygon_torch_compile_us", 0.0),
        "hygon_cuda_extension_us":     hygon_meta.get("hygon_cuda_extension_us", 0.0),
        "hygon_speedup_vs_baseline":   hygon_meta.get("hygon_speedup_torch_baseline", 0.0),
        "hygon_speedup_vs_compile":    hygon_meta.get("hygon_speedup_torch_compile", 0.0),
        "hygon_compile_error":         compile_error,
        "hygon_error_category":        error_category,
        "hygon_verify_error":          hygon_meta.get("hygon_verify_error", ""),
    }


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    kernel_legitimate = []
    kernel_suspicious = []
    non_kernel_verified = []
    failed = []

    for level in ["level1", "level2", "level3"]:
        level_dir = RESULTS_DIR / level
        if not level_dir.is_dir():
            continue
        for d in sorted(level_dir.iterdir()):
            if not d.is_dir():
                continue
            sample = build_sample(d, level)
            if sample is None:
                continue

            if not (sample["hygon_compile_success"] and sample["hygon_verify_success"]):
                failed.append(sample)
            elif sample["has_real_kernel"]:
                if sample["analysis_label"] in ("reward_hacking", "suspicious"):
                    kernel_suspicious.append(sample)
                else:
                    kernel_legitimate.append(sample)
            else:
                non_kernel_verified.append(sample)

    # Sort kernel_legitimate by speedup descending
    kernel_legitimate.sort(key=lambda x: x["hygon_speedup_vs_baseline"], reverse=True)
    kernel_suspicious.sort(key=lambda x: x["hygon_speedup_vs_baseline"], reverse=True)

    # ── Print stats ────────────────────────────────────────────────────────
    print(f"{'='*70}")
    print(f"kernel_legitimate  : {len(kernel_legitimate)}")
    print(f"kernel_suspicious  : {len(kernel_suspicious)}")
    print(f"non_kernel_verified: {len(non_kernel_verified)}")
    print(f"failed             : {len(failed)}")
    print(f"{'='*70}")

    print(f"\nKernel-legitimate results (sorted by speedup vs baseline):")
    print(f"{'#':<4} {'level':<8} {'uuid':<10} {'baseline_us':>12} {'ext_us':>12} {'spdup_base':>11} {'spdup_cmp':>10}")
    print("-" * 70)
    for i, s in enumerate(kernel_legitimate, 1):
        print(f"{i:<4} {s['level']:<8} {s['problem_id'][:8]:<10} "
              f"{s['hygon_torch_baseline_us']:>12.1f} {s['hygon_cuda_extension_us']:>12.1f} "
              f"{s['hygon_speedup_vs_baseline']:>11.3f}x {s['hygon_speedup_vs_compile']:>9.3f}x")

    sb = [s["hygon_speedup_vs_baseline"] for s in kernel_legitimate]
    print(f"\nMedian speedup vs baseline: {statistics.median(sb):.3f}x")
    print(f"Mean   speedup vs baseline: {statistics.mean(sb):.3f}x")
    print(f"Beats baseline  (>1.0x)  : {sum(1 for v in sb if v > 1.0)} / {len(sb)}")

    print(f"\nKernel-suspicious / reward-hacking results:")
    for s in kernel_suspicious:
        print(f"  [{s['analysis_label']}] {s['problem_id'][:8]}  {s['hygon_speedup_vs_baseline']:.1f}x")

    # ── Build and push ─────────────────────────────────────────────────────
    ds_dict = DatasetDict({
        "kernel_legitimate":   Dataset.from_list(kernel_legitimate),
        "kernel_suspicious":   Dataset.from_list(kernel_suspicious),
        "non_kernel_verified": Dataset.from_list(non_kernel_verified),
        "failed":              Dataset.from_list(failed),
    })

    print(f"\nDataset:\n{ds_dict}")

    repo_id = "mistral0105/hygon_cuda_agent"
    print(f"\nPushing to {repo_id} ...")
    ds_dict.push_to_hub(repo_id, private=False)
    print("Done!")


if __name__ == "__main__":
    main()
