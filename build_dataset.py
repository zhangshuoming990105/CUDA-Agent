#!/usr/bin/env python3
"""
Build a HuggingFace dataset from Hygon K100 benchmark results.

Splits:
  - verified:       compile + verify both passed (with profiling data)
  - compile_failed: compilation failed on Hygon K100
  - verify_failed:  compiled but verification failed

Push to: mistral0105/hygon_cuda_agent
"""

import json
import os
import sys
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Value

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"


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


def classify_compile_error(error_text: str, compilation_log: str = "") -> str:
    """Classify compile error into a category using both error text and log."""
    combined = error_text + "\n" + compilation_log
    if not combined.strip():
        return "unknown"
    if "build/forced_compile/lock" in combined:
        return "lock_file_missing"
    if "binding_registry.h: No such file" in combined:
        return "binding_registry_path"
    if ".shape" in combined and "no member" in combined:
        return "tensor_shape_api"
    if "cudnn.h" in combined:
        return "cudnn_missing"
    if "half.h" in combined:
        return "half_h_missing"
    if "cooperative_groups" in combined:
        return "cooperative_groups"
    if '"rcp"' in combined and "identifier" in combined:
        return "rcp_undefined"
    if "FLT_MAX" in combined:
        return "FLT_MAX_undefined"
    if "wmma" in combined or "mma.h" in combined:
        return "wmma_tensor_core"
    if "__shfl" in combined:
        return "warp_shuffle"
    if ("blockIdx" in combined or "threadIdx" in combined) and "not declared" in combined:
        return "cuda_builtins_in_cpp"
    if "cudaFloatMode" in combined:
        return "cuda_tf32_api"
    if "use_fast_math" in combined:
        return "use_fast_math_flag"
    if "register name" in combined:
        return "inline_asm"
    if "cublasGet" in combined or "cublas" in combined.lower():
        return "cublas_api"
    if "no matching function" in combined:
        return "api_mismatch"
    if "undeclared" in combined or "undefined" in combined or "not declared" in combined:
        return "symbol_undefined"
    if "No source files" in combined:
        return "no_source_files"
    return "other_compile_error"


def build_sample(result_dir: Path, level: str) -> dict | None:
    """Build one dataset sample from a result directory."""
    hygon_meta_path = result_dir / "hygon_metadata.json"
    if not hygon_meta_path.exists():
        return None

    hygon_meta = json.loads(hygon_meta_path.read_text(encoding="utf-8"))
    orig_meta = {}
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

    return {
        "problem_id": orig_meta.get("problem_id", result_dir.name),
        "level": level,
        "model_py": read_file(workdir / "model.py") or read_file(result_dir / "model.py") or "",
        "model_new_py": read_file(workdir / "model_new.py") or "",
        "binding_cpp": read_file(workdir / "binding.cpp") or "",
        "binding_registry_h": read_file(workdir / "binding_registry.h") or "",
        "kernel_files": json.dumps(kernel_files, ensure_ascii=False),
        "compilation_log": compile_log or "",
        "metadata_json": json.dumps(orig_meta, ensure_ascii=False),
        "hygon_metadata_json": json.dumps(hygon_meta, ensure_ascii=False),
        "hygon_compile_success": hygon_meta.get("hygon_compile_success", False),
        "hygon_verify_success": hygon_meta.get("hygon_verify_success", False),
        "hygon_compile_time_sec": hygon_meta.get("hygon_compile_time_sec", 0.0),
        "hygon_torch_baseline_us": hygon_meta.get("hygon_torch_baseline_us", 0.0),
        "hygon_torch_compile_us": hygon_meta.get("hygon_torch_compile_us", 0.0),
        "hygon_cuda_extension_us": hygon_meta.get("hygon_cuda_extension_us", 0.0),
        "hygon_speedup_vs_baseline": hygon_meta.get("hygon_speedup_torch_baseline", 0.0),
        "hygon_speedup_vs_compile": hygon_meta.get("hygon_speedup_torch_compile", 0.0),
        "hygon_compile_error": compile_error,
        "hygon_error_category": error_category,
        "hygon_verify_error": hygon_meta.get("hygon_verify_error", ""),
    }


def main():
    verified = []
    compile_failed = []
    verify_failed = []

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
            if sample["hygon_verify_success"]:
                verified.append(sample)
            elif sample["hygon_compile_success"]:
                verify_failed.append(sample)
            else:
                compile_failed.append(sample)

    print(f"verified:       {len(verified)}")
    print(f"compile_failed: {len(compile_failed)}")
    print(f"verify_failed:  {len(verify_failed)}")

    ds_dict = DatasetDict({
        "verified": Dataset.from_list(verified),
        "compile_failed": Dataset.from_list(compile_failed),
        "verify_failed": Dataset.from_list(verify_failed),
    })

    print(f"\nDataset: {ds_dict}")

    repo_id = "mistral0105/hygon_cuda_agent"
    print(f"\nPushing to {repo_id} ...")
    ds_dict.push_to_hub(repo_id, private=False)
    print("Done!")


if __name__ == "__main__":
    main()
