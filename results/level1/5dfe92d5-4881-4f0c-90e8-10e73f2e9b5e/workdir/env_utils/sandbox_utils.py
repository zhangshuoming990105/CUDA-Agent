import json
import os
import time
import requests
import random
from bytedance import servicediscovery
from typing import *

KernelLangType = Literal['cuda', 'triton']

# 这两个参数还得对齐

# Fetch 相关
CUDA_SANDBOX_FETCH_WAIT_TIME = 3000
CUDA_SANDBOX_FETCH_ATTEMPT = 1000000 # bounded by wait time
FETCH_RESULT_TIMEOUT = 30.0

CUDA_SANDBOX_COMPILE_TIMEOUT = 120
CUDA_SANDBOX_RUN_TIMEOUT = 60
CUDA_SANDBOX_MAX_ATTEMPT = 5

SEND_TASK_TIMEOUT = 30.0

# Endpoint 相关
GET_CUDA_ENDPOINT_TIMEOUT = 30
GET_CUDA_ENDPOINT_ATTEMPT = 30
GET_CUDA_ENDPOINT_SERVICE_TIMEOUT = 300.0

CUDA_SANDBOX_ENDPOINT_CACHE_FILE = "/var/log/env_stats/cuda_sandbox_endpoint_cache.json"
CUDA_SANDBOX_REQUEST_STATS_FILE = "/var/log/env_stats/cuda_sandbox_request_stats.json"
SCORING_FILE = "/var/log/env_stats/scoring.jsonl"

def _load_request_stats():
    try:
        with open(CUDA_SANDBOX_REQUEST_STATS_FILE, "r") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return data
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError:
        return {}
    return {}


def _save_request_stats(stats_data: dict):
    os.makedirs(os.path.dirname(CUDA_SANDBOX_REQUEST_STATS_FILE), exist_ok=True)
    tmp_path = CUDA_SANDBOX_REQUEST_STATS_FILE + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(stats_data, f, indent=2)
    os.replace(tmp_path, CUDA_SANDBOX_REQUEST_STATS_FILE)


def _is_timeout_exception(exc: BaseException) -> bool:
    if isinstance(exc, requests.exceptions.Timeout):
        return True
    if isinstance(exc, TimeoutError):
        return True
    msg = str(exc).lower()
    return ("timeout" in msg) or ("timed out" in msg)


def _record_request_stat(request_name: str, outcome: str, inc_total: bool = True, elapsed_s: Optional[float] = None):
    try:
        stats = _load_request_stats()
        if stats.get("schema_version") != 2:
            stats = {"schema_version": 2, "requests": {}}
        requests_stats = stats.setdefault("requests", {})
        req = requests_stats.setdefault(
            request_name,
            {"total": 0, "success": 0, "timeout": 0, "error": 0, "elapsed_s_list": []},
        )
        if inc_total:
            req["total"] = int(req.get("total", 0)) + 1
            if elapsed_s is not None:
                elapsed_s_list = req.get("elapsed_s_list")
                if not isinstance(elapsed_s_list, list):
                    elapsed_s_list = []
                elapsed_s_list.append(float(elapsed_s))
                req["elapsed_s_list"] = elapsed_s_list
        if outcome not in req:
            req[outcome] = 0
        req[outcome] = int(req.get(outcome, 0)) + 1
        # human readable time
        stats["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        _save_request_stats(stats)
    except Exception:
        return


def _record_request_outcome(request_name: str, outcome: str, elapsed_s: float):
    _record_request_stat(request_name, outcome, inc_total=True, elapsed_s=elapsed_s)


def _load_endpoint_cache():
    try:
        with open(CUDA_SANDBOX_ENDPOINT_CACHE_FILE, "r") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return data
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError:
        return {}
    return {}


def _save_endpoint_cache(cache_data: dict):
    with open(CUDA_SANDBOX_ENDPOINT_CACHE_FILE, "w") as f:
        json.dump(cache_data, f, indent=2)

def _resolve_cuda_sandbox_endpoint(cuda_sandbox_psm):
    if cuda_sandbox_psm.startswith('http://'):
        return cuda_sandbox_psm

    vdcs = ["maliva", "useast3", "useast4", "NOT_A_REAL_VDC"]
    vdcs = ["NOT_A_REAL_VDC"]
    sd_result = None
    while vdcs:
        vdc = random.choice(vdcs)
        vdcs.remove(vdc)
        if vdc == "NOT_A_REAL_VDC":
            psm = cuda_sandbox_psm
        else:
            psm = f"{cuda_sandbox_psm}.service.{vdc}"
        try:
            sd_result = servicediscovery.get_one(psm, timeout=GET_CUDA_ENDPOINT_SERVICE_TIMEOUT, address_family="v6")
            break
        except ConnectionRefusedError as e:
            raise e
        except servicediscovery.ServiceDiscoveryError as e:
            if not vdcs:
                raise e

    host = f"[{sd_result['Host']}]" if ':' in sd_result['Host'] else sd_result['Host']
    port = sd_result["Port"]
    return f"http://{host}:{port}"


def get_cuda_sandbox_endpoint(cuda_sandbox_psm):
    start_time = time.perf_counter()
    cache_data = _load_endpoint_cache()
    endpoint = cache_data.get(cuda_sandbox_psm)
    cache_hit = endpoint is not None

    if endpoint is None:
        endpoint = _resolve_cuda_sandbox_endpoint(cuda_sandbox_psm)

    if cache_data.get(cuda_sandbox_psm) != endpoint:
        cache_data[cuda_sandbox_psm] = endpoint
        _save_endpoint_cache(cache_data)

    elapsed_s = time.perf_counter() - start_time
    # print(f"get_cuda_sandbox_endpoint elapsed_s={elapsed_s:.6f} cache_hit={cache_hit}")
    return endpoint
