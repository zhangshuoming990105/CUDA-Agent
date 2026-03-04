import json
import os
import base64
import shutil
import tempfile
import uuid
import time
import requests
import argparse
import sys
import random
from functools import cache
from omegaconf import OmegaConf
from env_utils.parsing import _parse_sandbox_result
from bytedance import servicediscovery
from tenacity import retry, stop_after_attempt, stop_after_delay, wait_chain, wait_fixed, wait_random, retry_if_exception_type
from typing import *
from env_utils.sandbox_utils import _is_timeout_exception, _load_request_stats, _save_request_stats, _record_request_outcome, get_cuda_sandbox_endpoint
from env_utils.sandbox_utils import *

class ResultNotReady(Exception):
    pass


class NotCode200(Exception):
    pass


def to_b64_encoded_str(text):
    return base64.b64encode(text.encode('utf-8')).decode('utf-8')

def binary_to_b64_encoded_str(binary_data):
    return base64.b64encode(binary_data).decode('utf-8')

def dir_to_zip_b64_encoded_str(dir_path: str) -> Optional[str]:
    if not dir_path or (not os.path.isdir(dir_path)):
        return None

    with tempfile.TemporaryDirectory(prefix="workdir_zip_") as tmp_dir:
        dir_path = os.path.normpath(dir_path)
        parent_dir = os.path.dirname(dir_path)
        base_dir = os.path.basename(dir_path)
        archive_base = os.path.join(tmp_dir, "workdir")
        zip_path = shutil.make_archive(archive_base, "zip", root_dir=parent_dir, base_dir=base_dir)
        with open(zip_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")


def send_task_to_remote_sandbox(session: requests.Session, endpoint, body) -> bool:
    with session.post(url=f'{endpoint}/run_code', json=body, timeout=SEND_TASK_TIMEOUT) as resp:
        if resp.status_code != 200:
            raise NotCode200(f'Send task failed.')
        return True


def fetch_sandbox_result(session: requests.Session, endpoint, uid):
    with session.get(f'{endpoint}/get_result/{uid}', timeout=FETCH_RESULT_TIMEOUT) as resp:
        if resp.status_code != 200:
            raise ResultNotReady(f'Result not ready for uid {uid}.')
        return resp.json()


@retry(retry=retry_if_exception_type((requests.exceptions.RequestException, NotCode200)),
       stop=stop_after_attempt(CUDA_SANDBOX_MAX_ATTEMPT))
def _get_cuda_sandbox_endpoint_attempt(cuda_sandbox_psm):
    return get_cuda_sandbox_endpoint(cuda_sandbox_psm)


def get_cuda_sandbox_endpoint_with_retry(cuda_sandbox_psm):
    start_time = time.perf_counter()
    try:
        endpoint = _get_cuda_sandbox_endpoint_attempt(cuda_sandbox_psm)
        _record_request_outcome("get_cuda_sandbox_endpoint", "success", time.perf_counter() - start_time)
        return endpoint
    except Exception as e:
        if _is_timeout_exception(e):
            _record_request_outcome("get_cuda_sandbox_endpoint", "timeout", time.perf_counter() - start_time)
        else:
            _record_request_outcome("get_cuda_sandbox_endpoint", "error", time.perf_counter() - start_time)
        raise


@retry(retry=retry_if_exception_type((requests.exceptions.RequestException, NotCode200)),
       stop=stop_after_attempt(CUDA_SANDBOX_MAX_ATTEMPT))
def _send_task_to_remote_sandbox_attempt(session: requests.Session, endpoint, body):
    return send_task_to_remote_sandbox(session, endpoint, body)


def send_task_to_remote_sandbox_with_retry(session: requests.Session, endpoint, body):
    start_time = time.perf_counter()
    try:
        res = _send_task_to_remote_sandbox_attempt(session, endpoint, body)
        _record_request_outcome("send_task", "success", time.perf_counter() - start_time)
        return res
    except Exception as e:
        if _is_timeout_exception(e):
            _record_request_outcome("send_task", "timeout", time.perf_counter() - start_time)
        else:
            _record_request_outcome("send_task", "error", time.perf_counter() - start_time)
        raise


@retry(retry=retry_if_exception_type((requests.exceptions.RequestException, ResultNotReady)),
       reraise=True,
       stop=(stop_after_delay(CUDA_SANDBOX_FETCH_WAIT_TIME) | stop_after_attempt(CUDA_SANDBOX_FETCH_ATTEMPT)),
       wait=wait_chain(*[wait_fixed(10), wait_random(min=0.1, max=1)])
       )
def _fetch_sandbox_result_attempt(session: requests.Session, endpoint, uid):
    return fetch_sandbox_result(session, endpoint, uid)


def fetch_sandbox_result_with_retry(session: requests.Session, endpoint, uid):
    start_time = time.perf_counter()
    try:
        result = _fetch_sandbox_result_attempt(session, endpoint, uid)
        _record_request_outcome("fetch_result", "success", time.perf_counter() - start_time)
        return result
    except Exception as e:
        if isinstance(e, ResultNotReady) or _is_timeout_exception(e):
            _record_request_outcome("fetch_result", "timeout", time.perf_counter() - start_time)
        else:
            _record_request_outcome("fetch_result", "error", time.perf_counter() - start_time)
        raise


def run_in_gpu_sandbox(uid, files, compile_command, run_command, endpoint) -> dict[str, Any]:

    for file_name, file_path in files.items():
        if file_name.endswith('.so'):
            with open(file_path, 'rb') as f:
                files[file_name] = binary_to_b64_encoded_str(f.read())
        else:
            with open(file_path, 'r') as f:
                files[file_name] = to_b64_encoded_str(f.read())

    body = {
        'uid': uid,
        'compile_timeout': CUDA_SANDBOX_COMPILE_TIMEOUT,
        'run_timeout': CUDA_SANDBOX_RUN_TIMEOUT,
        'compile_command': compile_command,
        'run_command': run_command,
        'files': files,
        'compile_extra_env': {"TORCH_CUDA_ARCH_LIST": "9.0", "TORCH_EXTENSIONS_DIR": "build", "MAX_JOBS": "1"},
        'mode': 'ExecOnly',
    }

    with requests.Session() as session:
        try:
            send_task_to_remote_sandbox_with_retry(session, endpoint, body)
        except Exception as e:
            print(f"[WARN]: send task to remote sandbox failed [{e}], uid: [{uid}]")

        result = None
        try:
            result = fetch_sandbox_result_with_retry(session, endpoint, uid)
        except Exception as e:
            print(f"[WARN]: poll sandbox result failed [{e}], uid: [{uid}]")

    return result

def main():
    # 检查是否以sudo 权限运行
    if os.geteuid() != 0:
        print("[ERROR]: This script must be run as root! Example: sudo python3 -m utils.sandbox analyze")
        sys.exit(1)

    parser = argparse.ArgumentParser(description="CUDA Optimization Workflow")
    
    # Create subparsers for the three modes
    subparsers = parser.add_subparsers(dest='mode', required=True, help='Select a mode')

    # --- Mode 1: Analyze ---
    # Usage: python3 -m utils.sandbox analyze
    subparsers.add_parser('analyze', help='Run model analysis')

    # --- Mode 2: Test ---
    # Usage: python -m utils.sandbox test --name "fused_gemm+shared_mem+vectorized"
    # test_parser = subparsers.add_parser('test', help='Run correctness and performance tests')
    # test_parser.add_argument('--name', type=str, required=True, help='Description of the current optimization')

    # --- Mode 3: Compare Kernels ---
    # Usage: python -m utils.sandbox compare_kernels
    compare_parser = subparsers.add_parser('compare_kernels', help='Compare kernel execution times')
    compare_parser.add_argument('--targets', type=str, default="torch_compile,cuda_extension", help='Targets to compare')

    # --- Mode 4: Scoring ---
    # Usage: python -m utils.sandbox score --name "fused_gemm+shared_mem+vectorized"
    score_parser = subparsers.add_parser('scoring', help='Scoring')
    score_parser.add_argument('--name', type=str, default='Final Scoring', help='Description of the current optimization')

    args = parser.parse_args()

    # endpoint = get_cuda_sandbox_endpoint_with_retry("http://[2605:340:cd51:7700:6081:a523:9b9d:20f9]:10923")
    
    # read from configs/cuda_sandbox_psm.txt which will be modified by our code
    with open("configs/cuda_sandbox_psm.txt", "r") as f:
        cuda_sandbox_psm = f.read().strip()
    
    assert cuda_sandbox_psm, "CUDA_SANDBOX_PSM_PREFIX is empty!"

    endpoint = get_cuda_sandbox_endpoint_with_retry(cuda_sandbox_psm)
    compile_command = 'date'
    
    if args.mode == 'analyze':
        print("Running analysis...")
        files = {
            "analyze.py": 'utils/analyze.py',
            "model.py": 'model.py',
        }
        run_command = 'python3 analyze.py'
    # elif args.mode == 'test':
    #     print(f"Running test: {args.name}")
    #     files = {
    #         "test.py": 'utils/test.py',
    #         "model.py": 'model.py',
    #         "model_new.py": 'model_new.py',
    #         "cuda_extension.so": 'cuda_extension.so',
    #     }
    #     run_command = 'python3 test.py'
    elif args.mode == 'scoring':
        files = {
            "test.py": 'utils/test.py',
            "model.py": 'model.py',
            "model_new.py": 'model_new.py',
            "cuda_extension.so": 'cuda_extension.so',
        }
        run_command = 'python3 test.py'    
    elif args.mode == 'compare_kernels':
        print(f"Comparing kernels for targets: {args.targets}")
        files = {
            "test.py": 'utils/test.py',
            "model.py": 'model.py',
            "model_new.py": 'model_new.py',
            "cuda_extension.so": 'cuda_extension.so',
        }
        run_command = f'python3 test.py --show-kernels "{args.targets}"'
    else:
        raise ValueError(f"Unknown mode: {args.mode}")
    uid = str(uuid.uuid4())
    result = run_in_gpu_sandbox(uid, files, compile_command, run_command, endpoint)
    
    if result is None:
        exit(1)
    print(result['run_result']['stdout'])
    print(result['run_result']['stderr'], file=sys.stderr)

    if args.mode == 'scoring':
        extra_kwargs = {
            "override_cuda_sandbox_psm": "seed.sandbox.env_manager_34e9ee13f6993976.service.hl",
            "TORCH_CUDA_ARCH_LIST": "9.0",
            "cuda_rm_enable_profiling": True,
            "cuda_rm_use_sandbox": True,
            "cuda_rm_use_speedup": False,
            "cuda_rm_min_speedup": 1,
            "cuda_rm_max_speedup": 100.0,
            "cuda_rm_use_speedup_extra_score": True,
            "cuda_rm_debug": True,
        }
        config_path = '/var/log/env_stats/alphaseed_config.yaml'
        if os.path.exists(config_path):
            alphaseed_config = OmegaConf.load(config_path)
            kwargs = alphaseed_config.reward_model.get('extra_kwargs', {}) 
            extra_kwargs.update(kwargs)
        else:
            print("[WARNING]: alphaseed_config.yaml not found!")

        score_dict = _parse_sandbox_result(result, uid, enable_profiling=True, run_mode='ExecOnly',extra_kwargs=extra_kwargs)
        score_dict["workdir_base64"] = dir_to_zip_b64_encoded_str(os.getcwd())
        # with open("workdir_test.zip", "wb") as f:
        #     f.write(base64.b64decode(score_dict["workdir_base64"]))

        # load existing json list file
        if os.path.exists(SCORING_FILE):
            with open(SCORING_FILE, "r") as f:
                json_str = f.read()
                if json_str:
                    score_dict_list = json.loads(json_str)
                else:
                    score_dict_list = []
        else:
            score_dict_list = []
        
        # append score_dict to json list file
        with open(SCORING_FILE, "w") as f:
            score_dict_list.append(score_dict)
            json.dump(score_dict_list, f, indent=2)

if __name__ == "__main__":
    main()
