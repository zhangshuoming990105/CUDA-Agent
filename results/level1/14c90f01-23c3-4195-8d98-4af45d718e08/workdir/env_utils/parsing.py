import re
import numpy as np
import json
from typing import *
# from cuda_rm import (
#     get_cuda_sandbox_endpoint,
#     CUDA_SANDBOX_MAX_ATTEMPT,
#     CUDA_SANDBOX_FETCH_WAIT_TIME,
#     CUDA_SANDBOX_FETCH_ATTEMPT,
#     CUDA_SANDBOX_COMPILE_TIMEOUT,
#     CUDA_SANDBOX_RUN_TIMEOUT,
# )
# import asyncio
# import aiohttp
# import base64

CUDA_SANDBOX_COMPILE_TIMEOUT = 120
CUDA_SANDBOX_RUN_TIMEOUT = 60

KernelLangType = Literal['cuda', 'triton']


def _parse_profiling_result(text: str, extra_kwargs: dict) -> Dict:
    decimal_pattern = r'[+]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?'
    pattern = re.compile(r"Torch Baseline: (" + decimal_pattern + r")us, Torch Compile: (" + decimal_pattern + r".*)us, CUDA Extension: (" + decimal_pattern + r".*)us")
    matches = pattern.findall(text)
    if len(matches) == 0:
        return dict(score=-1.0, msg=f'Your kernel is incorrect. Here is the profiling result:\n{text}')
    else:
        torch_time, torch_compile_time, cuda_ext_time = map(float, matches[0])
        torch_speedup = torch_time / (cuda_ext_time + 1e-6)
        torch_compile_speedup = torch_compile_time / (cuda_ext_time + 1e-6)
        use_speedup = extra_kwargs.get('cuda_rm_use_speedup', False)
        max_speedup = extra_kwargs.get('cuda_rm_max_speedup', 100.0)
        min_speedup = extra_kwargs.get('cuda_rm_min_speedup', 1.0)
        debug = extra_kwargs.get('cuda_rm_debug', False)
        if use_speedup:
            score = min(max(torch_speedup, min_speedup), max_speedup)
            # if debug:
            #     print(f'use speedup: clip=[{min_speedup}, {max_speedup}] {torch_speedup=:.4f}, {torch_compile_speedup=:.4f}, {score=:.4f}')
        else:
            def _is_better(base, test):
                return test < base and not ((base - test) < 5 and (base - test) / base < 0.05)
            better_than_torch = _is_better(torch_time, cuda_ext_time)
            better_than_torch_compile = _is_better(torch_compile_time, cuda_ext_time)
            score = 3.0 if (better_than_torch_compile and better_than_torch) else (2.0 if better_than_torch else 1.0)
            use_speedup_extra_score = extra_kwargs.get('cuda_rm_use_speedup_extra_score', False)
            if use_speedup_extra_score:
                if better_than_torch_compile and better_than_torch:
                    # 以 10 为基取 log，这样 100 的 speedup 也只多 2 分
                    # extra_score = np.log10(np.clip(torch_compile_speedup, a_min=min_speedup, a_max=max_speedup))
                    # 分段给reward, > 10 -> 1 分， > 2 -> 1 分，其他 0 分
                    extra_score = 1.0 if torch_compile_speedup > 4.0 else (0.5 if torch_compile_speedup > 2.0 else 0.0)
                elif better_than_torch:
                    extra_score = (np.clip(torch_compile_speedup, a_min=0, a_max=1.0) > 0.8) * 0.5
                else:
                    # only correct, but not better than torch
                    extra_score = (np.clip(torch_speedup, a_min=0, a_max=1.0) > 0.8) * 0.5
                
                score += extra_score
        msg = json.dumps({
            "torch_baseline_elapsed": f"{torch_time}us",
            "torch_compile_elapsed": f"{torch_compile_time}us",
            "cuda_extension_elapsed": f"{cuda_ext_time}us",
            "torch_baseline_speedup": torch_speedup,
            "torch_compile_speedup": torch_compile_speedup,
        })
        return dict(score=score, msg=msg, torch_time=torch_time, torch_compile_time=torch_compile_time, cuda_ext_time=cuda_ext_time)


# @retry(reraise=True, stop=(stop_after_delay(CUDA_SANDBOX_FETCH_WAIT_TIME) | stop_after_attempt(CUDA_SANDBOX_FETCH_ATTEMPT)), 
#        wait=wait_chain(*[wait_random(min=10, max=20) for i in range(10)]))
# async def fetch_sandbox_result(session: aiohttp.ClientSession, endpoint, uid):
#     async with session.get(url=f'{endpoint}/get_result/{uid}') as resp:
#         assert resp.status == 200
#         result = await resp.json()
#         return result

# @retry(reraise=True, stop=(stop_after_attempt(CUDA_SANDBOX_MAX_ATTEMPT)), 
#        wait=wait_chain(*[wait_random(min=1, max=5) for i in range(3)] +
#                         [wait_random(min=3, max=5)]))
# async def send_task_to_remote_sandbox(session: aiohttp.ClientSession, endpoint, body) -> bool:
#     async with session.post(url=f'{endpoint}/run_code', json=body) as resp:
#         assert resp.status == 200

#     return True

def _parse_sandbox_result(result, uid, enable_profiling, run_mode: str, extra_kwargs: dict):
    compile_res = {}
    if run_mode != 'ExecOnly':
        # parse compile result
        compile_res = result['compile_result']
        if compile_res is None or compile_res['status'] == "TimeLimitExceeded":
            print(f"[WARN]: compilation timeout, uid: [{uid}]")
            return dict(
                score=0.0,
                msg="failed: compilation timed out",
                compile_time=CUDA_SANDBOX_COMPILE_TIMEOUT
            )
        elif (compile_res['status'] != "Finished") or (compile_res['return_code'] != 0):
            error_msg = compile_res['stdout']
            if len(error_msg) == 0:
                error_msg = compile_res['stderr']
            return dict(
                score=-1.0,
                msg=f"failed: compilation failed, log: [{error_msg}]",
                compile_time=compile_res.get('execution_time', 0)
            )
    
    run_res = None
    if run_mode != 'CompileOnly':
        # parse run result
        run_res = result['run_result']
        if run_res is None or run_res['status'] == "TimeLimitExceeded":
            print(f"[WARN]: run timeout, uid [{uid}]")
            return dict(
                score=-1.0,
                msg="failed: test timed out",
                compile_time=compile_res.get('execution_time', 0),
                execute_time=CUDA_SANDBOX_RUN_TIMEOUT
            )
        elif (run_res['status'] != "Finished") or (run_res['return_code'] != 0):
            stderr = run_res['stderr']
            return dict(
                score=-1.0,
                msg=f"failed: test stderr:[{stderr}]",
                compile_time=compile_res.get('execution_time', 0),
                execute_time=run_res.get('execution_time', 0)
            )

    if enable_profiling:
        test_log = run_res['stdout']+run_res['stderr'] if run_res else ''
        score_dict = _parse_profiling_result(test_log, extra_kwargs=extra_kwargs)
    else:
        score_dict = dict(score=1.0, msg="success")
    
    score_dict.update({
        'compile_time': compile_res.get('execution_time', 0) if compile_res else 0,
        'execute_time': run_res.get('execution_time', 0) if run_res else 0,
    })
    return score_dict




if __name__ == "__main__":
    print('To test cuda rm v2, run: pytest -s tests/reward/test_cuda_rm_v2.py')
