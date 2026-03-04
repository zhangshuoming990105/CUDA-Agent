import json
import torch
import torch.nn.functional as F
from contextlib import contextmanager
import datetime
import os
from model import Model, get_inputs, get_init_inputs
from model_new import ModelNew

# ... (Helper functions like transform_tensors, check_equal, etc. remain unchanged) ...
def transform_tensors(tensors, fn):
    if isinstance(tensors, torch.Tensor):
        return fn(tensors)
    elif isinstance(tensors, (list, tuple)):
        return [transform_tensors(x, fn) for x in tensors]
    elif isinstance(tensors, dict):
        return { k:transform_tensors(v, fn) for k, v in tensors.items() }
    return tensors

def check_equal(actual, expected):
    assert type(actual) == type(expected), f"{type(actual)=} != {type(expected)}"
    if isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected), f"{len(actual)=} != {len(expected)=}"
        for x, y in zip(actual, expected):
            check_equal(x, y), f"{x=} != {y=}"
    elif isinstance(actual, dict):
        for key, val in expected.items():
            assert key in actual, f"Missing {key=} in actual"
            check_equal(actual[key], val), f"actual={actual[key]} != expected={val}"
    elif isinstance(actual, (str, float, int)):
        assert actual == expected, f"{actual=} != {expected=}"
    elif isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
    else:
        assert f"invalid output type: {type(actual)}"

def get_prof_ctx():
    ctx = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False, with_stack=False)
    return ctx

@contextmanager
def block_torch_functional(excludes=None):
    """Block torch.nn.functional operations to ensure CUDA extension doesn't use them."""
    if excludes is None:
        excludes = set()

    originals = {}
    for name in dir(F):
        attr = getattr(F, name)
        if callable(attr) and not name.startswith('_') and name not in excludes:
            originals[name] = attr
            def wrapper(*args, __name=name, **kwargs):
                raise RuntimeError(
                    f"Function {F.__name__}.{__name} is not allowed in this context."
                )
            setattr(F, name, wrapper)

    try:
        yield
    finally:
        for name, attr in originals.items():
            setattr(F, name, attr)


def parse_args():
    """Parse command line arguments with improved help text."""
    import argparse
    parser = argparse.ArgumentParser(
        description='Test CUDA extension correctness and performance against PyTorch baselines',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
PURPOSE: Test correctness and benchmark performance of your CUDA extension.

USAGE MODES:
  1. Standard Mode (default): Correctness check + performance benchmark
     - Verifies outputs match PyTorch (atol=1e-2, rtol=1e-2)
     - Benchmarks against torch baseline and torch.compile
     - Tracks version history and identifies best performance
  
  2. Single-Run Mode (--single-run): Single iteration for external profiling
     - Runs model once without timing for NCU/nsys profiling
     - Use when running under profiling tools
  
  3. Kernel Analysis Mode (--show-kernels): Kernel-level breakdown
     - Shows individual CUDA kernels and execution times
     - Compares kernel counts between implementations
     - Identifies kernel fusion opportunities

AVAILABLE TARGETS:
  - torch_baseline: Original PyTorch model (reference)
  - torch_compile: torch.compile() optimized (your performance target)
  - cuda_extension: Your CUDA implementation (what you're optimizing)

COMMON USAGE:
  python3 -m utils.test                         # Standard test and benchmark
  python3 -m utils.test --name "fused_v1"       # Test with version tracking
  python3 -m utils.test --show-kernels "torch_compile,cuda_extension"  # Compare kernels
  python3 -m utils.test --single-run "cuda_extension"  # For NCU profiling

VERSION NAMING:
  Use descriptive names to track optimization progress:
  - baseline: Initial implementation
  - fused_ops: After kernel fusion
  - shared_mem: Using shared memory
  - vectorized: Vectorized memory access
  - tuned_256x32: After tuning (block=256, tile=32)
  - final_optimized: Best version

OUTPUT:
  - Console: Performance results and speedup metrics
  - test.log: Human-readable history
  - test_results.json: Machine-readable tracking
  - Automatic detection of new best performance
        '''
    )
    
    # Mode selection arguments
    mode_group = parser.add_argument_group('execution modes')
    mode_group.add_argument('--single-run', type=str, metavar='TARGETS',
                           help='Single iteration mode for profiling. Targets: torch_baseline,torch_compile,cuda_extension')
    mode_group.add_argument('--show-kernels', type=str, metavar='TARGETS',
                           help='Kernel breakdown analysis mode. Shows individual CUDA kernels and timings')
    
    # Standard mode arguments
    std_group = parser.add_argument_group('standard mode options')
    std_group.add_argument('--name', type=str, metavar='VERSION_NAME',
                          help='Version name for tracking (e.g., "fused_kernels_v2")')
    std_group.add_argument('--iters', type=int, default=10, metavar='N',
                          help='Number of iterations for benchmarking (default: 10)')
    
    args = parser.parse_args()
    return args


def initialize_models():
    """Initialize and prepare all models for testing."""
    init_inputs = get_init_inputs()
    if not isinstance(init_inputs, (list, tuple)):
        init_inputs = [init_inputs]
    
    torch_model = Model(*init_inputs).eval().cuda()
    cuda_model = ModelNew(*init_inputs).eval().cuda()
    cuda_model.load_state_dict(torch_model.state_dict())
    
    torch_inputs = get_inputs()
    if not isinstance(torch_inputs, (list, tuple)):
        torch_inputs = [torch_inputs]
    torch_inputs = transform_tensors(torch_inputs, lambda x: x.cuda())
    cuda_inputs = transform_tensors(torch_inputs, lambda x: x.clone())
    
    return torch_model, cuda_model, torch_inputs, cuda_inputs


def run_single_iteration(targets, torch_model, cuda_model, torch_inputs, cuda_inputs):
    """Execute single iteration for external profiling tools."""
    print(f"--- Running single iteration for targets: {targets} ---")
    torch_compile_model = None
    
    with torch.no_grad():
        if 'torch_baseline' in targets:
            print("Running torch_baseline...")
            _ = torch_model(*torch_inputs)
            
        if 'torch_compile' in targets:
            print("Running torch_compile...")
            if torch_compile_model is None:
                torch_compile_model = torch.compile(torch_model)
            _ = torch_compile_model(*torch_inputs)

        if 'cuda_extension' in targets:
            print("Running cuda_extension...")
            _ = cuda_model(*cuda_inputs)


def analyze_single_kernel_profile(name, model, inputs):
    """Analyze kernels for a single model execution."""
    # Warmup
    with torch.no_grad():
        for _ in range(3):
            _ = model(*inputs)
    
    # Profile single execution
    with torch.no_grad():
        with get_prof_ctx() as prof:
            torch.cuda.synchronize()
            _ = model(*inputs)
            torch.cuda.synchronize()
    
    # Extract CUDA kernel events
    events = [e for e in prof.events() if e.device_type.name == 'CUDA']
    if not events:
        print(f"\n{name}: No CUDA kernels detected")
        return None
    
    # Calculate metrics
    total_time = sum(evt.device_time for evt in events)
    sorted_events = sorted(events, key=lambda x: x.device_time, reverse=True)
    
    # Print results
    print(f"\n{name}:")
    print(f"  Total time: {total_time:.3f}us")
    print(f"  Number of kernels: {len(events)}")
    print(f"  Top kernels:")
    
    # Show top 10 kernels
    num_to_show = min(10, len(sorted_events))
    cumulative_pct = 0
    
    for i, evt in enumerate(sorted_events[:num_to_show]):
        pct = evt.device_time / total_time * 100
        cumulative_pct += pct
        print(f"    {i+1:2}. {evt.name[:60]:<60} {evt.device_time:8.3f}us ({pct:5.1f}%)")
    
    # Show summary for remaining kernels
    if len(sorted_events) > num_to_show:
        remaining_time = sum(evt.device_time for evt in sorted_events[num_to_show:])
        remaining_pct = remaining_time / total_time * 100
        print(f"    ... {len(sorted_events) - num_to_show} more kernels: {remaining_time:.3f}us ({remaining_pct:.1f}%)")
    
    print(f"  Cumulative top-{num_to_show}: {cumulative_pct:.1f}%")
    
    return total_time, len(events), sorted_events


def print_kernel_comparison(results):
    """Print comparison summary for multiple kernel analysis results."""
    print(f"\n{'='*80}")
    print("COMPARISON SUMMARY")
    print(f"{'='*80}")
    
    # Print comparison table
    print(f"\n{'Target':<20} {'Total Time (us)':<15} {'Kernel Count':<15} {'Speedup':<10}")
    print("-" * 70)
    
    baseline_time = results.get('torch_baseline', (None, None, None))[0]
    compile_time = results.get('torch_compile', (None, None, None))[0]
    
    for target, data in results.items():
        if data is None:
            continue
        time, count, _ = data
        speedup_str = ""
        if target == 'cuda_extension':
            if baseline_time:
                speedup_str = f"{baseline_time/time:.2f}x vs baseline"
            if compile_time:
                if speedup_str:
                    speedup_str += f", "
                speedup_str += f"{compile_time/time:.2f}x vs compile"
        print(f"{target:<20} {time:<15.3f} {count:<15} {speedup_str}")
    
    # Kernel fusion analysis
    if 'torch_baseline' in results and 'torch_compile' in results:
        if results['torch_baseline'] and results['torch_compile']:
            baseline_count = results['torch_baseline'][1]
            compile_count = results['torch_compile'][1]
            if compile_count < baseline_count:
                print(f"\n[FUSION] Torch compile reduces kernels: {baseline_count} -> {compile_count} ({baseline_count - compile_count} fewer)")
                print("         ACTION: Your CUDA extension should aim for similar kernel fusion")
    
    if 'cuda_extension' in results and results['cuda_extension']:
        cuda_count = results['cuda_extension'][1]
        if 'torch_compile' in results and results['torch_compile']:
            compile_count = results['torch_compile'][1]
            if cuda_count > compile_count * 1.5:
                print(f"\n[WARNING] CUDA extension has {cuda_count} kernels vs torch.compile's {compile_count}")
                print("          ACTION: Consider more aggressive kernel fusion")
            elif cuda_count <= compile_count:
                print(f"\n[GOOD] Kernel fusion achieved: {cuda_count} kernels (torch.compile: {compile_count})")


def run_kernel_analysis(targets, torch_model, cuda_model, torch_inputs, cuda_inputs):
    """Run kernel breakdown analysis for specified targets."""
    print(f"{'='*80}")
    print(f"KERNEL BREAKDOWN ANALYSIS")
    print(f"{'='*80}")
    
    results = {}
    torch_compile_model = None
    
    if 'torch_baseline' in targets:
        results['torch_baseline'] = analyze_single_kernel_profile(
            'Torch Baseline', torch_model, torch_inputs)
    
    if 'torch_compile' in targets:
        if torch_compile_model is None:
            torch_compile_model = torch.compile(torch_model)
        results['torch_compile'] = analyze_single_kernel_profile(
            'Torch Compile', torch_compile_model, torch_inputs)
    
    if 'cuda_extension' in targets:
        results['cuda_extension'] = analyze_single_kernel_profile(
            'CUDA Extension', cuda_model, cuda_inputs)
    
    # Show comparison if multiple targets
    if len(results) > 1:
        print_kernel_comparison(results)


def benchmark_model(name, model, inputs, warmup_iters, run_iters):
    """Benchmark a model and return average execution time."""
    with torch.no_grad():
        # Warmup
        for _ in range(warmup_iters):
            _ = model(*inputs)

        # Benchmark
        with get_prof_ctx() as ctx:
            torch.cuda.synchronize()
            for _ in range(run_iters):
                _ = model(*inputs)
            torch.cuda.synchronize()
    
    avg_elapsed = sum([e.device_time for e in ctx.events() if e.device_type.name == 'CUDA']) / run_iters
    return avg_elapsed


def check_correctness(torch_model, cuda_model, torch_inputs, cuda_inputs):
    """Verify CUDA extension produces correct results."""
    with torch.no_grad():
        # Check that cuda_model doesn't use torch.nn.functional
        with block_torch_functional():
            _ = cuda_model(*cuda_inputs)

        torch_outputs = []
        cuda_outputs = []
        # Run both models
        for _ in range(3):
            torch_outputs.append(torch_model(*torch_inputs))
            cuda_outputs.append(cuda_model(*cuda_inputs))
    torch.cuda.synchronize()
    check_equal(cuda_outputs[-1], torch_outputs[-1])
    print("[PASS] Correctness check passed.")


def save_results(args, torch_time, compile_time, cuda_time):
    """Save performance results to log files and print summary."""
    # Calculate speedups
    speedup_vs_baseline = torch_time / cuda_time if cuda_time > 0 else 0
    speedup_vs_compile = compile_time / cuda_time if cuda_time > 0 else 0

    # msg = f"--- Performance Results ---\nTorch Baseline: {torch_time:.3f}us\nTorch Compile: {compile_time:.3f}us\nCUDA Extension: {cuda_time:.3f}us"

    # Print results following the pattern which can be found by this regex
    # re.compile(r"Torch Baseline: (" + decimal_pattern + r")us, Torch Compile: (" + decimal_pattern + r".*)us, CUDA Extension: (" + decimal_pattern + r".*)us")
    msg = f"Torch Baseline: {torch_time:.3f}us, Torch Compile: {compile_time:.3f}us, CUDA Extension: {cuda_time:.3f}us"
    print(msg)
    # Create log entry
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = {
        'timestamp': timestamp,
        'version': args.name if args.name else 'unnamed',
        'torch_baseline_us': round(torch_time, 3),
        'torch_compile_us': round(compile_time, 3),
        'cuda_extension_us': round(cuda_time, 3),
        'speedup_vs_baseline': round(speedup_vs_baseline, 2),
        'speedup_vs_compile': round(speedup_vs_compile, 2),
        'iterations': args.iters
    }
    
    # Write to text log only if version name is provided
    if args.name:
        with open('test.log', 'a') as fout:
            fout.write(f"\n[{timestamp}] Version: {args.name}\n")
            fout.write(msg + '\n')
            fout.write(f"Speedup: {speedup_vs_baseline:.2f}x vs baseline, {speedup_vs_compile:.2f}x vs torch.compile\n")
    
    # Save to JSON
    json_log_file = 'test_results.json'
    if os.path.exists(json_log_file):
        with open(json_log_file, 'r') as f:
            all_results = json.load(f)
    else:
        all_results = []
    
    all_results.append(log_entry)
    all_results = all_results[-100:]  # Keep only last 100 results
    
    with open(json_log_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Print summary
    # print(f"\nSpeedup: {speedup_vs_baseline:.2f}x vs baseline, {speedup_vs_compile:.2f}x vs torch.compile")
    res = {
            "torch_baseline_elapsed": round(torch_time, 3),
            "torch_compile_elapsed": round(compile_time, 3),
            "cuda_extension_elapsed": round(cuda_time, 3),
            "torch_baseline_speedup": round(speedup_vs_baseline, 2),
            "torch_compile_speedup": round(speedup_vs_compile, 2),
        }
    # Check for best performance (show even without --name)
    if len(all_results) > 0:
        # Find best among results that have a version name
        named_results = [r for r in all_results if r.get('version') and r.get('version') != 'unnamed']
        if named_results:
            best_cuda_time = min(r['cuda_extension_us'] for r in named_results)
            best_version = next((r['version'] for r in named_results if r['cuda_extension_us'] == best_cuda_time), 'unknown')
            
            if args.name:
                print(f"Version: {args.name}")
                if cuda_time <= best_cuda_time:
                    print(f"[NEW BEST] New best performance! Previous best: {best_cuda_time:.3f}us")
                    print(f"[TIP] Consider backing up: mkdir -p versions/{args.name} && cp *.cu *.cpp model_new.py best_params.json versions/{args.name}/")
                else:
                    print(f"Current best: {best_cuda_time:.3f}us (version: {best_version})")
            else:
                # Even without --name, show the best previous version
                print(f"Best previous version: {best_cuda_time:.3f}us (version: {best_version})")
                if cuda_time < best_cuda_time:
                    improvement = (best_cuda_time - cuda_time) / best_cuda_time * 100
                    print(f"[NOTE] Current run ({cuda_time:.3f}us) is {improvement:.1f}% better than best named version!")
                    print(f"[TIP] Consider naming this version with --name to track it")
    elif args.name:
        print(f"Version: {args.name}")
    return res

def main():
    """Main entry point for test script."""
    args = parse_args()
    
    # Initialize models
    torch_model, cuda_model, torch_inputs, cuda_inputs = initialize_models()
    
    # Handle different execution modes
    if args.single_run:
        # Single-run mode for external profiling
        targets = [t.strip() for t in args.single_run.split(',')]
        run_single_iteration(targets, torch_model, cuda_model, torch_inputs, cuda_inputs)
        return
    
    if args.show_kernels:
        # Kernel analysis mode
        targets = [t.strip() for t in args.show_kernels.split(',')]
        run_kernel_analysis(targets, torch_model, cuda_model, torch_inputs, cuda_inputs)
        return
    
    # Standard mode: correctness check + performance benchmark
    is_correct = 1
    try:
        check_correctness(torch_model, cuda_model, torch_inputs, cuda_inputs)
        is_correct = 1
    except AssertionError as e:
        print(f"Correctness check failed:")
        # score_json = json.dumps({
        #     "is_correct": 0,
        #     "torch_baseline_elapsed": "-1",
        #     "torch_compile_elapsed": "-1",
        #     "cuda_extension_elapsed": "-1",
        #     "torch_baseline_speedup": "-1",
        #     "torch_compile_speedup": "-1",
        # })
        # print(score_json)
        raise e
        return
    
    # Compile torch model
    torch_compile_model = torch.compile(torch_model)
    
    # Benchmark all models
    warmup_iters = 5
    run_iters = args.iters
    
    cuda_time = benchmark_model('cuda_extension', cuda_model, cuda_inputs, warmup_iters, run_iters)
    torch_time = benchmark_model('torch_baseline', torch_model, torch_inputs, warmup_iters, run_iters)
    compile_time = benchmark_model('torch_compile', torch_compile_model, torch_inputs, warmup_iters, run_iters)
    
    # Save results and print summary
    score_json = save_results(args, torch_time, compile_time, cuda_time)
    score_json["is_correct"] = is_correct
    # print(json.dumps(score_json))

if __name__ == "__main__":
    main()
else:
    # When imported as module, run main directly for backward compatibility
    args = parse_args()
    main()
