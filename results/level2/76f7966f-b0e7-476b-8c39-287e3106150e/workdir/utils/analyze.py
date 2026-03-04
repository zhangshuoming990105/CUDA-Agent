import argparse
import sys
import torch


def transform_tensors(tensors, fn):
    if isinstance(tensors, torch.Tensor):
        return fn(tensors)
    elif isinstance(tensors, (list, tuple)):
        return [transform_tensors(x, fn) for x in tensors]
    elif isinstance(tensors, dict):
        return { k:transform_tensors(v, fn) for k, v in tensors.items() }
    return tensors


def get_prof_ctx():
    ctx = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False, with_stack=False)
    return ctx


def parse_args():
    parser = argparse.ArgumentParser(
        description='Analyze GPU capabilities and profile PyTorch model performance',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
PURPOSE: Analyze model performance and identify optimization opportunities.

WHAT THIS SCRIPT DOES:
  1. GPU Hardware Analysis:
     - Detects compute capability (e.g., 8.6 for RTX 3090)
     - Reports memory capacity and SM count
     - Shows hardware limits (threads, shared memory)
  
  2. Performance Profiling:
     - Profiles torch baseline implementation
     - Profiles torch.compile optimized version
     - Shows kernel count and execution times
     - Identifies hottest kernels (optimization targets)
  
  3. Optimization Guidance:
     - Calculates performance target (torch.compile time)
     - Shows kernel fusion opportunities
     - Identifies dominant operations
     - Provides actionable optimization strategy

KEY OUTPUT TO NOTE:
  - "Compute Capability: X.Y" -> Use as TORCH_CUDA_ARCH_LIST
  - "Torch Compile Kernels" section -> Your performance target
  - "Hottest kernel" -> Focus optimization here
  - Total time comparisons -> Shows optimization potential

USAGE:
  python3 -m utils.analyze    # Run complete analysis (no options needed)
        '''
    )
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    
    import torch
    import numba.cuda as cuda
    
    # Print software versions
    print("="*60)
    print("SOFTWARE VERSIONS")
    print("="*60)
    print(f'PyTorch Version: {torch.__version__}')
    print(f'CUDA Version: {torch.version.cuda}')
    
    # Format cuDNN version
    cudnn_version = torch.backends.cudnn.version()
    cudnn_major = cudnn_version // 10000
    cudnn_minor = (cudnn_version % 10000) // 100
    cudnn_patch = cudnn_version % 100
    print(f'cuDNN Version: {cudnn_major}.{cudnn_minor}.{cudnn_patch}')
    
    # Try to get cuBLAS version
    try:
        # Try different methods to get cuBLAS version
        cublas_version = None
        
        # Method 1: Direct from torch (newer PyTorch versions)
        if hasattr(torch._C, '_cuda_getCublasVersion'):
            cublas_version = torch._C._cuda_getCublasVersion()
        # Method 2: From torch.cuda if available  
        elif hasattr(torch.cuda, 'get_cublas_version'):
            cublas_version = torch.cuda.get_cublas_version()
        # Method 3: From _C module alternative name
        elif hasattr(torch._C, '_cuda_getCompileTimeVersion'):
            # This might give compile-time version
            compile_info = torch._C._cuda_getCompileTimeVersion()
            if isinstance(compile_info, dict) and 'cublas' in compile_info:
                cublas_version = compile_info['cublas']
        
        if cublas_version and cublas_version > 0:
            # cuBLAS version format changed in different versions
            if cublas_version >= 10000:
                # New format: major.minor.patch (e.g., 12040 = 12.4.0)
                major = cublas_version // 10000
                minor = (cublas_version % 10000) // 100
                patch = cublas_version % 100
            else:
                # Old format
                major = cublas_version // 1000
                minor = (cublas_version % 1000) // 10
                patch = cublas_version % 10
            print(f'cuBLAS Version: {major}.{minor}.{patch}')
        else:
            # Try runtime query
            import subprocess
            try:
                result = subprocess.run(['nvidia-smi', '-q'], capture_output=True, text=True, timeout=5)
                if 'CUDA Version' in result.stdout:
                    # Extract CUDA version which implies cuBLAS availability
                    print(f'cuBLAS Version: Available (bundled with CUDA {torch.version.cuda})')
                else:
                    print('cuBLAS Version: Available but version unknown')
            except:
                print('cuBLAS Version: Available but version unknown')
    except Exception as e:
        print(f'cuBLAS Version: Unable to determine')
    
    print("\n" + "="*60)
    print("GPU HARDWARE CAPABILITIES")
    print("="*60)
    
    props = torch.cuda.get_device_properties(0)
    device = cuda.get_current_device()
    
    print(f'GPU: {props.name}')
    print(f'Compute Capability: {props.major}.{props.minor}')
    print(f'nSMs: {props.multi_processor_count}')
    print(f'Total Memory: {props.total_memory / 1024**3:.1f} GB')
    print(f'Shared Memory per Block: {device.MAX_SHARED_MEMORY_PER_BLOCK} bytes')
    print(f'Max Threads per Block: {device.MAX_THREADS_PER_BLOCK}')

    from model import Model, get_inputs, get_init_inputs
    
    init_inputs = get_init_inputs()
    if not isinstance(init_inputs, (list, tuple)):
        init_inputs = [init_inputs]
    torch_model = Model(*init_inputs).eval().cuda()
    
    torch_inputs = get_inputs()
    if not isinstance(torch_inputs, (list, tuple)):
        torch_inputs = [torch_inputs]
    
    torch_inputs = transform_tensors(torch_inputs, lambda x: x.cuda())
    
    def analyze_mod_kernels(mod, inputs, show_details=False):
        # warmup
        with torch.no_grad():
            for _ in range(5):
                _ = mod(*inputs)

            with get_prof_ctx() as prof:
                torch.cuda.synchronize()
                _ = mod(*inputs)
                torch.cuda.synchronize()
                
        events = list(filter(lambda e: e.device_type.name == 'CUDA', prof.events()))
        total_time = sum(evt.device_time for evt in events)
        kernel_info = []

        for evt in sorted(events, key=lambda x: x.device_time, reverse=True)[:10]:
            pct = evt.device_time / total_time * 100
            kernel_info.append((evt.name, evt.device_time, pct))
        
        return total_time, kernel_info, len(events)
    
    print("\n" + "="*60)
    print("KERNEL PROFILING ANALYSIS")
    print("="*60)
    
    # Run profiling for both models
    print("\nProfiling models...")
    torch_compile_model = torch.compile(torch_model)
    compile_time, compile_kernels, compile_total_kernels = analyze_mod_kernels(torch_compile_model, torch_inputs)
    baseline_time, baseline_kernels, baseline_total_kernels = analyze_mod_kernels(torch_model, torch_inputs)
    
    # Print summary first
    print("\n" + "-"*60)
    print("SUMMARY")
    print("-"*60)
    
    print("\n1. Torch Compile:")
    print(f"   Total time: {compile_time:.3f}us")
    print(f"   Total kernels: {compile_total_kernels}")
    print(f"   Top kernels shown: {len(compile_kernels)}")

    print("\n2. Torch Baseline:")
    print(f"   Total time: {baseline_time:.3f}us")
    print(f"   Total kernels: {baseline_total_kernels}")
    print(f"   Top kernels shown: {len(baseline_kernels)}")
    
    # Memory analysis with access patterns
    torch.cuda.reset_peak_memory_stats()
    _ = torch_model(*torch_inputs)
    peak_mb = torch.cuda.max_memory_allocated()/1024**2
    print(f"\nModel Peak memory: {peak_mb:.1f}MB")
    
    # Print detailed kernel breakdown
    print("\n" + "="*60)
    print("DETAILED KERNEL BREAKDOWN")
    print("="*60)
    
    print("\n1. Torch Compile Top Kernels:")
    for i, (name, time, pct) in enumerate(compile_kernels, 1):
        print(f"   {i:2d}. {name}: {time:.3f}us ({pct:.1f}%)")
    
    print("\n2. Torch Baseline Top Kernels:")
    for i, (name, time, pct) in enumerate(baseline_kernels, 1):
        print(f"   {i:2d}. {name}: {time:.3f}us ({pct:.1f}%)")
