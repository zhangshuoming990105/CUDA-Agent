#!/usr/bin/env python3
"""
Content-based compilation cache for CUDA extensions.
Uses file content hash for cache invalidation but leverages torch's incremental build.
"""

import os
import sys
import hashlib
import json
import shutil
import glob
import argparse
import subprocess
import tempfile
import re
from pathlib import Path
import torch
import torch.utils.cpp_extension as cpp_ext

# Cache configuration
CACHE_ROOT = Path("build")

def get_file_hash(filepath):
    """Compute SHA256 hash of file content."""
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        # Read in chunks for large files
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()

def get_compilation_env_hash():
    """Get hash of compilation environment and flags."""
    env_data = {
        'TORCH_CUDA_ARCH_LIST': os.environ.get('TORCH_CUDA_ARCH_LIST', '9.0'),
        'CUDA_HOME': os.environ.get('CUDA_HOME', ''),
        'torch_version': torch.__version__,
        'cuda_version': torch.version.cuda if torch.version.cuda else '',
        # Add compilation flags that would require full rebuild
        'extra_cflags': '-O3 -std=c++17',
        'extra_cuda_cflags': '-O3 --use_fast_math',
    }
    env_str = json.dumps(env_data, sort_keys=True)
    return hashlib.sha256(env_str.encode()).hexdigest()[:16]

def find_source_files():
    """Find all .cu and .cpp files in current directory."""
    sources = []
    
    # Check current directory
    sources.extend(glob.glob("*.cu"))
    sources.extend(glob.glob("*.cpp"))
    
    # Check kernels subdirectory if exists
    if os.path.exists("kernels"):
        sources.extend(glob.glob("kernels/*.cu"))
        sources.extend(glob.glob("kernels/*.cpp"))
    
    # Remove duplicates and sort
    sources = sorted(list(set(sources)))
    return sources

def get_file_cache_info(filepath):
    """Get cache info for a single file."""
    stat = os.stat(filepath)
    return {
        'mtime': stat.st_mtime,
        'size': stat.st_size,
        'hash': get_file_hash(filepath)
    }

def compile_with_cache(sources=None, verbose=False, force_rebuild=False):
    """
    Compile CUDA/C++ extensions with smart caching.
    
    Uses a stable build directory based on environment only.
    Torch's ninja build system handles incremental compilation within that directory.
    We track file hashes to detect when content changes despite same timestamp.
    
    Args:
        sources: List of source files (auto-detect if None)
        verbose: Show detailed compilation output
        force_rebuild: Force recompilation even if cached
    
    Returns:
        True if successful, False otherwise
    """
    # Find source files
    if sources is None:
        sources = find_source_files()
    
    if not sources:
        print("Error: No source files (*.cu, *.cpp) found in current directory")
        return False
    
    # Show essential info by default
    print(f"Found {len(sources)} source file(s): {', '.join(sources)}")
    print(f"TORCH_CUDA_ARCH_LIST: {os.environ.get('TORCH_CUDA_ARCH_LIST', '9.0')}")
    
    # Get environment hash - this determines the build directory
    env_hash = get_compilation_env_hash()
    build_dir = CACHE_ROOT / f"env_{env_hash}"
    
    if verbose:
        print(f"[VERBOSE] Environment hash: {env_hash}")
        print(f"[VERBOSE] Build directory: {build_dir}")
    
    # Check if we need to invalidate cache due to file content changes
    # even if timestamps haven't changed (e.g., copying from versions/)
    cache_info_file = build_dir / "file_cache.json"
    needs_rebuild = force_rebuild
    
    if not force_rebuild and cache_info_file.exists():
        try:
            with open(cache_info_file, 'r') as f:
                old_cache = json.load(f)
            
            # Check each source file
            for source in sources:
                if source not in old_cache:
                    # Show by default
                    print(f"[NEW] New file detected: {source}")
                    needs_rebuild = True
                    break
                
                current_info = get_file_cache_info(source)
                old_info = old_cache[source]
                
                # Check if content changed (hash mismatch)
                if current_info['hash'] != old_info['hash']:
                    # Show by default, not just in verbose
                    print(f"[CHANGE] Content changed: {source}")
                    # Touch the file to update mtime so ninja rebuilds it
                    Path(source).touch()
                    needs_rebuild = True
            
            # Check for removed files
            for old_source in old_cache:
                if old_source not in sources:
                    # Show by default
                    print(f"[REMOVED] File removed: {old_source}")
                    needs_rebuild = True
                    break
                    
        except (json.JSONDecodeError, KeyError):
            needs_rebuild = True
    elif not cache_info_file.exists():
        needs_rebuild = True
    
    # Set TORCH_CUDA_ARCH_LIST if not set
    if 'TORCH_CUDA_ARCH_LIST' not in os.environ:
        os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0'
    
    try:
        # Ensure build directory exists
        build_dir.mkdir(parents=True, exist_ok=True)
        
        # Check if .so already exists and no rebuild needed
        module_path = build_dir / "cuda_extension.so"
        if module_path.exists() and not needs_rebuild:
            print(f"[CACHED] Using cached build from {build_dir}")
            # Copy to current directory
            if module_path != Path("cuda_extension.so"):
                shutil.copy2(module_path, "cuda_extension.so")
            return True
        
        # Use torch.utils.cpp_extension.load for compilation
        # This uses ninja which does its own dependency tracking and incremental build
        if needs_rebuild:
            print(f"[BUILD] Incremental compilation triggered")
        else:
            print(f"[BUILD] Checking build dependencies...")
        
        if verbose:
            print(f"[VERBOSE] Build directory: {build_dir}")
            print("[VERBOSE] Detailed compilation output enabled")
        else:
            print("[INFO] Compilation in progress (this may take a moment)...")
        
        # Capture compilation output to handle errors better
        import io
        from contextlib import redirect_stderr, redirect_stdout
        
        stderr_capture = io.StringIO()
        stdout_capture = io.StringIO()
        
        try:
            # Try compilation with captured output
            with redirect_stderr(stderr_capture), redirect_stdout(stdout_capture):
                module = cpp_ext.load(
                    name='cuda_extension',
                    sources=sources,
                    build_directory=str(build_dir),
                    verbose=verbose,
                    with_cuda=True,
                    extra_cflags=['-O3', '-std=c++17'],
                    extra_cuda_cflags=['-O3', '--use_fast_math'],
                )
            
            # If verbose, print the captured output
            if verbose:
                stdout_content = stdout_capture.getvalue()
                if stdout_content:
                    print(stdout_content)
                stderr_content = stderr_capture.getvalue()
                if stderr_content:
                    print(stderr_content, file=sys.stderr)
        
        except Exception as compile_error:
            # Compilation failed - process the error output
            stdout_content = stdout_capture.getvalue()
            stderr_content = stderr_capture.getvalue()
            # Also include the exception message which contains the actual compilation output
            exception_str = str(compile_error)
            full_output = stdout_content + "\n" + stderr_content + "\n" + exception_str
            
            # Write full log to file
            log_file = Path("compilation_full.log")
            with open(log_file, 'w') as f:
                f.write("=== Compilation Failed ===\n")
                f.write(f"Command: Compiling {len(sources)} source files\n")
                f.write(f"Build directory: {build_dir}\n")
                f.write(f"TORCH_CUDA_ARCH_LIST: {os.environ.get('TORCH_CUDA_ARCH_LIST', '9.0')}\n")
                f.write("\n=== Full Output ===\n")
                f.write(full_output)
            
            # Extract error messages from all possible sources
            errors_found = []
            error_contexts = []  # Store context (file + line) with error message
            
            # Parse CUDA compilation errors (format: file.cu(line): error: message)
            cuda_error_pattern = r'([^\s]+\.(?:cu|cpp|c|cuh|h))\((\d+)\):\s*error:\s*(.*)'
            # Parse GCC/Clang errors (format: file.cpp:line:col: error: message)
            gcc_error_pattern = r'([^\s]+\.(?:cu|cpp|c|cuh|h)):(\d+):\d*:\s*error:\s*(.*)'
            # Parse simple error messages
            simple_error_pattern = r'error:\s*(.*)'
            # Parse "X errors detected" summary
            error_summary_pattern = r'(\d+)\s+errors?\s+detected'
            
            for line in full_output.split('\n'):
                # Try CUDA error format first
                match = re.search(cuda_error_pattern, line)
                if match:
                    file_path, line_num, error_msg = match.groups()
                    file_name = os.path.basename(file_path)
                    error_entry = f"{file_name}({line_num}): {error_msg.strip()}"
                    if error_entry not in errors_found:
                        errors_found.append(error_entry)
                        # Also capture the next line if it seems to be part of the error
                        context_lines = full_output.split('\n')
                        idx = context_lines.index(line)
                        if idx + 1 < len(context_lines) and context_lines[idx + 1].strip() and not 'error' in context_lines[idx + 1].lower():
                            error_contexts.append(context_lines[idx + 1].strip())
                    continue
                
                # Try GCC error format
                match = re.search(gcc_error_pattern, line)
                if match:
                    file_path, line_num, error_msg = match.groups()
                    file_name = os.path.basename(file_path)
                    error_entry = f"{file_name}:{line_num}: {error_msg.strip()}"
                    if error_entry not in errors_found:
                        errors_found.append(error_entry)
                    continue
                
                # Try simple error format
                match = re.search(simple_error_pattern, line, re.IGNORECASE)
                if match and len(line) < 200:  # Avoid very long lines
                    error_msg = match.group(1).strip()
                    if error_msg and error_msg not in errors_found:
                        errors_found.append(f"error: {error_msg}")
            
            # Print compilation failure message
            print(f"\n[ERROR] Compilation failed!")
            
            # Show first 3 errors with better formatting
            if errors_found:
                print(f"\nShowing first {min(3, len(errors_found))} of {len(errors_found)} compilation error(s):")
                print("-" * 80)
                for i, error in enumerate(errors_found[:3], 1):
                    print(f"{i}. {error}")
                    # Add context line if available
                    if i <= len(error_contexts) and error_contexts[i-1]:
                        print(f"   {error_contexts[i-1]}")
                
                if len(errors_found) > 3:
                    print(f"\n... and {len(errors_found) - 3} more error(s)")
                    print("See compilation_full.log for complete details")
            else:
                # If no specific errors found, try to find FAILED lines
                failed_lines = [l for l in full_output.split('\n') if 'FAILED:' in l]
                if failed_lines:
                    print("\nFailed compilation targets:")
                    print("-" * 80)
                    for line in failed_lines[:3]:
                        # Extract just the target name
                        if 'FAILED:' in line:
                            target = line.split('FAILED:')[1].strip().split()[0]
                            print(f"  - {target}")
                else:
                    # Show first few lines of output as fallback
                    output_lines = [l for l in full_output.split('\n') if l.strip()][:10]
                    if output_lines:
                        print("\nCompilation output (first 10 lines):")
                        print("-" * 80)
                        for line in output_lines:
                            print(line[:120])  # Truncate very long lines
            
            print(f"\n[INFO] Full compilation log saved to: {log_file.absolute()}")
            print("[NOTE] The -v flag shows detailed compilation steps but generates excessive output")
            
            # Re-raise the exception to maintain return code
            raise compile_error
        
        # Copy to current directory for easy import
        result_so = build_dir / "cuda_extension.so"
        if result_so.exists() and result_so != Path("cuda_extension.so"):
            shutil.copy2(result_so, "cuda_extension.so")
        
        # Save current file cache info
        current_cache = {}
        for source in sources:
            current_cache[source] = get_file_cache_info(source)
        
        with open(cache_info_file, 'w') as f:
            json.dump(current_cache, f, indent=2)
        
        print(f"[SUCCESS] Compilation successful!")
        print(f"   Module: cuda_extension.so")
        print(f"   Cache: {build_dir}")
        return True
        
    except Exception as e:
        # Error already handled and displayed in the compilation section
        # Just return False to indicate failure
        return False

def clean_cache():
    """Clean all build caches."""
    if CACHE_ROOT.exists():
        print(f"Cleaning cache directory: {CACHE_ROOT}")
        shutil.rmtree(CACHE_ROOT, ignore_errors=True)
        print("[OK] Cache cleaned")
    else:
        print("No cache to clean")

def show_status():
    """Show cache status."""
    if not CACHE_ROOT.exists():
        print("No build cache found")
        return
    
    env_dirs = list(CACHE_ROOT.glob("env_*"))
    if not env_dirs:
        print("No cached builds")
        return
    
    print(f"Found {len(env_dirs)} cached build environment(s):")
    for env_dir in env_dirs:
        env_hash = env_dir.name.replace("env_", "")
        cache_info_file = env_dir / "file_cache.json"
        module_file = env_dir / "cuda_extension.so"
        
        print(f"\n  Environment: {env_hash}")
        print(f"  Directory: {env_dir}")
        
        if module_file.exists():
            size_mb = module_file.stat().st_size / (1024 * 1024)
            print(f"  Module size: {size_mb:.2f} MB")
        
        if cache_info_file.exists():
            with open(cache_info_file, 'r') as f:
                cache = json.load(f)
            print(f"  Tracked files: {len(cache)}")
            for source in list(cache.keys())[:5]:  # Show first 5
                print(f"    - {source}")
            if len(cache) > 5:
                print(f"    ... and {len(cache) - 5} more")

def main():
    parser = argparse.ArgumentParser(
        description='Compile CUDA/C++ extensions with smart caching',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
This script provides smart caching for CUDA compilation:
- Incremental compilation: only changed files are recompiled (via ninja)
- Environment-aware: different TORCH_CUDA_ARCH_LIST gets separate cache
- Content-based validation: detects changes even with same timestamps
- Stable build directories: changing one file doesn't trigger full rebuild

How it works:
1. Build directory is determined by environment (TORCH_CUDA_ARCH_LIST, etc.)
2. Within that directory, ninja handles incremental compilation
3. File content hashes detect when files change despite same timestamps
4. When content changes, file is touched to trigger ninja rebuild

Examples:
  bash utils/compile.sh              # Auto-detect and compile
  bash utils/compile.sh -v           # Verbose (see what files compile)
  bash utils/compile.sh -f           # Force full rebuild
  bash utils/compile.sh --clean      # Clean all caches
  bash utils/compile.sh --status     # Show cache status
  
  # Different CUDA architectures get separate caches:
  TORCH_CUDA_ARCH_LIST="7.0" bash utils/compile.sh
  TORCH_CUDA_ARCH_LIST="8.0;8.6" bash utils/compile.sh
        '''
    )
    
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Show detailed compilation output')
    parser.add_argument('-f', '--force', action='store_true',
                        help='Force full recompilation')
    parser.add_argument('--clean', action='store_true',
                        help='Clean all compilation caches')
    parser.add_argument('--status', action='store_true',
                        help='Show cache status')
    
    args = parser.parse_args()
    
    if args.clean:
        clean_cache()
        return 0
    
    if args.status:
        show_status()
        return 0
    
    # Run compilation
    success = compile_with_cache(verbose=args.verbose, force_rebuild=args.force)
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())