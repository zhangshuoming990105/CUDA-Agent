// PyTorch binding for optimized fused min and tanh kernel
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

// Declare launcher from .cu file
extern "C" void fused_min_tanh_optimized_launcher(
    float* output,
    const float* input,
    cudaStream_t stream
);

// PyTorch wrapper
torch::Tensor fused_min_tanh_optimized_forward(torch::Tensor input) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.sizes() == torch::IntArrayRef({128, 64, 254, 254}), "Input must have shape [128, 64, 254, 254]");
    
    auto output = torch::empty({128, 1, 254, 254}, input.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_min_tanh_optimized_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        stream
    );
    
    return output;
}

// Registration function
void register_fused_min_tanh_optimized(pybind11::module& m) {
    m.def("fused_min_tanh_optimized_forward", &fused_min_tanh_optimized_forward, \
          "Optimized fused min along channel and tanh twice");
}

// Auto-register
REGISTER_BINDING(fused_min_tanh_optimized, register_fused_min_tanh_optimized);
