#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

// Declare launcher from .cu file
extern "C" void l1_normalization_launcher(
    float* output,
    const float* input,
    cudaStream_t stream
);

// PyTorch wrapper
torch::Tensor l1_normalization_forward(torch::Tensor input) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    auto output = torch::empty_like(input);
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    l1_normalization_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        stream
    );
    
    return output;
}

// Registration function
void register_l1_normalization(pybind11::module& m) {
    m.def("l1_normalization_forward", &l1_normalization_forward, 
          "L1 normalization forward");
}

// Auto-register
REGISTER_BINDING(l1_normalization, register_l1_normalization);
