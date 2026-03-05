// Use this two headers to replace torch/extension.h for faster compilation
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

// Declare launcher from .cu file
extern "C" void logsumexp_activation_launcher(
    float* output,
    const float* linear_out,
    cudaStream_t stream
);

// PyTorch wrapper
torch::Tensor logsumexp_activation_forward(torch::Tensor linear_out) {
    // Input validation
    TORCH_CHECK(linear_out.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(linear_out.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(linear_out.dtype() == torch::kFloat32, "Input must be float32");
    
    // Output shape: (batch_size, 1)
    auto output = torch::empty({1024, 1}, linear_out.options());
    
    // Get current CUDA stream (correct way)
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    logsumexp_activation_launcher(
        output.data_ptr<float>(),
        linear_out.data_ptr<float>(),
        stream
    );
    
    return output;
}

// Registration function
void register_logsumexp_activation(pybind11::module& m) {
    m.def("logsumexp_activation_forward", &logsumexp_activation_forward, 
          "LogSumExp + Activation forward");
}

// Auto-register
REGISTER_BINDING(logsumexp_activation, register_logsumexp_activation);
