// Use these two headers to replace torch/extension.h for faster compilation
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

// Declare launcher from .cu file
extern "C" void avg_pool_11x11_launcher(
    const float* input,
    float* output,
    cudaStream_t stream
);

// PyTorch wrapper
torch::Tensor avg_pool_11x11_forward(torch::Tensor input) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");

    auto output = torch::empty({16, 64, 186, 186}, input.options());

    // Get current CUDA stream (correct way)
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    avg_pool_11x11_launcher(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        stream
    );

    return output;
}

// Registration function
void register_avg_pool_11x11(pybind11::module& m) {
    m.def("avg_pool_11x11_forward", &avg_pool_11x11_forward,
          "Average pooling 11x11 forward",
          py::arg("input"));
}

// Auto-register
REGISTER_BINDING(avg_pool_11x11, register_avg_pool_11x11);