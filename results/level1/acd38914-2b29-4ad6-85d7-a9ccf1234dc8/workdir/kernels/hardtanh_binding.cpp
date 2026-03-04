// Use this two headers to replace torch/extension.h for faster compilation
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

// Declare launcher from .cu file
extern "C" void hardtanh_launcher(float* output, const float* input, int64_t n, cudaStream_t stream);

// PyTorch wrapper
torch::Tensor hardtanh_forward(torch::Tensor input) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");

    auto output = torch::empty_like(input);

    // Get current CUDA stream (correct way)
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    hardtanh_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        input.numel(),
        stream
    );

    return output;
}

// Registration function
void register_hardtanh(pybind11::module& m) {
    m.def("hardtanh_forward", &hardtanh_forward,
          "HardTanh forward",
          py::arg("input"));
}

// Auto-register
REGISTER_BINDING(hardtanh, register_hardtanh);