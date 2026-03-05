
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_div_gelu_launcher(float* output, const float* input, cudaStream_t stream);

torch::Tensor fused_div_gelu_forward(torch::Tensor input) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");

    auto output = torch::empty_like(input);

    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    fused_div_gelu_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        stream
    );

    return output;
}

void register_fused_div_gelu(pybind11::module& m) {
    m.def("fused_div_gelu_forward", &fused_div_gelu_forward,
          "Fused division + Gelu forward",
          py::arg("input"));
}

REGISTER_BINDING(fused_div_gelu, register_fused_div_gelu);
