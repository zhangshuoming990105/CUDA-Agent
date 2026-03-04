
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_bias_hardswish_launcher(
    float* output,
    const float* input,
    const float* bias);

torch::Tensor fused_bias_hardswish_forward(
    torch::Tensor input,
    torch::Tensor bias) {
    
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    
    // Create output tensor
    auto output = torch::empty_like(input);
    
    // Call CUDA launcher
    fused_bias_hardswish_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        bias.data_ptr<float>()
    );
    
    return output;
}

void register_fused_bias_hardswish(pybind11::module& m) {
    m.def("fused_bias_hardswish_forward", &fused_bias_hardswish_forward,
          "Fused Bias + HardSwish activation",
          py::arg("input"),
          py::arg("bias"));
}

REGISTER_BINDING(fused_bias_hardswish, register_fused_bias_hardswish);
