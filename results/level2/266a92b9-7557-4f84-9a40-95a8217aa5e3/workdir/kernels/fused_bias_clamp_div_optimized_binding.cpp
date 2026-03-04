#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_bias_clamp_div_optimized_launcher(float* output, const float* conv_out, const float* bias, float min_val, float divisor, cudaStream_t stream);

torch::Tensor fused_bias_clamp_div_optimized_forward(torch::Tensor conv_out, torch::Tensor bias, float min_val, float divisor) {
    TORCH_CHECK(conv_out.is_cuda(), "Conv output must be a CUDA tensor");
    TORCH_CHECK(conv_out.is_contiguous(), "Conv output must be contiguous");
    TORCH_CHECK(conv_out.dtype() == torch::kFloat32, "Conv output must be float32");

    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");

    auto output = torch::empty_like(conv_out);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_bias_clamp_div_optimized_launcher(
        output.data_ptr<float>(),
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        min_val,
        divisor,
        stream
    );

    return output;
}

void register_fused_bias_clamp_div_optimized(pybind11::module& m) {
    m.def("fused_bias_clamp_div_optimized_forward", &fused_bias_clamp_div_optimized_forward,
          "Optimized fused bias, clamp and divide kernel",
          py::arg("conv_out"),
          py::arg("bias"),
          py::arg("min_val"),
          py::arg("divisor"));
}

REGISTER_BINDING(fused_bias_clamp_div_optimized, register_fused_bias_clamp_div_optimized);
