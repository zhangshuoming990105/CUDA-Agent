#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_tanh_scale_bias_maxpool_launcher(float* output, const float* conv_out, const float* bias);

torch::Tensor fused_tanh_scale_bias_maxpool(torch::Tensor conv_out, torch::Tensor bias) {
    TORCH_CHECK(conv_out.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(conv_out.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(conv_out.dtype() == torch::kFloat32, "Input must be float32");

    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");

    // Create output tensor
    auto output = torch::empty({128, 64, 63, 63}, conv_out.options());

    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    fused_tanh_scale_bias_maxpool_launcher(
        output.data_ptr<float>(),
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>()
    );

    return output;
}

void register_fused_tanh_scale_bias_maxpool(pybind11::module& m) {
    m.def("fused_tanh_scale_bias_maxpool", &fused_tanh_scale_bias_maxpool,
          "Fused tanh, scaling, bias addition, and max pooling kernel",
          py::arg("conv_out"), py::arg("bias"));
}

REGISTER_BINDING(fused_tanh_scale_bias_maxpool, register_fused_tanh_scale_bias_maxpool);