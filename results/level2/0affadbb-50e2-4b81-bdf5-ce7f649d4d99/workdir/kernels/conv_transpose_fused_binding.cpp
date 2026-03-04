#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_post_conv_launcher(float* output, const float* conv_out, const float* conv_bias, const float* extra_bias, cudaStream_t stream);

torch::Tensor fused_post_conv_forward(torch::Tensor conv_out, torch::Tensor conv_bias, torch::Tensor extra_bias) {
    TORCH_CHECK(conv_out.is_cuda() && conv_out.scalar_type() == torch::kFloat32);
    TORCH_CHECK(conv_bias.is_cuda() && conv_bias.scalar_type() == torch::kFloat32);
    TORCH_CHECK(extra_bias.is_cuda() && extra_bias.scalar_type() == torch::kFloat32);
    
    auto output = torch::empty_like(conv_out);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_post_conv_launcher(output.data_ptr<float>(), conv_out.data_ptr<float>(), conv_bias.data_ptr<float>(), extra_bias.data_ptr<float>(), stream);
    
    return output;
}

void register_conv_transpose_fused(pybind11::module& m) {
    m.def("fused_post_conv_forward", &fused_post_conv_forward,
          "Fused post-convolution operations including bias",
          py::arg("conv_out"), py::arg("conv_bias"), py::arg("extra_bias"));
}

REGISTER_BINDING(conv_transpose_fused, register_conv_transpose_fused);
