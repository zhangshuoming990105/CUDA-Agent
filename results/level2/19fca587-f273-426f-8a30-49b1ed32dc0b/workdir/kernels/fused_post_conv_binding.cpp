#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_post_conv_launcher(float* output, const float* conv_out, const float* scaling_factor, const float* bias, cudaStream_t stream);

torch::Tensor fused_post_conv_forward(torch::Tensor conv_out, torch::Tensor scaling_factor, torch::Tensor bias) {
    TORCH_CHECK(conv_out.is_cuda() && conv_out.is_contiguous() && conv_out.dtype() == torch::kFloat32);
    TORCH_CHECK(scaling_factor.is_cuda() && scaling_factor.is_contiguous() && scaling_factor.dtype() == torch::kFloat32);
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.dtype() == torch::kFloat32);

    auto output = torch::empty_like(conv_out);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_post_conv_launcher(output.data_ptr<float>(), conv_out.data_ptr<float>(), scaling_factor.data_ptr<float>(), bias.data_ptr<float>(), stream);

    return output;
}

void register_fused_post_conv(pybind11::module& m) {
    m.def("fused_post_conv_forward", &fused_post_conv_forward, "Fused post-convolution operations",
          py::arg("conv_out"), py::arg("scaling_factor"), py::arg("bias"));
}

REGISTER_BINDING(fused_post_conv, register_fused_post_conv);
