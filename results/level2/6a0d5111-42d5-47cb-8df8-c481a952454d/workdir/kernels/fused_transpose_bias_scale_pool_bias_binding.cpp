#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_transpose_bias_scale_pool_bias_launcher(float* output, const float* input, const float* conv_bias, const float* extra_bias, float scale1, float scale2, cudaStream_t stream);

torch::Tensor fused_transpose_bias_scale_pool_bias_forward(torch::Tensor input, torch::Tensor conv_bias, torch::Tensor extra_bias, float scale1, float scale2) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(conv_bias.is_cuda(), "Conv bias must be a CUDA tensor");
    TORCH_CHECK(conv_bias.is_contiguous(), "Conv bias must be contiguous");
    TORCH_CHECK(conv_bias.dtype() == torch::kFloat32, "Conv bias must be float32");
    TORCH_CHECK(conv_bias.sizes() == torch::IntArrayRef({16}), "Conv bias must be shape (16,)");
    
    TORCH_CHECK(extra_bias.is_cuda(), "Extra bias must be a CUDA tensor");
    TORCH_CHECK(extra_bias.is_contiguous(), "Extra bias must be contiguous");
    TORCH_CHECK(extra_bias.dtype() == torch::kFloat32, "Extra bias must be float32");
    TORCH_CHECK(extra_bias.sizes() == torch::IntArrayRef({16}), "Extra bias must be shape (16,)");
    
    // Output shape: (128, 16, 15, 31, 31)
    auto output = torch::empty({128, 16, 15, 31, 31}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_transpose_bias_scale_pool_bias_launcher(output.data_ptr<float>(), input.data_ptr<float>(), conv_bias.data_ptr<float>(), extra_bias.data_ptr<float>(), scale1, scale2, stream);
    
    return output;
}

void register_fused_transpose_bias_scale_pool_bias(pybind11::module& m) {
    m.def("fused_transpose_bias_scale_pool_bias_forward", &fused_transpose_bias_scale_pool_bias_forward,
          "Fused conv bias, scale1, avgpool, extra bias, scale2 forward",
          py::arg("input"), py::arg("conv_bias"), py::arg("extra_bias"), py::arg("scale1"), py::arg("scale2"));
}

REGISTER_BINDING(fused_transpose_bias_scale_pool_bias, register_fused_transpose_bias_scale_pool_bias);
