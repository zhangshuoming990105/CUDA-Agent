#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_scale_pool_bias_launcher(float* output, const float* input, const float* bias, float scale1, float scale2, cudaStream_t stream);

torch::Tensor fused_scale_pool_bias_forward(torch::Tensor input, torch::Tensor bias, float scale1, float scale2) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    TORCH_CHECK(bias.sizes() == torch::IntArrayRef({16}), "Bias must be shape (16,)");
    
    // Output shape: (128, 16, 15, 31, 31)
    auto output = torch::empty({128, 16, 15, 31, 31}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_scale_pool_bias_launcher(output.data_ptr<float>(), input.data_ptr<float>(), bias.data_ptr<float>(), scale1, scale2, stream);
    
    return output;
}

void register_fused_scale_pool_bias(pybind11::module& m) {
    m.def("fused_scale_pool_bias_forward", &fused_scale_pool_bias_forward,
          "Fused scale1, avgpool, bias, scale2 forward",
          py::arg("input"), py::arg("bias"), py::arg("scale1"), py::arg("scale2"));
}

REGISTER_BINDING(fused_scale_pool_bias, register_fused_scale_pool_bias);
