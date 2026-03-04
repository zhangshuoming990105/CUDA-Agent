#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void optimized_fused_layernorm_gelu_launcher(float* output, const float* input, const float* weight, const float* bias, float eps, cudaStream_t stream);

torch::Tensor optimized_fused_layernorm_gelu_forward(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    TORCH_CHECK(weight.ndimension() == 1, "Weight must be 1D");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    TORCH_CHECK(bias.ndimension() == 1, "Bias must be 1D");

    auto output = torch::empty_like(input);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    optimized_fused_layernorm_gelu_launcher(output.data_ptr<float>(), input.data_ptr<float>(), 
                                           weight.data_ptr<float>(), bias.data_ptr<float>(), 
                                           eps, stream);

    return output;
}

void register_optimized_fused_layernorm_gelu(pybind11::module& m) {
    m.def("optimized_fused_layernorm_gelu_forward", &optimized_fused_layernorm_gelu_forward, 
          "Optimized Fused LayerNorm + GELU forward",
          py::arg("input"), py::arg("weight"), py::arg("bias"), py::arg("eps"));
}

REGISTER_BINDING(optimized_fused_layernorm_gelu, register_optimized_fused_layernorm_gelu);
