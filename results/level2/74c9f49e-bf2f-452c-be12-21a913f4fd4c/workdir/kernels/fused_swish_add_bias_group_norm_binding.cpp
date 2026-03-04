#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_swish_add_bias_group_norm_launcher(float* output, const float* input, const float* bias1, const float* gn_weight, const float* gn_bias, int batch_size, int out_features, int num_groups, cudaStream_t stream);

torch::Tensor fused_swish_add_bias_group_norm_forward(torch::Tensor input, torch::Tensor bias1, torch::Tensor gn_weight, torch::Tensor gn_bias, int num_groups) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(bias1.is_cuda(), "Bias1 must be a CUDA tensor");
    TORCH_CHECK(bias1.is_contiguous(), "Bias1 must be contiguous");
    TORCH_CHECK(bias1.dtype() == torch::kFloat32, "Bias1 must be float32");
    
    TORCH_CHECK(gn_weight.is_cuda(), "GN Weight must be a CUDA tensor");
    TORCH_CHECK(gn_weight.is_contiguous(), "GN Weight must be contiguous");
    TORCH_CHECK(gn_weight.dtype() == torch::kFloat32, "GN Weight must be float32");
    
    TORCH_CHECK(gn_bias.is_cuda(), "GN Bias must be a CUDA tensor");
    TORCH_CHECK(gn_bias.is_contiguous(), "GN Bias must be contiguous");
    TORCH_CHECK(gn_bias.dtype() == torch::kFloat32, "GN Bias must be float32");
    
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    int batch_size = input.size(0);
    int out_features = input.size(1);
    
    fused_swish_add_bias_group_norm_launcher(output.data_ptr<float>(), input.data_ptr<float>(), bias1.data_ptr<float>(), gn_weight.data_ptr<float>(), gn_bias.data_ptr<float>(), batch_size, out_features, num_groups, stream);
    
    return output;
}

void register_fused_swish_add_bias_group_norm(pybind11::module& m) {
    m.def("fused_swish_add_bias_group_norm_forward", &fused_swish_add_bias_group_norm_forward, "Fused swish, bias addition and group norm", py::arg("input"), py::arg("bias1"), py::arg("gn_weight"), py::arg("gn_bias"), py::arg("num_groups"));
}

REGISTER_BINDING(fused_swish_add_bias_group_norm, register_fused_swish_add_bias_group_norm);
