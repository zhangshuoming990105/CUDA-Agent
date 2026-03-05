#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void conv_bias_instance_norm_divide_launcher(float* output, const float* input, const float* bias, cudaStream_t stream);

torch::Tensor conv_bias_instance_norm_divide_forward(torch::Tensor input, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 4, "Input must be 4D tensor");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D tensor");
    
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    conv_bias_instance_norm_divide_launcher(output.data_ptr<float>(), input.data_ptr<float>(), bias.data_ptr<float>(), stream);
    
    return output;
}

void register_conv_bias_instance_norm_divide(pybind11::module& m) {
    m.def("conv_bias_instance_norm_divide_forward", &conv_bias_instance_norm_divide_forward, "Fused conv bias + instance norm + divide by 2.0 forward");
}

REGISTER_BINDING(conv_bias_instance_norm_divide, register_conv_bias_instance_norm_divide);
