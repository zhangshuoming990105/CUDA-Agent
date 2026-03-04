// PyTorch binding for fused ConvBias + Mish + Tanh kernel
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_conv_bias_mish_tanh_launcher(float* output, const float* input, const float* bias, cudaStream_t stream);

torch::Tensor fused_conv_bias_mish_tanh_forward(torch::Tensor input, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    TORCH_CHECK(bias.ndimension() == 1 && bias.size(0) == 64, "Bias must be (64,)");
    
    auto shape = input.sizes();
    TORCH_CHECK(shape[0] == 16 && shape[1] == 64 && shape[2] == 30 && shape[3] == 62 && shape[4] == 62, 
               "Input shape must be (16, 64, 30, 62, 62)");
    
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_conv_bias_mish_tanh_launcher(output.data_ptr<float>(), input.data_ptr<float>(), bias.data_ptr<float>(), stream);
    
    return output;
}

void register_fused_conv_bias_mish_tanh(pybind11::module& m) {
    m.def("fused_conv_bias_mish_tanh_forward", &fused_conv_bias_mish_tanh_forward, 
          "Fused Conv Bias + Mish + Tanh forward",
          py::arg("input"), py::arg("bias"));
}

REGISTER_BINDING(fused_conv_bias_mish_tanh, register_fused_conv_bias_mish_tanh);
