#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_conv_bias_add_hardswish_launcher(float* output, const float* conv_out_no_bias, 
                                                      const float* conv_bias, const float* add_input, 
                                                      cudaStream_t stream);

torch::Tensor fused_conv_bias_add_hardswish_forward(torch::Tensor conv_out_no_bias, torch::Tensor conv_bias, torch::Tensor add_input) {
    TORCH_CHECK(conv_out_no_bias.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(conv_out_no_bias.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(conv_out_no_bias.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(conv_bias.is_cuda() && conv_bias.scalar_type() == torch::kFloat32);
    TORCH_CHECK(add_input.is_cuda() && add_input.scalar_type() == torch::kFloat32);
    
    auto output = torch::empty_like(conv_out_no_bias);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_conv_bias_add_hardswish_launcher(output.data_ptr<float>(), conv_out_no_bias.data_ptr<float>(), 
                                          conv_bias.data_ptr<float>(), add_input.data_ptr<float>(), stream);
    
    return output;
}

void register_fused_conv_bias_add_hardswish(pybind11::module& m) {
    m.def("fused_conv_bias_add_hardswish_forward", &fused_conv_bias_add_hardswish_forward, 
          "Fused conv bias add hardswish forward");
}

REGISTER_BINDING(fused_conv_bias_add_hardswish, register_fused_conv_bias_add_hardswish);
