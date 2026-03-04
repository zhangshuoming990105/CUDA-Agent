// PyTorch binding for custom 3D convolution kernel
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void custom_3dconv_launcher(float* output, const float* input, const float* weight, const float* bias, const float* sum_tensor, cudaStream_t stream);

torch::Tensor custom_3dconv_forward(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor sum_tensor) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.dtype() == torch::kFloat32);
    TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() && weight.dtype() == torch::kFloat32);
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.dtype() == torch::kFloat32);
    TORCH_CHECK(sum_tensor.is_cuda() && sum_tensor.is_contiguous() && sum_tensor.dtype() == torch::kFloat32);
    
    auto output = torch::empty({128, 64, 14, 62, 62}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    custom_3dconv_launcher(output.data_ptr<float>(), input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), sum_tensor.data_ptr<float>(), stream);
    
    return output;
}

void register_custom_3dconv(pybind11::module& m) {
    m.def("custom_3dconv_forward", &custom_3dconv_forward, "Custom 3D convolution with fused post operations",
          py::arg("input"), py::arg("weight"), py::arg("bias"), py::arg("sum_tensor"));
}

REGISTER_BINDING(custom_3dconv, register_custom_3dconv);
