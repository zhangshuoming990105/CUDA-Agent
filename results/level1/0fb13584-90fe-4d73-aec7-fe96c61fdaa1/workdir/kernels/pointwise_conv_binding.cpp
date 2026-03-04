#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void pointwise_conv_launcher(const float* input, const float* weight, float* output);

torch::Tensor pointwise_conv_forward(torch::Tensor input, torch::Tensor weight) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    
    auto output = torch::empty({16, 128, 512, 512}, input.options());
    
    pointwise_conv_launcher(input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>());
    
    return output;
}

void register_pointwise_conv(pybind11::module& m) {
    m.def("pointwise_conv_forward", &pointwise_conv_forward, "Pointwise Convolution Forward",
          py::arg("input"), py::arg("weight"));
}

REGISTER_BINDING(pointwise_conv, register_pointwise_conv);
