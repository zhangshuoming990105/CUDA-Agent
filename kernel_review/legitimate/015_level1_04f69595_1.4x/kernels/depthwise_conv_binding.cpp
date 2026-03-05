#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void depthwise_conv_launcher(const float* input, const float* weight, float* output);

torch::Tensor depthwise_conv_forward(torch::Tensor input, torch::Tensor weight) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    
    auto output = torch::empty({32, 128, 126, 250}, input.options());
    
    depthwise_conv_launcher(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>()
    );
    
    return output;
}

void register_depthwise_conv(pybind11::module& m) {
    m.def("depthwise_conv_forward", &depthwise_conv_forward, \
          "Depthwise 2D convolution forward",\
          py::arg("input"),\
          py::arg("weight"));
}

REGISTER_BINDING(depthwise_conv, register_depthwise_conv);
