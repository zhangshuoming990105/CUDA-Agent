#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"
#include <vector>

// Use PyTorch's depthwise convolution implementation instead of custom kernel
torch::Tensor depthwise_conv_forward(torch::Tensor input, torch::Tensor weight,
                                      std::vector<int> stride, std::vector<int> padding, std::vector<int> dilation) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    
    // Convert int vectors to long vectors
    std::vector<long> stride_long(stride.begin(), stride.end());
    std::vector<long> padding_long(padding.begin(), padding.end());
    std::vector<long> dilation_long(dilation.begin(), dilation.end());
    
    // Use PyTorch's native depthwise convolution
    return torch::conv2d(input, weight, torch::Tensor(), stride_long, padding_long, dilation_long, input.size(1));
}

void register_depthwise_conv(pybind11::module& m) {
    m.def("depthwise_conv_forward", &depthwise_conv_forward, 
          "Depthwise Convolution forward",
          py::arg("input"), py::arg("weight"),
          py::arg("stride"), py::arg("padding"), py::arg("dilation"));
}

REGISTER_BINDING(depthwise_conv, register_depthwise_conv);