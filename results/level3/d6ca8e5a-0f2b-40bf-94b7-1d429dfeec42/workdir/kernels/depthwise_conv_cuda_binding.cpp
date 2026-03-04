
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void depthwise_conv_3x3_forward_launcher(const float* input, const float* weight, float* output,
                                                   int batch_size, int in_channels, int in_h, int in_w,
                                                   int stride, int padding);

torch::Tensor depthwise_conv_3x3_forward(torch::Tensor input, torch::Tensor weight,
                                         int stride, int padding) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 4, "Input must be 4D tensor");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D tensor");
    TORCH_CHECK(weight.size(1) == 1, "Depthwise convolution weight must have output channels 1");
    TORCH_CHECK(weight.size(2) == 3 && weight.size(3) == 3, "Depthwise convolution weight must be 3x3 kernel");
    
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_h = input.size(2);
    int in_w = input.size(3);
    
    int out_h = (in_h + 2 * padding - 3) / stride + 1;
    int out_w = (in_w + 2 * padding - 3) / stride + 1;
    
    auto output = torch::empty({batch_size, in_channels, out_h, out_w}, input.options());
    
    depthwise_conv_3x3_forward_launcher(input.data_ptr<float>(), weight.data_ptr<float>(),
                                       output.data_ptr<float>(), batch_size, in_channels, in_h, in_w,
                                       stride, padding);
    
    return output;
}

void register_depthwise_conv_cuda(pybind11::module& m) {
    m.def("depthwise_conv_3x3_forward", &depthwise_conv_3x3_forward, "Depthwise 3x3 convolution forward",
          py::arg("input"), py::arg("weight"), py::arg("stride"), py::arg("padding"));
}

REGISTER_BINDING(depthwise_conv_cuda, register_depthwise_conv_cuda);
