#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void depthwise_conv_launcher(float* output, const float* input, const float* weight,
                                        int batch_size, int channels, int height, int width, int stride,
                                        cudaStream_t stream);

torch::Tensor depthwise_conv_forward(torch::Tensor input, torch::Tensor weight, int stride) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    TORCH_CHECK(weight.ndimension() == 4, "Weight must be 4D");
    TORCH_CHECK(weight.size(1) == 1, "Weight must have 1 channel per output feature");
    TORCH_CHECK(weight.size(2) == 3 && weight.size(3) == 3, "Weight must be 3x3");
    
    int batch_size = input.size(0);
    int channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    
    // Calculate output dimensions
    int output_height = (height + 2 * 1 - 3) / stride + 1; // padding=1, kernel=3
    int output_width = (width + 2 * 1 - 3) / stride + 1;
    
    // Create output tensor
    auto output = torch::empty({batch_size, channels, output_height, output_width}, input.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    depthwise_conv_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        batch_size,
        channels,
        height,
        width,
        stride,
        stream
    );
    
    return output;
}

void register_depthwise_conv(pybind11::module& m) {
    m.def("depthwise_conv_forward", &depthwise_conv_forward, 
          "Depthwise Convolution Forward",
          py::arg("input"),
          py::arg("weight"),
          py::arg("stride"));
}

REGISTER_BINDING(depthwise_conv, register_depthwise_conv);