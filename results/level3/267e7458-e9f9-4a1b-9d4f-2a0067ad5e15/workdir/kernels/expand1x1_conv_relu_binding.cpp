#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void expand1x1_conv_relu_launcher(float* output, const float* input, const float* weight, const float* bias, cudaStream_t stream);

torch::Tensor expand1x1_conv_relu_forward(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    
    TORCH_CHECK(input.ndimension() == 4, "Input must be 4D tensor");
    
    auto output = torch::empty({128, 64, 256, 256}, input.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    expand1x1_conv_relu_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        stream
    );

    return output;
}

void register_expand1x1_conv_relu(pybind11::module& m) {
    m.def("expand1x1_conv_relu_forward", &expand1x1_conv_relu_forward, "Expand 1x1 convolution + ReLU fusion");
}

REGISTER_BINDING(expand1x1_conv_relu, register_expand1x1_conv_relu);