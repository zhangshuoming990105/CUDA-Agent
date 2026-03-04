#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void optimized_pointwise_conv_launcher(const float* input, const float* weight, const float* bias, float* output, cudaStream_t stream);

torch::Tensor optimized_pointwise_conv_forward(torch::Tensor input, torch::Tensor weight, std::optional<torch::Tensor> bias) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 4, "Input must be 4D tensor");
    TORCH_CHECK(input.size(0) == 16, "Input batch size must be 16");
    TORCH_CHECK(input.size(1) == 64, "Input channels must be 64");
    TORCH_CHECK(input.size(2) == 1024, "Input height must be 1024");
    TORCH_CHECK(input.size(3) == 1024, "Input width must be 1024");
    
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D tensor");
    TORCH_CHECK(weight.size(0) == 128, "Weight output channels must be 128");
    TORCH_CHECK(weight.size(1) == 64, "Weight input channels must be 64");
    TORCH_CHECK(weight.size(2) == 1, "Weight kernel height must be 1");
    TORCH_CHECK(weight.size(3) == 1, "Weight kernel width must be 1");
    
    if (bias) {
        TORCH_CHECK(bias->is_cuda(), "Bias must be a CUDA tensor");
        TORCH_CHECK(bias->is_contiguous(), "Bias must be contiguous");
        TORCH_CHECK(bias->dtype() == torch::kFloat32, "Bias must be float32");
        TORCH_CHECK(bias->dim() == 1, "Bias must be 1D");
        TORCH_CHECK(bias->numel() == 128, "Bias numel must match output channels (128)");
    }
    
    // Create output tensor
    auto output = torch::empty({16, 128, 1024, 1024}, input.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    optimized_pointwise_conv_launcher(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias ? bias->data_ptr<float>() : nullptr,
        output.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_optimized_pointwise_conv(pybind11::module& m) {
    m.def("optimized_pointwise_conv_forward", &optimized_pointwise_conv_forward, 
          "Optimized pointwise convolution forward",
          py::arg("input"),
          py::arg("weight"),
          py::arg("bias") = torch::Tensor());
}

REGISTER_BINDING(optimized_pointwise_conv, register_optimized_pointwise_conv);
