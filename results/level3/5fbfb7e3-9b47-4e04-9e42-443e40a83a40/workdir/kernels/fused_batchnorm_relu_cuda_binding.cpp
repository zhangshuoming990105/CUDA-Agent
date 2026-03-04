
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_batchnorm_relu_launcher(const float* input, const float* weight, const float* bias, const float* running_mean, const float* running_var, float* output, cudaStream_t stream);

torch::Tensor fused_batchnorm_relu_forward(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.sizes() == torch::IntArrayRef({128, 32, 256, 256}), "Input shape must be (128, 32, 256, 256)");
    
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    TORCH_CHECK(weight.sizes() == torch::IntArrayRef({32}), "Weight shape must be (32)");
    
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");
    TORCH_CHECK(bias.sizes() == torch::IntArrayRef({32}), "Bias shape must be (32)");
    
    TORCH_CHECK(running_mean.is_cuda(), "Running mean must be a CUDA tensor");
    TORCH_CHECK(running_mean.dtype() == torch::kFloat32, "Running mean must be float32");
    TORCH_CHECK(running_mean.sizes() == torch::IntArrayRef({32}), "Running mean shape must be (32)");
    
    TORCH_CHECK(running_var.is_cuda(), "Running var must be a CUDA tensor");
    TORCH_CHECK(running_var.dtype() == torch::kFloat32, "Running var must be float32");
    TORCH_CHECK(running_var.sizes() == torch::IntArrayRef({32}), "Running var shape must be (32)");
    
    // Create output tensor
    auto output = torch::empty_like(input);
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_batchnorm_relu_launcher(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        output.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_fused_batchnorm_relu_cuda(pybind11::module& m) {
    m.def("fused_batchnorm_relu_forward", &fused_batchnorm_relu_forward, "Fused batchnorm + relu forward");
}

REGISTER_BINDING(fused_batchnorm_relu_cuda, register_fused_batchnorm_relu_cuda);
