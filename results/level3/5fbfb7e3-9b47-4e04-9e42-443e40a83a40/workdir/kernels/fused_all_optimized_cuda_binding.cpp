
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_all_optimized_launcher(const float* input, 
                                             const float* bn_weight, const float* bn_bias, 
                                             const float* running_mean, const float* running_var,
                                             const float* conv_weight, float* output, cudaStream_t stream);

torch::Tensor fused_all_optimized_forward(torch::Tensor input, 
                                          torch::Tensor bn_weight, torch::Tensor bn_bias, 
                                          torch::Tensor running_mean, torch::Tensor running_var,
                                          torch::Tensor conv_weight) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.sizes() == torch::IntArrayRef({128, 32, 256, 256}), "Input shape must be (128, 32, 256, 256)");
    
    TORCH_CHECK(bn_weight.is_cuda(), "BN weight must be a CUDA tensor");
    TORCH_CHECK(bn_weight.dtype() == torch::kFloat32, "BN weight must be float32");
    TORCH_CHECK(bn_weight.sizes() == torch::IntArrayRef({32}), "BN weight shape must be (32)");
    
    TORCH_CHECK(bn_bias.is_cuda(), "BN bias must be a CUDA tensor");
    TORCH_CHECK(bn_bias.dtype() == torch::kFloat32, "BN bias must be float32");
    TORCH_CHECK(bn_bias.sizes() == torch::IntArrayRef({32}), "BN bias shape must be (32)");
    
    TORCH_CHECK(running_mean.is_cuda(), "Running mean must be a CUDA tensor");
    TORCH_CHECK(running_mean.dtype() == torch::kFloat32, "Running mean must be float32");
    TORCH_CHECK(running_mean.sizes() == torch::IntArrayRef({32}), "Running mean shape must be (32)");
    
    TORCH_CHECK(running_var.is_cuda(), "Running var must be a CUDA tensor");
    TORCH_CHECK(running_var.dtype() == torch::kFloat32, "Running var must be float32");
    TORCH_CHECK(running_var.sizes() == torch::IntArrayRef({32}), "Running var shape must be (32)");
    
    TORCH_CHECK(conv_weight.is_cuda(), "Conv weight must be a CUDA tensor");
    TORCH_CHECK(conv_weight.dtype() == torch::kFloat32, "Conv weight must be float32");
    TORCH_CHECK(conv_weight.sizes() == torch::IntArrayRef({64, 32, 1, 1}), "Conv weight shape must be (64, 32, 1, 1)");
    
    // Create output tensor
    auto output = torch::empty({128, 64, 128, 128}, input.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_all_optimized_launcher(
        input.data_ptr<float>(),
        bn_weight.data_ptr<float>(),
        bn_bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        conv_weight.data_ptr<float>(),
        output.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_fused_all_optimized_cuda(pybind11::module& m) {
    m.def("fused_all_optimized_forward", &fused_all_optimized_forward, "Optimized fused batchnorm + relu + 1x1 convolution + 2x2 average pooling forward");
}

REGISTER_BINDING(fused_all_optimized_cuda, register_fused_all_optimized_cuda);
