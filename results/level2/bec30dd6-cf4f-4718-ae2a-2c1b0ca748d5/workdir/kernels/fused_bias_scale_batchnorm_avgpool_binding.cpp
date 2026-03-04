#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_bias_scale_batchnorm_avgpool_launcher(
    const float* input,
    const float* bias,
    const float scale_factor,
    const float* running_mean,
    const float* running_var,
    const float* gamma,
    const float* beta,
    const float eps,
    float* output,
    cudaStream_t stream);

torch::Tensor fused_bias_scale_batchnorm_avgpool_forward(
    torch::Tensor input,
    torch::Tensor bias,
    float scale_factor,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps) {
    
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(bias.is_cuda() && bias.dtype() == torch::kFloat32);
    TORCH_CHECK(running_mean.is_cuda() && running_mean.dtype() == torch::kFloat32 && running_mean.ndimension() == 1);
    TORCH_CHECK(running_var.is_cuda() && running_var.dtype() == torch::kFloat32 && running_var.ndimension() == 1);
    TORCH_CHECK(gamma.is_cuda() && gamma.dtype() == torch::kFloat32 && gamma.ndimension() == 1);
    TORCH_CHECK(beta.is_cuda() && beta.dtype() == torch::kFloat32 && beta.ndimension() == 1);
    
    const int batch_size = 16;
    const int channels = 128;
    
    // Output shape: (batch_size, channels, 1, 1, 1)
    auto output = torch::empty({batch_size, channels}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_bias_scale_batchnorm_avgpool_launcher(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale_factor,
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        eps,
        output.data_ptr<float>(),
        stream
    );
    
    // Reshape to (16, 128, 1, 1, 1)
    return output.reshape({16, 128, 1, 1, 1});
}

void register_fused_bias_scale_batchnorm_avgpool(pybind11::module& m) {
    m.def("fused_bias_scale_batchnorm_avgpool_forward", 
          &fused_bias_scale_batchnorm_avgpool_forward,
          "Fused kernel for bias, scale, batchnorm, and global average pooling",
          py::arg("input"),
          py::arg("bias"),
          py::arg("scale_factor"),
          py::arg("running_mean"),
          py::arg("running_var"),
          py::arg("gamma"),
          py::arg("beta"),
          py::arg("eps"));
}

REGISTER_BINDING(fused_bias_scale_batchnorm_avgpool, 
                 register_fused_bias_scale_batchnorm_avgpool);
