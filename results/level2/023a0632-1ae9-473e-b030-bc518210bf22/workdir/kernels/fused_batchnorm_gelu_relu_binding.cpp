#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_batchnorm_gelu_relu_launcher(
    const float* x,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    float* output,
    cudaStream_t stream
);

torch::Tensor fused_batchnorm_gelu_relu_forward(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var) {
    
    TORCH_CHECK(x.is_cuda(), "Input x must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "Input weight must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "Input bias must be a CUDA tensor");
    TORCH_CHECK(running_mean.is_cuda(), "Input running_mean must be a CUDA tensor");
    TORCH_CHECK(running_var.is_cuda(), "Input running_var must be a CUDA tensor");
    
    TORCH_CHECK(x.is_contiguous(), "Input x must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "Input weight must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "Input bias must be contiguous");
    TORCH_CHECK(running_mean.is_contiguous(), "Input running_mean must be contiguous");
    TORCH_CHECK(running_var.is_contiguous(), "Input running_var must be contiguous");
    
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input x must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Input weight must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Input bias must be float32");
    TORCH_CHECK(running_mean.dtype() == torch::kFloat32, "Input running_mean must be float32");
    TORCH_CHECK(running_var.dtype() == torch::kFloat32, "Input running_var must be float32");
    
    TORCH_CHECK(x.dim() == 2 && x.size(1) == weight.size(0), 
               "Input x must be 2D with x.size(1) == weight.size(0)");
    
    auto output = torch::empty_like(x);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_batchnorm_gelu_relu_launcher(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        output.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_fused_batchnorm_gelu_relu(pybind11::module& m) {
    m.def("fused_batchnorm_gelu_relu_forward", &fused_batchnorm_gelu_relu_forward,
          "Fused BatchNorm + GELU + ReLU forward",
          py::arg("x"),
          py::arg("weight"),
          py::arg("bias"),
          py::arg("running_mean"),
          py::arg("running_var"));
}

REGISTER_BINDING(fused_batchnorm_gelu_relu, register_fused_batchnorm_gelu_relu);
