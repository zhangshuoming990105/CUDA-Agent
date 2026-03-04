#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_batchnorm_relu_launcher(float* output, const float* input, 
                                              const float* weight, const float* bias,
                                              const float* running_mean, const float* running_var,
                                              float eps, int n, int c, int h, int w,
                                              cudaStream_t stream);

extern "C" void batchnorm_launcher(float* output, const float* input, 
                                   const float* weight, const float* bias,
                                   const float* running_mean, const float* running_var,
                                   float eps, int n, int c, int h, int w,
                                   cudaStream_t stream);

torch::Tensor batchnorm_relu_forward(torch::Tensor input, torch::Tensor weight, 
                                      torch::Tensor bias, torch::Tensor running_mean,
                                      torch::Tensor running_var, float eps) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 4, "Input must be 4D tensor");
    
    auto output = torch::empty_like(input);
    
    int n = input.size(0);
    int c = input.size(1);
    int h = input.size(2);
    int w = input.size(3);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_batchnorm_relu_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        n, c, h, w,
        stream
    );
    
    return output;
}

torch::Tensor batchnorm_forward(torch::Tensor input, torch::Tensor weight, 
                                 torch::Tensor bias, torch::Tensor running_mean,
                                 torch::Tensor running_var, float eps) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 4, "Input must be 4D tensor");
    
    auto output = torch::empty_like(input);
    
    int n = input.size(0);
    int c = input.size(1);
    int h = input.size(2);
    int w = input.size(3);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    batchnorm_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        n, c, h, w,
        stream
    );
    
    return output;
}

void register_batchnorm_relu(pybind11::module& m) {
    m.def("batchnorm_relu_forward", &batchnorm_relu_forward, 
          "Fused batch norm with relu forward",
          py::arg("input"),
          py::arg("weight"),
          py::arg("bias"),
          py::arg("running_mean"),
          py::arg("running_var"),
          py::arg("eps"));
    
    m.def("batchnorm_forward", &batchnorm_forward, 
          "Batch norm forward",
          py::arg("input"),
          py::arg("weight"),
          py::arg("bias"),
          py::arg("running_mean"),
          py::arg("running_var"),
          py::arg("eps"));
}

REGISTER_BINDING(batchnorm_relu, register_batchnorm_relu);
