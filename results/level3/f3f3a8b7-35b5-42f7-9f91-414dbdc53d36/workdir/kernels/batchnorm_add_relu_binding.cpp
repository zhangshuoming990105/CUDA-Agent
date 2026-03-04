#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_batchnorm_add_relu_launcher(float* output, const float* input,
                                                   const float* identity,
                                                   const float* weight, const float* bias,
                                                   const float* running_mean, const float* running_var,
                                                   float eps, int n, int c, int h, int w,
                                                   cudaStream_t stream);

torch::Tensor batchnorm_add_relu_forward(torch::Tensor input, torch::Tensor identity,
                                          torch::Tensor weight, torch::Tensor bias,
                                          torch::Tensor running_mean, torch::Tensor running_var,
                                          float eps) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(identity.is_cuda(), "Identity must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(identity.is_contiguous(), "Identity must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 4, "Input must be 4D tensor");
    
    auto output = torch::empty_like(input);
    
    int n = input.size(0);
    int c = input.size(1);
    int h = input.size(2);
    int w = input.size(3);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    fused_batchnorm_add_relu_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        identity.data_ptr<float>(),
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

void register_batchnorm_add_relu(pybind11::module& m) {
    m.def("batchnorm_add_relu_forward", &batchnorm_add_relu_forward, 
          "Fused batch norm with addition and relu forward",
          py::arg("input"),
          py::arg("identity"),
          py::arg("weight"),
          py::arg("bias"),
          py::arg("running_mean"),
          py::arg("running_var"),
          py::arg("eps"));
}

REGISTER_BINDING(batchnorm_add_relu, register_batchnorm_add_relu);
