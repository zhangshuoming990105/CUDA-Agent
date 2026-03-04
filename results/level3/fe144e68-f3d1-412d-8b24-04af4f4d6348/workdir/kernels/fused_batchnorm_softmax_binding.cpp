#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_batchnorm_softmax_launcher(float* output, const float* input,
                                                 const float* weight, const float* bias,
                                                 const float* running_mean, const float* running_var,
                                                 float eps, int batch_size, int channels,
                                                 int height, int width);

torch::Tensor fused_batchnorm_softmax_forward(torch::Tensor input, 
                                               torch::Tensor weight, 
                                               torch::Tensor bias, 
                                               torch::Tensor running_mean, 
                                               torch::Tensor running_var,
                                               float eps) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 4, "Input must be 4D tensor");
    
    TORCH_CHECK(weight.is_cuda() && weight.dtype() == torch::kFloat32 && weight.ndimension() == 1);
    TORCH_CHECK(bias.is_cuda() && bias.dtype() == torch::kFloat32 && bias.ndimension() == 1);
    TORCH_CHECK(running_mean.is_cuda() && running_mean.dtype() == torch::kFloat32 && running_mean.ndimension() == 1);
    TORCH_CHECK(running_var.is_cuda() && running_var.dtype() == torch::kFloat32 && running_var.ndimension() == 1);
    
    int batch_size = input.size(0);
    int channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    
    auto output = torch::empty_like(input);
    
    // Call CUDA launcher
    fused_batchnorm_softmax_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        batch_size,
        channels,
        height,
        width
    );
    
    return output;
}

void register_fused_batchnorm_softmax(pybind11::module& m) {
    m.def("fused_batchnorm_softmax_forward", &fused_batchnorm_softmax_forward, 
          "Fused BatchNorm + Softmax on last dimension",
          py::arg("input"),
          py::arg("weight"),
          py::arg("bias"),
          py::arg("running_mean"),
          py::arg("running_var"),
          py::arg("eps") = 1e-05);
}

REGISTER_BINDING(fused_batchnorm_softmax, register_fused_batchnorm_softmax);
