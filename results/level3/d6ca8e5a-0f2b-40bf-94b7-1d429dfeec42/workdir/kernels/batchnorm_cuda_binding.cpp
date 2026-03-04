
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void batchnorm_forward_launcher(const float* x, const float* weight, const float* bias,
                                          const float* running_mean, const float* running_var,
                                          float eps, float* output, int N, int C, int H, int W);

extern "C" void batchnorm_relu_forward_launcher(const float* x, const float* weight, const float* bias,
                                                const float* running_mean, const float* running_var,
                                                float eps, float* output, int N, int C, int H, int W);

extern "C" void batchnorm_relu6_forward_launcher(const float* x, const float* weight, const float* bias,
                                                 const float* running_mean, const float* running_var,
                                                 float eps, float* output, int N, int C, int H, int W);

torch::Tensor batchnorm_forward(torch::Tensor x, torch::Tensor weight, torch::Tensor bias,
                                 torch::Tensor running_mean, torch::Tensor running_var,
                                 float eps) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(x.dim() == 4, "Input must be 4D tensor");
    
    auto output = torch::empty_like(x);
    
    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);
    
    batchnorm_forward_launcher(x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
                               running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
                               eps, output.data_ptr<float>(), N, C, H, W);
    
    return output;
}

torch::Tensor batchnorm_relu_forward(torch::Tensor x, torch::Tensor weight, torch::Tensor bias,
                                      torch::Tensor running_mean, torch::Tensor running_var,
                                      float eps) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(x.dim() == 4, "Input must be 4D tensor");
    
    auto output = torch::empty_like(x);
    
    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);
    
    batchnorm_relu_forward_launcher(x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
                                    running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
                                    eps, output.data_ptr<float>(), N, C, H, W);
    
    return output;
}

torch::Tensor batchnorm_relu6_forward(torch::Tensor x, torch::Tensor weight, torch::Tensor bias,
                                       torch::Tensor running_mean, torch::Tensor running_var,
                                       float eps) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(x.dim() == 4, "Input must be 4D tensor");
    
    auto output = torch::empty_like(x);
    
    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);
    
    batchnorm_relu6_forward_launcher(x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
                                     running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
                                     eps, output.data_ptr<float>(), N, C, H, W);
    
    return output;
}

void register_batchnorm_cuda(pybind11::module& m) {
    m.def("batchnorm_forward", &batchnorm_forward, "BatchNorm forward",
          py::arg("x"), py::arg("weight"), py::arg("bias"),
          py::arg("running_mean"), py::arg("running_var"), py::arg("eps"));
    
    m.def("batchnorm_relu_forward", &batchnorm_relu_forward, "BatchNorm + ReLU forward",
          py::arg("x"), py::arg("weight"), py::arg("bias"),
          py::arg("running_mean"), py::arg("running_var"), py::arg("eps"));
    
    m.def("batchnorm_relu6_forward", &batchnorm_relu6_forward, "BatchNorm + ReLU6 forward",
          py::arg("x"), py::arg("weight"), py::arg("bias"),
          py::arg("running_mean"), py::arg("running_var"), py::arg("eps"));
}

REGISTER_BINDING(batchnorm_cuda, register_batchnorm_cuda);
