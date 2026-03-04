#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void batchnorm_relu6_launcher(float* output, const float* input, const float* weight, const float* bias,
                                           const float* running_mean, const float* running_var, float eps,
                                           int batch_size, int channels, int height, int width,
                                           cudaStream_t stream);

torch::Tensor batchnorm_relu6_forward(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                       torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 4, "Input must be 4D tensor");
    
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    batchnorm_relu6_launcher(output.data_ptr<float>(), input.data_ptr<float>(), 
                           weight.data_ptr<float>(), bias.data_ptr<float>(),
                           running_mean.data_ptr<float>(), running_var.data_ptr<float>(), eps,
                           input.size(0), input.size(1), input.size(2), input.size(3),
                           stream);
    
    return output;
}

void register_batchnorm_relu6(pybind11::module& m) {
    m.def("batchnorm_relu6_forward", &batchnorm_relu6_forward, 
          "BatchNorm with ReLU6 forward",
          py::arg("input"), py::arg("weight"), py::arg("bias"),
          py::arg("running_mean"), py::arg("running_var"), py::arg("eps"));
}

REGISTER_BINDING(batchnorm_relu6, register_batchnorm_relu6);