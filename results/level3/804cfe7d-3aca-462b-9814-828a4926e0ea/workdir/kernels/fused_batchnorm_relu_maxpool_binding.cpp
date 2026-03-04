#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_batchnorm_relu_maxpool_launcher(const float* input, const float* weight, const float* bias,
                                                     const float* running_mean, const float* running_var,
                                                     float eps, float* output, int batch_size, int channels,
                                                     int height, int width, cudaStream_t stream);

torch::Tensor fused_batchnorm_relu_maxpool_forward(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                                  torch::Tensor running_mean, torch::Tensor running_var,
                                                  float eps) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 4, "Input must be 4D tensor");
    TORCH_CHECK(input.size(2) % 2 == 0 && input.size(3) % 2 == 0, "Input height and width must be even");

    auto output = torch::empty({input.size(0), input.size(1), input.size(2)/2, input.size(3)/2},
                               input.options());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_batchnorm_relu_maxpool_launcher(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        output.data_ptr<float>(),
        input.size(0),
        input.size(1),
        input.size(2),
        input.size(3),
        stream
    );

    return output;
}

void register_fused_batchnorm_relu_maxpool(pybind11::module& m) {
    m.def("fused_batchnorm_relu_maxpool_forward", &fused_batchnorm_relu_maxpool_forward,
          "Fused BatchNorm + ReLU + MaxPool 2x2 forward",
          py::arg("input"),
          py::arg("weight"),
          py::arg("bias"),
          py::arg("running_mean"),
          py::arg("running_var"),
          py::arg("eps"));
}

REGISTER_BINDING(fused_batchnorm_relu_maxpool, register_fused_batchnorm_relu_maxpool);
