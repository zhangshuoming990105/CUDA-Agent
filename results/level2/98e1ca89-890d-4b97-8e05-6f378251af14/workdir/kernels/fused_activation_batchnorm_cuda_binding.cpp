#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_activation_batchnorm_launcher(const float* input, const float* conv_bias,
                                                   const float* bn_weight, const float* bn_bias,
                                                   const float* running_mean, const float* running_var,
                                                   float* output, float eps,
                                                   int batch_size, int channels, int height, int width,
                                                   cudaStream_t stream);

torch::Tensor fused_activation_batchnorm_forward(torch::Tensor input, torch::Tensor conv_bias,
                                                 torch::Tensor bn_weight, torch::Tensor bn_bias,
                                                 torch::Tensor running_mean, torch::Tensor running_var,
                                                 float eps) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 4, "Input must be 4D tensor");

    auto output = torch::empty_like(input);

    int batch_size = input.size(0);
    int channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_activation_batchnorm_launcher(input.data_ptr<float>(), conv_bias.data_ptr<float>(),
                                        bn_weight.data_ptr<float>(), bn_bias.data_ptr<float>(),
                                        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
                                        output.data_ptr<float>(), eps, batch_size, channels, height, width, stream);

    return output;
}

void register_fused_activation_batchnorm_cuda(pybind11::module& m) {
    m.def("fused_activation_batchnorm_forward", &fused_activation_batchnorm_forward, "Fused Activation + BatchNorm Forward");
}

REGISTER_BINDING(fused_activation_batchnorm_cuda, register_fused_activation_batchnorm_cuda);
