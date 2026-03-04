#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_scale_batchnorm_launcher(
    const float* gemm_out,
    const float* scale,
    const float* bn_weight,
    const float* bn_bias,
    const float* running_mean,
    const float* running_var,
    float eps,
    float* output,
    cudaStream_t stream);

torch::Tensor fused_scale_batchnorm_forward(
    torch::Tensor gemm_out,
    torch::Tensor scale,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps) {

    TORCH_CHECK(gemm_out.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(scale.is_cuda(), "Scale must be a CUDA tensor");
    TORCH_CHECK(bn_weight.is_cuda(), "BN weight must be a CUDA tensor");
    TORCH_CHECK(bn_bias.is_cuda(), "BN bias must be a CUDA tensor");
    TORCH_CHECK(running_mean.is_cuda(), "Running mean must be a CUDA tensor");
    TORCH_CHECK(running_var.is_cuda(), "Running var must be a CUDA tensor");

    auto output = torch::empty_like(gemm_out);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_scale_batchnorm_launcher(
        gemm_out.data_ptr<float>(),
        scale.data_ptr<float>(),
        bn_weight.data_ptr<float>(),
        bn_bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        output.data_ptr<float>(),
        stream
    );

    return output;
}

void register_fused_scale_batchnorm(pybind11::module& m) {
    m.def("fused_scale_batchnorm_forward", &fused_scale_batchnorm_forward,
          "Fused scale and batch normalization forward",
          py::arg("gemm_out"),
          py::arg("scale"),
          py::arg("bn_weight"),
          py::arg("bn_bias"),
          py::arg("running_mean"),
          py::arg("running_var"),
          py::arg("eps"));
}

REGISTER_BINDING(fused_scale_batchnorm, register_fused_scale_batchnorm);
