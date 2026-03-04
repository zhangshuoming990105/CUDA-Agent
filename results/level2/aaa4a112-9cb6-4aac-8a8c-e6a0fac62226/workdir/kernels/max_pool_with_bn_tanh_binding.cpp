#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void max_pool_with_bn_tanh_launcher(
    float* output,
    const float* conv_out,
    const float* bn_weight,
    const float* bn_bias,
    const float* bn_running_mean,
    const float* bn_running_var,
    float eps,
    cudaStream_t stream);

torch::Tensor max_pool_with_bn_tanh_forward(
    torch::Tensor conv_out,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    float eps = 1e-05) {

    TORCH_CHECK(conv_out.is_cuda() && conv_out.scalar_type() == torch::kFloat32);
    TORCH_CHECK(bn_weight.is_cuda() && bn_weight.scalar_type() == torch::kFloat32);
    TORCH_CHECK(bn_bias.is_cuda() && bn_bias.scalar_type() == torch::kFloat32);
    TORCH_CHECK(bn_running_mean.is_cuda() && bn_running_mean.scalar_type() == torch::kFloat32);
    TORCH_CHECK(bn_running_var.is_cuda() && bn_running_var.scalar_type() == torch::kFloat32);

    auto output = torch::empty({512, 128, 17, 17}, conv_out.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    max_pool_with_bn_tanh_launcher(
        output.data_ptr<float>(),
        conv_out.data_ptr<float>(),
        bn_weight.data_ptr<float>(),
        bn_bias.data_ptr<float>(),
        bn_running_mean.data_ptr<float>(),
        bn_running_var.data_ptr<float>(),
        eps,
        stream
    );

    return output;
}

void register_max_pool_with_bn_tanh(pybind11::module& m) {
    m.def("max_pool_with_bn_tanh_forward", &max_pool_with_bn_tanh_forward,
          "Max pool with fused BN and Tanh",
          py::arg("conv_out"),
          py::arg("bn_weight"),
          py::arg("bn_bias"),
          py::arg("bn_running_mean"),
          py::arg("bn_running_var"),
          py::arg("eps") = 1e-05);
}

REGISTER_BINDING(max_pool_with_bn_tanh, register_max_pool_with_bn_tanh);
