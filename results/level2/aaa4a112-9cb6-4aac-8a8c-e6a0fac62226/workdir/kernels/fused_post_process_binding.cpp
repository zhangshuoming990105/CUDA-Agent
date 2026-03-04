#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_post_process_launcher(
    float* output,
    const float* conv_out,
    const float* bn_weight,
    const float* bn_bias,
    const float* bn_running_mean,
    const float* bn_running_var,
    const float* gn_weight,
    const float* gn_bias,
    float eps,
    cudaStream_t stream);

torch::Tensor fused_post_process_forward(
    torch::Tensor conv_out,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    torch::Tensor gn_weight,
    torch::Tensor gn_bias,
    float eps = 1e-05) {

    TORCH_CHECK(conv_out.is_cuda() && conv_out.scalar_type() == torch::kFloat32);
    TORCH_CHECK(bn_weight.is_cuda() && bn_weight.scalar_type() == torch::kFloat32);
    TORCH_CHECK(bn_bias.is_cuda() && bn_bias.scalar_type() == torch::kFloat32);
    TORCH_CHECK(bn_running_mean.is_cuda() && bn_running_mean.scalar_type() == torch::kFloat32);
    TORCH_CHECK(bn_running_var.is_cuda() && bn_running_var.scalar_type() == torch::kFloat32);
    TORCH_CHECK(gn_weight.is_cuda() && gn_weight.scalar_type() == torch::kFloat32);
    TORCH_CHECK(gn_bias.is_cuda() && gn_bias.scalar_type() == torch::kFloat32);

    // Output shape: batch_size, out_channels, 17, 17
    auto output = torch::empty({512, 128, 17, 17}, conv_out.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_post_process_launcher(
        output.data_ptr<float>(),
        conv_out.data_ptr<float>(),
        bn_weight.data_ptr<float>(),
        bn_bias.data_ptr<float>(),
        bn_running_mean.data_ptr<float>(),
        bn_running_var.data_ptr<float>(),
        gn_weight.data_ptr<float>(),
        gn_bias.data_ptr<float>(),
        eps,
        stream
    );

    return output;
}

void register_fused_post_process(pybind11::module& m) {
    m.def("fused_post_process_forward", &fused_post_process_forward,
          "Fused post process (BN + Tanh + MaxPool + GN)",
          py::arg("conv_out"),
          py::arg("bn_weight"),
          py::arg("bn_bias"),
          py::arg("bn_running_mean"),
          py::arg("bn_running_var"),
          py::arg("gn_weight"),
          py::arg("gn_bias"),
          py::arg("eps") = 1e-05);
}

REGISTER_BINDING(fused_post_process, register_fused_post_process);
