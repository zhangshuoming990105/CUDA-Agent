#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_gelu_groupnorm_launcher(
    float* output,
    const float* input,
    const float* gn_weight,
    const float* gn_bias,
    int batch_size,
    int channels,
    int height,
    int width,
    int num_groups,
    cudaStream_t stream
);

torch::Tensor fused_gelu_groupnorm_forward(
    torch::Tensor input,
    torch::Tensor gn_weight,
    torch::Tensor gn_bias,
    int batch_size,
    int channels,
    int height,
    int width,
    int num_groups) {

    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");

    TORCH_CHECK(gn_weight.is_cuda(), "Group norm weight must be a CUDA tensor");
    TORCH_CHECK(gn_weight.is_contiguous(), "Group norm weight must be contiguous");
    TORCH_CHECK(gn_weight.dtype() == torch::kFloat32, "Group norm weight must be float32");

    TORCH_CHECK(gn_bias.is_cuda(), "Group norm bias must be a CUDA tensor");
    TORCH_CHECK(gn_bias.is_contiguous(), "Group norm bias must be contiguous");
    TORCH_CHECK(gn_bias.dtype() == torch::kFloat32, "Group norm bias must be float32");

    auto output = torch::empty_like(input);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_gelu_groupnorm_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        gn_weight.data_ptr<float>(),
        gn_bias.data_ptr<float>(),
        batch_size,
        channels,
        height,
        width,
        num_groups,
        stream
    );

    return output;
}

void register_fused_gelu_groupnorm(pybind11::module& m) {
    m.def("fused_gelu_groupnorm_forward", &fused_gelu_groupnorm_forward,
          "Fused GELU and GroupNorm forward",
          py::arg("input"),
          py::arg("gn_weight"),
          py::arg("gn_bias"),
          py::arg("batch_size"),
          py::arg("channels"),
          py::arg("height"),
          py::arg("width"),
          py::arg("num_groups"));
}

REGISTER_BINDING(fused_gelu_groupnorm, register_fused_gelu_groupnorm);
