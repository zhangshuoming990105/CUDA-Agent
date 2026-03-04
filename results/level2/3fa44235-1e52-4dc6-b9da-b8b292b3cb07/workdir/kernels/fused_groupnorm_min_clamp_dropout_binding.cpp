// PyTorch binding for fused kernel
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_groupnorm_min_clamp_dropout_launcher(
    float* output, const float* input, const float* gamma, const float* beta,
    float eps, int batch_size, int channels, int depth, int height, int width,
    int groups, float min_val, float max_val, float dropout_p);

torch::Tensor fused_groupnorm_min_clamp_dropout_forward(
    torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
    float eps, int batch_size, int channels, int depth, int height, int width,
    int groups, float min_val, float max_val, float dropout_p) {

    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");

    auto output = torch::empty_like(input);

    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    fused_groupnorm_min_clamp_dropout_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        eps,
        batch_size,
        channels,
        depth,
        height,
        width,
        groups,
        min_val,
        max_val,
        dropout_p
    );

    return output;
}

void register_fused_groupnorm_min_clamp_dropout(pybind11::module& m) {
    m.def("fused_groupnorm_min_clamp_dropout_forward",
          &fused_groupnorm_min_clamp_dropout_forward,
          "Fused kernel for group norm, min, clamp, and dropout",
          py::arg("input"),
          py::arg("gamma"),
          py::arg("beta"),
          py::arg("eps"),
          py::arg("batch_size"),
          py::arg("channels"),
          py::arg("depth"),
          py::arg("height"),
          py::arg("width"),
          py::arg("groups"),
          py::arg("min_val"),
          py::arg("max_val"),
          py::arg("dropout_p"));
}

REGISTER_BINDING(fused_groupnorm_min_clamp_dropout, register_fused_groupnorm_min_clamp_dropout);
