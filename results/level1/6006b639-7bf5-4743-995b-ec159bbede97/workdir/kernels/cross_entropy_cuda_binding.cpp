#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"
#include <ATen/ATen.h>

extern "C" void fused_cross_entropy_launcher(float* loss_output, float* temp_losses, const float* logits, const long* targets, cudaStream_t stream);

std::tuple<torch::Tensor, torch::Tensor> fused_cross_entropy_forward(torch::Tensor logits, torch::Tensor targets) {
    // Input validation
    TORCH_CHECK(logits.is_cuda(), "Input logits must be a CUDA tensor");
    TORCH_CHECK(logits.is_contiguous(), "Input logits must be contiguous");
    TORCH_CHECK(logits.dtype() == torch::kFloat32, "Input logits must be float32");
    TORCH_CHECK(targets.is_cuda(), "Input targets must be a CUDA tensor");
    TORCH_CHECK(targets.is_contiguous(), "Input targets must be contiguous");
    TORCH_CHECK(targets.dtype() == torch::kLong, "Input targets must be long");
    TORCH_CHECK(logits.size(0) == targets.size(0), "Logits and targets must have same batch size");
    TORCH_CHECK(logits.size(1) == 4096, "Logits must have 4096 classes");

    auto loss_output = torch::empty(1, logits.options());
    auto temp_losses = torch::empty({32768}, logits.options());

    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    fused_cross_entropy_launcher(
        loss_output.data_ptr<float>(),
        temp_losses.data_ptr<float>(),
        logits.data_ptr<float>(),
        targets.data_ptr<long>(),
        stream
    );

    return std::make_tuple(loss_output[0], temp_losses);
}

void register_fused_cross_entropy(pybind11::module& m) {
    m.def("fused_cross_entropy_forward", &fused_cross_entropy_forward,
          "Fused Cross Entropy Forward with Softmax",
          py::arg("logits"),
          py::arg("targets"));
}

REGISTER_BINDING(fused_cross_entropy, register_fused_cross_entropy);
