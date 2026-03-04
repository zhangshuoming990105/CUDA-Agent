#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_hinge_loss_sum_launcher(float* output, const float* predictions, const float* targets, cudaStream_t stream);

torch::Tensor fused_hinge_loss_forward(torch::Tensor predictions, torch::Tensor targets) {
    // Input validation
    TORCH_CHECK(predictions.is_cuda(), "Predictions must be a CUDA tensor");
    TORCH_CHECK(targets.is_cuda(), "Targets must be a CUDA tensor");
    TORCH_CHECK(predictions.is_contiguous(), "Predictions must be contiguous");
    TORCH_CHECK(targets.is_contiguous(), "Targets must be contiguous");
    TORCH_CHECK(predictions.dtype() == torch::kFloat32, "Predictions must be float32");
    TORCH_CHECK(targets.dtype() == torch::kFloat32, "Targets must be float32");

    auto output = torch::empty(1, predictions.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_hinge_loss_sum_launcher(
        output.data_ptr<float>(),
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        stream
    );

    return output[0];
}

void register_hinge_loss(pybind11::module& m) {
    m.def("fused_hinge_loss_forward", &fused_hinge_loss_forward,
          "Fused hinge loss sum calculation",
          py::arg("predictions"),
          py::arg("targets"));
}

REGISTER_BINDING(hinge_loss, register_hinge_loss);
