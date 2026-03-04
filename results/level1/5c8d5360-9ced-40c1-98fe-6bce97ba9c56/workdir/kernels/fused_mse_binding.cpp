#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_mse_launcher(
    float* output,
    const float* predictions,
    const float* targets,
    cudaStream_t stream
);

torch::Tensor fused_mse_forward(torch::Tensor predictions, torch::Tensor targets) {
    TORCH_CHECK(predictions.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(targets.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(predictions.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(targets.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(predictions.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(targets.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(predictions.scalar_type() == targets.scalar_type(), "Inputs must have same dtype");
    TORCH_CHECK(predictions.numel() == targets.numel(), "Inputs must have same number of elements");

    auto output = torch::empty({}, predictions.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_mse_launcher(
        output.data_ptr<float>(),
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        stream
    );

    return output;
}

void register_fused_mse(pybind11::module& m) {
    m.def("fused_mse_forward", &fused_mse_forward,
          "Fused MSE forward",
          py::arg("predictions"),
          py::arg("targets"));
}

REGISTER_BINDING(fused_mse, register_fused_mse);
