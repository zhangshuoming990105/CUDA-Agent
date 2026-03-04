#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void smooth_l1_loss_mean_launcher(float* output, const float* predictions, const float* targets);

torch::Tensor smooth_l1_loss_mean_forward(torch::Tensor predictions, torch::Tensor targets) {
    // Input validation
    TORCH_CHECK(predictions.is_cuda(), "Input predictions must be a CUDA tensor");
    TORCH_CHECK(targets.is_cuda(), "Input targets must be a CUDA tensor");
    TORCH_CHECK(predictions.is_contiguous(), "Input predictions must be contiguous");
    TORCH_CHECK(targets.is_contiguous(), "Input targets must be contiguous");
    TORCH_CHECK(predictions.dtype() == torch::kFloat32, "Input predictions must be float32");
    TORCH_CHECK(targets.dtype() == torch::kFloat32, "Input targets must be float32");
    TORCH_CHECK(predictions.scalar_type() == targets.scalar_type(), "Input predictions and targets must have the same scalar type");
    TORCH_CHECK(predictions.dim() == 2, "Input predictions must be 2D tensor");
    TORCH_CHECK(targets.dim() == 2, "Input targets must be 2D tensor");
    TORCH_CHECK(predictions.sizes() == targets.sizes(), "Input predictions and targets must have the same shape");
    TORCH_CHECK(predictions.sizes() == torch::IntArrayRef({32768, 32768}), "Input shape must be (32768, 32768)");

    auto output = torch::empty({}, predictions.options());

    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    smooth_l1_loss_mean_launcher(
        output.data_ptr<float>(),
        predictions.data_ptr<float>(),
        targets.data_ptr<float>()
    );

    return output;
}

void register_smooth_l1_loss(pybind11::module& m) {
    m.def("smooth_l1_loss_mean_forward", &smooth_l1_loss_mean_forward,
          "Smooth L1 loss with mean reduction",
          py::arg("predictions"),
          py::arg("targets"));
}

REGISTER_BINDING(smooth_l1_loss, register_smooth_l1_loss);
