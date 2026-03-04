#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_activations_launcher(float* output, const float* input, int batch_size, int features, cudaStream_t stream);

torch::Tensor fused_activations_forward(torch::Tensor input) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 2, "Input must be 2D tensor");

    auto output = torch::empty_like(input);

    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    fused_activations_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        input.size(0),
        input.size(1),
        stream
    );

    return output;
}

void register_fused_activations(pybind11::module& m) {
    m.def("fused_activations_forward", &fused_activations_forward,
          "Fused activations forward pass",
          py::arg("input"));
}

REGISTER_BINDING(fused_activations, register_fused_activations);
