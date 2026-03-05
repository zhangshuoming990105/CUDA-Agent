#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_bias_add_activations_launcher(float* output, const float* input, const float* bias1, const float* bias2, int batch_size, int features, cudaStream_t stream);

torch::Tensor fused_bias_add_activations_forward(torch::Tensor input, torch::Tensor bias1, torch::Tensor bias2) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 2, "Input must be 2D tensor");

    TORCH_CHECK(bias1.is_cuda(), "bias1 must be a CUDA tensor");
    TORCH_CHECK(bias1.is_contiguous(), "bias1 must be contiguous");
    TORCH_CHECK(bias1.dtype() == torch::kFloat32, "bias1 must be float32");
    TORCH_CHECK(bias1.dim() == 1, "bias1 must be 1D tensor");

    TORCH_CHECK(bias2.is_cuda(), "bias2 must be a CUDA tensor");
    TORCH_CHECK(bias2.is_contiguous(), "bias2 must be contiguous");
    TORCH_CHECK(bias2.dtype() == torch::kFloat32, "bias2 must be float32");
    TORCH_CHECK(bias2.dim() == 1, "bias2 must be 1D tensor");

    auto output = torch::empty_like(input);

    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    fused_bias_add_activations_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        bias1.data_ptr<float>(),
        bias2.data_ptr<float>(),
        input.size(0),
        input.size(1),
        stream
    );

    return output;
}

void register_fused_bias_add_activations(pybind11::module& m) {
    m.def("fused_bias_add_activations_forward", &fused_bias_add_activations_forward,
          "Fused bias addition and activations forward pass",
          py::arg("input"),
          py::arg("bias1"),
          py::arg("bias2"));
}

REGISTER_BINDING(fused_bias_add_activations, register_fused_bias_add_activations);
