// PyTorch binding for fused swish kernel
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_swish_launcher(float* output, const float* input, int64_t n, cudaStream_t stream);

torch::Tensor fused_swish_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == torch::kFloat32);

    auto output = torch::empty_like(input);

    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    fused_swish_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        input.numel(),
        stream);

    return output;
}

void register_fused_swish(pybind11::module& m) {
    m.def("fused_swish_forward", &fused_swish_forward,
          "Fused swish forward");
}

REGISTER_BINDING(fused_swish, register_fused_swish);
