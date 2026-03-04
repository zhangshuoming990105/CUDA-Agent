// PyTorch binding for fused hardswish kernel
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_hardswish_launcher(float* output, const float* input, int64_t n, cudaStream_t stream);

torch::Tensor fused_hardswish_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == torch::kFloat32);

    auto output = torch::empty_like(input);

    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    fused_hardswish_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        input.numel(),
        stream);

    return output;
}

void register_fused_hardswish(pybind11::module& m) {
    m.def("fused_hardswish_forward", &fused_hardswish_forward,
          "Fused hardswish forward");
}

REGISTER_BINDING(fused_hardswish, register_fused_hardswish);
