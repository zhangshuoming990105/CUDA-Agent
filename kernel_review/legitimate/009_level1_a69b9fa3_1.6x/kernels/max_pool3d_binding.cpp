#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void max_pool3d_launcher(float* output, const float* input, cudaStream_t stream);

torch::Tensor max_pool3d_forward(torch::Tensor input) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 5, "Input must be 5D tensor");

    // Create output tensor
    auto output = torch::empty({16, 32, 62, 62, 62}, input.options());

    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    max_pool3d_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        stream
    );

    return output;
}

void register_max_pool3d(pybind11::module& m) {
    m.def("max_pool3d_forward", &max_pool3d_forward, "Max Pool 3D forward");
}

REGISTER_BINDING(max_pool3d, register_max_pool3d);
