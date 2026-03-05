#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_maxpool_sum_launcher(const float* input, float* output, cudaStream_t stream);

torch::Tensor fused_maxpool_sum_forward(torch::Tensor input) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 5, "Input must be 5D tensor");
    TORCH_CHECK(input.size(0) == 16, "Input batch size must be 16");
    TORCH_CHECK(input.size(1) == 64, "Input channels must be 64");
    TORCH_CHECK(input.size(2) == 63, "Input depth must be 63");
    TORCH_CHECK(input.size(3) == 63, "Input height must be 63");
    TORCH_CHECK(input.size(4) == 63, "Input width must be 63");

    // Create output tensor: [16, 1, 10, 10, 10]
    auto output = torch::empty({16, 1, 10, 10, 10}, input.options());

    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    fused_maxpool_sum_launcher(input.data_ptr<float>(), output.data_ptr<float>(), stream);

    return output;
}

void register_fused_maxpool_sum(pybind11::module& m) {
    m.def("fused_maxpool_sum_forward", &fused_maxpool_sum_forward,
          "Fused MaxPool3D + Sum Forward",
          py::arg("input"));
}

REGISTER_BINDING(fused_maxpool_sum, register_fused_maxpool_sum);
