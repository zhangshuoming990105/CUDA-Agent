// PyTorch binding for fused swish + group norm + hardswish kernel
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_swish_groupnorm_hardswish_launcher(const float* x, const float* gamma, const float* beta,
                                                        float* output, float* mean, float* var);

torch::Tensor fused_swish_groupnorm_hardswish_forward(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32);
    TORCH_CHECK(gamma.is_cuda() && gamma.scalar_type() == torch::kFloat32 && gamma.ndimension() == 1);
    TORCH_CHECK(beta.is_cuda() && beta.scalar_type() == torch::kFloat32 && beta.ndimension() == 1);

    auto output = torch::empty_like(x);

    // Create temporary mean and var tensors
    auto mean = torch::empty({128 * 4}, x.options());
    auto var = torch::empty({128 * 4}, x.options());

    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // Call CUDA launcher
    fused_swish_groupnorm_hardswish_launcher(
        x.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        mean.data_ptr<float>(),
        var.data_ptr<float>()
    );

    return output;
}

void register_fused_swish_groupnorm_hardswish(pybind11::module& m) {
    m.def("fused_swish_groupnorm_hardswish_forward", 
          &fused_swish_groupnorm_hardswish_forward,
          "Fused swish + group norm + hardswish forward",
          py::arg("x"), py::arg("gamma"), py::arg("beta"));
}

REGISTER_BINDING(fused_swish_groupnorm_hardswish, register_fused_swish_groupnorm_hardswish);
