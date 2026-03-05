#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_bias_mish_mish_launcher(float* output, const float* bias, const float* input, cudaStream_t stream);

torch::Tensor fused_bias_mish_mish_forward(torch::Tensor input, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");

    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");

    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");

    auto output = torch::empty_like(input);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    fused_bias_mish_mish_launcher(output.data_ptr<float>(), bias.data_ptr<float>(), input.data_ptr<float>(), stream);

    return output;
}

void register_fused_bias_mish(pybind11::module& m) {
    m.def("fused_bias_mish_mish_forward", &fused_bias_mish_mish_forward, "Fused bias + mish + mish forward");
}

REGISTER_BINDING(fused_bias_mish, register_fused_bias_mish);
