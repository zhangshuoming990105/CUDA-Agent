// PyTorch binding for fused ReLU + GroupNorm kernel
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_relu_groupnorm_launcher(const float* x, const float* gamma, const float* beta, float* output, cudaStream_t stream);

torch::Tensor fused_relu_groupnorm_forward(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta) {
    TORCH_CHECK(x.is_cuda(), "Input must be CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input must be float32");
    
    TORCH_CHECK(gamma.is_cuda(), "Gamma must be CUDA tensor");
    TORCH_CHECK(gamma.dtype() == torch::kFloat32, "Gamma must be float32");
    
    TORCH_CHECK(beta.is_cuda(), "Beta must be CUDA tensor");
    TORCH_CHECK(beta.dtype() == torch::kFloat32, "Beta must be float32");

    auto output = torch::empty_like(x);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_relu_groupnorm_launcher(x.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(), output.data_ptr<float>(), stream);

    return output;
}

void register_fused_relu_groupnorm(pybind11::module& m) {
    m.def("fused_relu_groupnorm_forward", &fused_relu_groupnorm_forward,
          "Fused ReLU + GroupNorm forward");
}

REGISTER_BINDING(fused_relu_groupnorm, register_fused_relu_groupnorm);