#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_multiply_leaky_relu_launcher(float* output, const float* gemm_out);

torch::Tensor fused_multiply_leaky_relu_forward(torch::Tensor gemm_out) {
    TORCH_CHECK(gemm_out.is_cuda(), "Input must be CUDA tensor");
    TORCH_CHECK(gemm_out.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(gemm_out.dtype() == torch::kFloat32, "Input must be float32");

    auto output = torch::empty_like(gemm_out);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_multiply_leaky_relu_launcher(output.data_ptr<float>(), gemm_out.data_ptr<float>());

    return output;
}

void register_fused_multiply_leaky_relu(pybind11::module& m) {
    m.def("fused_multiply_leaky_relu_forward", &fused_multiply_leaky_relu_forward,
          "Fused multiply and leaky relu forward");
}

REGISTER_BINDING(fused_multiply_leaky_relu, register_fused_multiply_leaky_relu);