#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_pool_sigmoid_sum_launcher(const float* input, float* output, cudaStream_t stream);

torch::Tensor fused_pool_sigmoid_sum_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.sizes() == torch::IntArrayRef({128, 64, 382, 382}), "Input shape must be [128, 64, 382, 382]");

    auto output = torch::empty({128}, input.options());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_pool_sigmoid_sum_launcher(input.data_ptr<float>(), output.data_ptr<float>(), stream);

    return output;
}

void register_fused_pool_sigmoid_sum(pybind11::module& m) {
    m.def("fused_pool_sigmoid_sum_forward", &fused_pool_sigmoid_sum_forward,
          "Fused average pooling + sigmoid + sum",
          py::arg("input"));
}

REGISTER_BINDING(fused_pool_sigmoid_sum, register_fused_pool_sigmoid_sum);
