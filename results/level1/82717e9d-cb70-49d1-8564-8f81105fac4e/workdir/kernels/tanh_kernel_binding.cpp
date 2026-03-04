#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void tanh_kernel_launcher(float* output, const float* input, int64_t n, cudaStream_t stream);

torch::Tensor tanh_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");

    auto output = torch::empty_like(input);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    tanh_kernel_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        input.numel(),
        stream
    );

    return output;
}

void register_tanh_kernel(pybind11::module& m) {
    m.def("tanh_forward", &tanh_forward, "Tanh forward pass using custom CUDA kernel");
}

REGISTER_BINDING(tanh_kernel, register_tanh_kernel);
