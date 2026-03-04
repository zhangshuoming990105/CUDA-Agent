#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void adaptive_avg_pool_launcher(float* output, const float* input, cudaStream_t stream);

torch::Tensor adaptive_avg_pool_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(input.size(0) == 2 && input.size(1) == 512 && input.size(2) == 7 && input.size(3) == 7,
                "Only input shape [2, 512, 7, 7] supported");

    auto output = torch::empty({2, 512, 1, 1}, input.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    adaptive_avg_pool_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        stream
    );

    return output;
}

void register_adaptive_avg_pool(pybind11::module& m) {
    m.def("adaptive_avg_pool_forward", &adaptive_avg_pool_forward, "Adaptive Avg Pool Forward");
}

REGISTER_BINDING(adaptive_avg_pool, register_adaptive_avg_pool);
