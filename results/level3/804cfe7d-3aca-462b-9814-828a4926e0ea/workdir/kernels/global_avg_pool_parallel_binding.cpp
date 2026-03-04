#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void global_avg_pool_parallel_launcher(const float* input, float* output, int batch_size, int channels,
                                                  cudaStream_t stream);

torch::Tensor global_avg_pool_parallel_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 4, "Input must be 4D tensor");
    TORCH_CHECK(input.size(2) == 28 && input.size(3) == 28, "Input spatial dimensions must be 28x28");

    auto output = torch::empty({input.size(0), input.size(1)}, input.options());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    global_avg_pool_parallel_launcher(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(0),
        input.size(1),
        stream
    );

    return output;
}

void register_global_avg_pool_parallel(pybind11::module& m) {
    m.def("global_avg_pool_parallel_forward", &global_avg_pool_parallel_forward,
          "Parallel Global Average Pool forward");
}

REGISTER_BINDING(global_avg_pool_parallel, register_global_avg_pool_parallel);
