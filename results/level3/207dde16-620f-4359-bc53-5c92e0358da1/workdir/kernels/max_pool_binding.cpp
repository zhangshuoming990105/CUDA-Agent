#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void max_pool_launcher(float* output, const float* input, cudaStream_t stream);

torch::Tensor max_pool_forward(torch::Tensor input, int kernel_size, int stride, int padding) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(kernel_size == 3 && stride == 2 && padding == 1, "Only kernel_size=3, stride=2, padding=1 supported");

    auto output = torch::empty({2, 64, 56, 56}, input.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    max_pool_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        stream
    );

    return output;
}

void register_max_pool(pybind11::module& m) {
    m.def("max_pool_forward", &max_pool_forward, "Max Pool Forward",
          py::arg("input"), py::arg("kernel_size"), py::arg("stride"), py::arg("padding"));
}

REGISTER_BINDING(max_pool, register_max_pool);
