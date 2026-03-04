#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void softsign_launcher(float* output, const float* input, int64_t batch_size, int64_t dim, cudaStream_t stream);

torch::Tensor softsign_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 2, "Input must be 2D");

    auto output = torch::empty_like(input);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    softsign_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        input.size(0),
        input.size(1),
        stream
    );

    return output;
}

void register_softsign_kernel(pybind11::module& m) {
    m.def("softsign_forward", &softsign_forward,
          "Softsign activation forward",
          py::arg("input"));
}

REGISTER_BINDING(softsign, register_softsign_kernel);
