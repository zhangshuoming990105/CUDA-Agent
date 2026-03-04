#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void hardsigmoid_launcher(float* output, const float* input, int64_t batch_size, int64_t dim, cudaStream_t stream);

torch::Tensor hardsigmoid_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 2, "Input must be 2D tensor");
    
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    hardsigmoid_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        input.size(0),
        input.size(1),
        stream
    );
    
    return output;
}

void register_hardsigmoid(pybind11::module& m) {
    m.def("hardsigmoid_forward", &hardsigmoid_forward,
          "Hardsigmoid activation forward",
          py::arg("input"));
}

REGISTER_BINDING(hardsigmoid, register_hardsigmoid);