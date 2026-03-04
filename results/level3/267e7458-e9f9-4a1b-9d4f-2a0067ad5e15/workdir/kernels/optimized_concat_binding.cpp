#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <vector>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void optimized_concat_launcher(float* output, const float* x1, const float* x3, cudaStream_t stream);

torch::Tensor optimized_concat_forward(const std::vector<torch::Tensor>& tensors, int dim) {
    TORCH_CHECK(tensors.size() == 2, "Only 2 tensors supported for concat");
    TORCH_CHECK(dim == 1, "Only dim 1 supported for concat");
    
    const auto& x1 = tensors[0];
    const auto& x3 = tensors[1];
    
    TORCH_CHECK(x1.is_cuda() && x3.is_cuda(), "Tensors must be CUDA tensors");
    TORCH_CHECK(x1.is_contiguous() && x3.is_contiguous(), "Tensors must be contiguous");
    TORCH_CHECK(x1.dtype() == torch::kFloat32 && x3.dtype() == torch::kFloat32, "Tensors must be float32");
    TORCH_CHECK(x1.ndimension() == 4 && x3.ndimension() == 4, "Tensors must be 4D tensors");
    
    // Fixed dimensions for our specific case
    TORCH_CHECK(x1.size(0) == 128, "Batch size must be 128");
    TORCH_CHECK(x1.size(1) == 64, "First tensor must have 64 channels");
    TORCH_CHECK(x3.size(1) == 64, "Second tensor must have 64 channels");
    TORCH_CHECK(x1.size(2) == 256 && x1.size(3) == 256, "Height and width must be 256");
    TORCH_CHECK(x3.size(2) == 256 && x3.size(3) == 256, "Height and width must be 256");

    auto output = torch::empty({128, 128, 256, 256}, x1.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    optimized_concat_launcher(
        output.data_ptr<float>(),
        x1.data_ptr<float>(),
        x3.data_ptr<float>(),
        stream
    );

    return output;
}

void register_optimized_concat(pybind11::module& m) {
    m.def("optimized_concat_forward", &optimized_concat_forward, "Optimized Concat forward",
          py::arg("tensors"), py::arg("dim"));
}

REGISTER_BINDING(optimized_concat, register_optimized_concat);