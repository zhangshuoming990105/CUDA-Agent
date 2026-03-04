#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void maxpool3d_first_launcher(float* output, const float* input, cudaStream_t stream);

torch::Tensor maxpool3d_first_forward(torch::Tensor input) {
    // Input shape should be (128, 16, 14, 30, 30)
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.sizes() == torch::IntList({128, 16, 14, 30, 30}), "Input shape mismatch");
    
    // Output shape is (128, 16, 7, 15, 15)
    auto output = torch::empty({128, 16, 7, 15, 15}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    maxpool3d_first_launcher(output.data_ptr<float>(), input.data_ptr<float>(), stream);
    
    return output;
}

void register_maxpool3d_first(pybind11::module& m) {
    m.def("maxpool3d_first_forward", &maxpool3d_first_forward, 
          "First Max pooling 3D",
          py::arg("input"));
}

REGISTER_BINDING(maxpool3d_first, register_maxpool3d_first);