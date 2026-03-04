#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void argmin_dim1_launcher(const float* input, long* output, cudaStream_t stream);

torch::Tensor argmin_dim1_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    auto input_shape = input.sizes();
    TORCH_CHECK(input_shape.size() == 3, "Input must be 3D tensor");
    TORCH_CHECK(input_shape[0] == 128 && input_shape[1] == 4096 && input_shape[2] == 4095,
               "Input shape must be (128, 4096, 4095)");
    
    auto output = torch::empty({128, 4095}, input.options().dtype(torch::kLong));
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    argmin_dim1_launcher(input.data_ptr<float>(), output.data_ptr<long>(), stream);
    
    return output;
}

void register_argmin_dim1(pybind11::module& m) {
    m.def("argmin_dim1_forward", &argmin_dim1_forward, 
          "Argmin along dimension 1",
          py::arg("input"));
}

REGISTER_BINDING(argmin_dim1, register_argmin_dim1);
