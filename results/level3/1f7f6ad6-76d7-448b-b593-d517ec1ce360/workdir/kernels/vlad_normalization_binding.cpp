#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void vlad_normalization_launcher(float* output, const float* input, int batch_size);
extern "C" void flatten_normalization_launcher(float* output, const float* input, int batch_size);

torch::Tensor vlad_normalization_forward(torch::Tensor input, int batch_size) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    vlad_normalization_launcher(output.data_ptr<float>(), input.data_ptr<float>(), batch_size);
    
    return output;
}

torch::Tensor flatten_normalization_forward(torch::Tensor input, int batch_size) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    flatten_normalization_launcher(output.data_ptr<float>(), input.data_ptr<float>(), batch_size);
    
    return output;
}

void register_vlad_normalization(pybind11::module& m) {
    m.def("vlad_normalization_forward", &vlad_normalization_forward,
          "Vlad normalization forward",
          py::arg("input"),
          py::arg("batch_size"));
    
    m.def("flatten_normalization_forward", &flatten_normalization_forward,
          "Flatten normalization forward",
          py::arg("input"),
          py::arg("batch_size"));
}

REGISTER_BINDING(vlad_normalization, register_vlad_normalization);
