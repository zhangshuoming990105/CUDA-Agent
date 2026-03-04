#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void max_pool_launcher1(const float* input, float* output);
extern "C" void max_pool_launcher2(const float* input, float* output);
extern "C" void max_pool_launcher3(const float* input, float* output);

torch::Tensor max_pool_forward1(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.size(0) == 1024 && input.size(1) == 96 && input.size(2) == 55 && input.size(3) == 55, 
               "Input shape must be (1024, 96, 55, 55)");

    auto output = torch::empty({1024, 96, 27, 27}, input.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    max_pool_launcher1(input.data_ptr<float>(), output.data_ptr<float>());

    return output;
}

torch::Tensor max_pool_forward2(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.size(0) == 1024 && input.size(1) == 256 && input.size(2) == 27 && input.size(3) == 27, 
               "Input shape must be (1024, 256, 27, 27)");

    auto output = torch::empty({1024, 256, 13, 13}, input.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    max_pool_launcher2(input.data_ptr<float>(), output.data_ptr<float>());

    return output;
}

torch::Tensor max_pool_forward3(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.size(0) == 1024 && input.size(1) == 256 && input.size(2) == 13 && input.size(3) == 13, 
               "Input shape must be (1024, 256, 13, 13)");

    auto output = torch::empty({1024, 256, 6, 6}, input.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    max_pool_launcher3(input.data_ptr<float>(), output.data_ptr<float>());

    return output;
}

void register_max_pool_cuda(pybind11::module& m) {
    m.def("max_pool_forward1", &max_pool_forward1, "Max Pool Forward 1");
    m.def("max_pool_forward2", &max_pool_forward2, "Max Pool Forward 2");
    m.def("max_pool_forward3", &max_pool_forward3, "Max Pool Forward 3");
}

REGISTER_BINDING(max_pool_cuda, register_max_pool_cuda);
