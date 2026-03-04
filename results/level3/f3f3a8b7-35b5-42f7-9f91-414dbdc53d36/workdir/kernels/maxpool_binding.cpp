#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void maxpool_launcher(float* output, const float* input, cudaStream_t stream);

torch::Tensor maxpool_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 4, "Input must be 4D tensor");
    TORCH_CHECK(input.size(0) == 10, "Input batch size must be 10");
    TORCH_CHECK(input.size(1) == 64, "Input channels must be 64");
    TORCH_CHECK(input.size(2) == 112, "Input height must be 112");
    TORCH_CHECK(input.size(3) == 112, "Input width must be 112");
    
    auto output = torch::empty({10, 64, 56, 56}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    maxpool_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_maxpool(pybind11::module& m) {
    m.def("maxpool_forward", &maxpool_forward, "Max pooling forward");
}

REGISTER_BINDING(maxpool, register_maxpool);
