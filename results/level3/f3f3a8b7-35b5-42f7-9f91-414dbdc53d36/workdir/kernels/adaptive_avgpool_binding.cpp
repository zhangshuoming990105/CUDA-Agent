#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void adaptive_avgpool_launcher(float* output, const float* input, cudaStream_t stream);

torch::Tensor adaptive_avgpool_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 4, "Input must be 4D tensor");
    TORCH_CHECK(input.size(0) == 10, "Input batch size must be 10");
    TORCH_CHECK(input.size(1) == 2048, "Input channels must be 2048");
    TORCH_CHECK(input.size(2) == 7, "Input height must be 7");
    TORCH_CHECK(input.size(3) == 7, "Input width must be 7");
    
    auto output = torch::empty({10, 2048, 1, 1}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    adaptive_avgpool_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        stream
    );
    
    return output;
}

void register_adaptive_avgpool(pybind11::module& m) {
    m.def("adaptive_avgpool_forward", &adaptive_avgpool_forward, "Adaptive average pooling forward");
}

REGISTER_BINDING(adaptive_avgpool, register_adaptive_avgpool);
