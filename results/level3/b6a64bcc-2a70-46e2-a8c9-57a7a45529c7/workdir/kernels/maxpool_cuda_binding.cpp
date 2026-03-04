#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void maxpool_2x2_launcher(float* output, const float* input, int64_t n, int64_t c, int64_t h, int64_t w, cudaStream_t stream);

torch::Tensor maxpool_2x2_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 4, "Input must be 4D tensor");
    TORCH_CHECK(input.size(2) % 2 == 0 && input.size(3) % 2 == 0, "Input height and width must be even");
    
    int output_h = input.size(2) / 2;
    int output_w = input.size(3) / 2;
    auto output = torch::empty({input.size(0), input.size(1), output_h, output_w},
                               input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    maxpool_2x2_launcher(output.data_ptr<float>(), input.data_ptr<float>(),
                       input.size(0), input.size(1), input.size(2), input.size(3),
                       stream);
    
    return output;
}

void register_maxpool_cuda(pybind11::module& m) {
    m.def("maxpool_2x2_forward", &maxpool_2x2_forward, "MaxPool 2x2 forward", py::arg("input"));
}

REGISTER_BINDING(maxpool_cuda, register_maxpool_cuda);
