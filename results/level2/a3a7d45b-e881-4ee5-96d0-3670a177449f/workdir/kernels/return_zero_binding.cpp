#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void return_zero_launcher(float* output, cudaStream_t stream);

torch::Tensor return_zero_forward() {
    auto output = torch::empty({1024, 1}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    return_zero_launcher(output.data_ptr<float>(), stream);
    
    return output;
}

void register_return_zero(pybind11::module& m) {
    m.def("return_zero_forward", &return_zero_forward, 
          "Return zero tensor forward");
}

REGISTER_BINDING(return_zero, register_return_zero);