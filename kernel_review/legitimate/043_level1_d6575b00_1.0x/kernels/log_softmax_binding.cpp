#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void log_softmax_launcher(
    const float* x,
    float* output,
    cudaStream_t stream
);

torch::Tensor log_softmax_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(x.dim() == 2 && x.size(0) == 4096 && x.size(1) == 393216,
                "Input must be of shape (4096, 393216)");

    auto output = torch::empty_like(x);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    log_softmax_launcher(
        x.data_ptr<float>(),
        output.data_ptr<float>(),
        stream
    );

    return output;
}

void register_log_softmax(pybind11::module& m) {
    m.def("log_softmax_forward", &log_softmax_forward,
          "LogSoftmax forward",
          py::arg("x"));
}

REGISTER_BINDING(log_softmax, register_log_softmax);