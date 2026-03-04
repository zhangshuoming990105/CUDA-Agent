#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_post_process_launcher(float* output, const float* input, float constant, int batch_size, int out_features, cudaStream_t stream);

torch::Tensor fused_post_process_forward(torch::Tensor input, float constant) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 2, "Input must be 2D tensor");

    auto output = torch::empty_like(input);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_post_process_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        constant,
        input.size(0),
        input.size(1),
        stream
    );

    return output;
}

void register_fused_post_process(pybind11::module& m) {
    m.def("fused_post_process_forward", &fused_post_process_forward,
          "Fused post processing kernel",
          py::arg("input"),
          py::arg("constant"));
}

REGISTER_BINDING(fused_post_process, register_fused_post_process);
