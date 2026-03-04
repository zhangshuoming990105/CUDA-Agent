#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void transition_avg_pool_launcher(float* output, const float* input, 
                                             int batch_size, int channels, 
                                             int height, int width, 
                                             cudaStream_t stream);

torch::Tensor transition_avg_pool_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");

    auto output = torch::empty({input.size(0), input.size(1), input.size(2)/2, input.size(3)/2}, input.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    transition_avg_pool_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        input.size(0),
        input.size(1),
        input.size(2),
        input.size(3),
        stream
    );

    return output;
}

void register_transition_avg_pool(pybind11::module& m) {
    m.def("transition_avg_pool_forward", &transition_avg_pool_forward, 
          "Transition layer average pooling forward",
          py::arg("input"));
}

REGISTER_BINDING(transition_avg_pool, register_transition_avg_pool);
