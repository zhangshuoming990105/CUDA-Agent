#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void fused_min_softmax_launcher(float* output, const float* input, cudaStream_t stream);

torch::Tensor fused_min_softmax_forward(torch::Tensor input) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.ndimension() == 5, "Input must be 5D tensor");
    TORCH_CHECK(input.size(0) == 128, "Input batch size must be 128");
    TORCH_CHECK(input.size(1) == 24, "Input channels must be 24");
    TORCH_CHECK(input.size(2) == 22, "Input depth must be 22");
    TORCH_CHECK(input.size(3) == 30, "Input height must be 30");
    TORCH_CHECK(input.size(4) == 30, "Input width must be 30");
    
    // Output shape: (128, 24, 30, 30)
    auto output = torch::empty({128, 24, 30, 30}, input.options());
    
    // Get current CUDA stream
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    // Call CUDA launcher
    fused_min_softmax_launcher(output.data_ptr<float>(), input.data_ptr<float>(), stream);
    
    return output;
}

void register_fused_min_softmax(pybind11::module& m) {
    m.def("fused_min_softmax_forward", &fused_min_softmax_forward,
          "Fused minimum reduction along dim=2 and softmax along dim=1");
}

REGISTER_BINDING(fused_min_softmax, register_fused_min_softmax);
