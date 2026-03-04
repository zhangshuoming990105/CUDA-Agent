
import numpy as np

def fused_batchnorm_avgpool_np(input_np, weight_np, bias_np, running_mean_np, running_var_np, eps):
    output_size = 64 * 16 * 15 * 15 * 15
    output_np = np.zeros(output_size)
    
    for idx in range(output_size):
        # Output coordinates
        n = idx // (16 * 15 * 15 * 15)
        rem = idx % (16 * 15 * 15 * 15)
        c = rem // (15 * 15 * 15)
        rem = rem % (15 * 15 * 15)
        d2 = rem // (15 * 15)
        rem = rem % (15 * 15)
        h2 = rem // 15
        w2 = rem % 15
        
        gamma = weight_np[c]
        beta = bias_np[c]
        mean = running_mean_np[c]
        var = running_var_np[c]
        
        inv_std = np.rsqrt(var + eps)
        gamma_inv_std = gamma * inv_std
        beta_minus_gamma_mean_inv_std = beta - gamma * mean * inv_std
        
        sum_val = 0.0
        count = 0
        
        # Each output element corresponds to 4x4x4?
        # Wait, let's think carefully:
        # - Output d2 = 0 corresponds to d1 = 0 and 1 (from second pooling)
        #   - Each d1 corresponds to d0 = 0,1 and 2,3 (from first pooling)
        # So total d0 for d2=0: 0,1,2,3 -> 4 elements
        for d_off in [0,1,2,3]:
            d0 = d2 * 4 + d_off
            if d0 < 63:
                for h_off in [0,1,2,3]:
                    h0 = h2 * 4 + h_off
                    if h0 < 63:
                        for w_off in [0,1,2,3]:
                            w0 = w2 * 4 + w_off
                            if w0 < 63:
                                input_idx = n * 16 * 63 * 63 * 63 + c * 63 * 63 * 63 + d0 * 63 * 63 + h0 * 63 + w0
                                val = input_np[input_idx]
                                sum_val += gamma_inv_std * val + beta_minus_gamma_mean_inv_std
                                count +=1
        output_np[idx] = sum_val / 16.0  # Always 16 elements
    
    return output_np
