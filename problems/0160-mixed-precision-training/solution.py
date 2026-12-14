# import numpy as np

# class MixedPrecision:
#     def __init__(self, loss_scale=1024.0):
#         # Initialize loss scaling factor
#         # pass
#         self.loss_scale = loss_scale
    
#     def forward(self, weights, inputs, targets):
#         # Perform forward pass with float16, return scaled loss as a Python float
#         # pass
#         y = weights@inputs
#         l = (1/len(y))*(targets**2-y**2)
#         l*=self.loss_scale
#         return np.array(l,dtype=float32)
#     def backward(self, gradients):
#         # Unscale gradients and check for overflow, return as float32
#         # pass
#         gradients *= 1/self.loss_scale
#         if any(np.nan(gradients) or np.isinf(gradients)):
#             return np.zeros_like(gradients)
#         else:
#             return np.array(gradients,dtype=float32)

import numpy as np

class MixedPrecision:
    def __init__(self, loss_scale=1024.0):
        self.loss_scale = loss_scale

    def forward(self, weights, inputs, targets):
        # Cast inputs and weights to float16 for mixed-precision forward pass
        w_fp16 = weights.astype(np.float16)
        x_fp16 = inputs.astype(np.float16)
        t_fp16 = targets.astype(np.float16)

        # Compute predictions and Mean Squared Error in float16
        preds = x_fp16 @ w_fp16
        loss = np.mean((preds - t_fp16) ** 2)

        # Scale loss and return as a standard Python float
        scaled_loss = float(loss) * self.loss_scale
        return float(scaled_loss)

    def backward(self, gradients):
        # Convert to float32 and unscale without mutating the original array
        unscaled_grads = gradients.astype(np.float32) / self.loss_scale

        # Check for NaN or Inf overflow
        if np.any(np.isnan(unscaled_grads)) or np.any(np.isinf(unscaled_grads)):
            return np.zeros_like(unscaled_grads, dtype=np.float32)

        return unscaled_grads



