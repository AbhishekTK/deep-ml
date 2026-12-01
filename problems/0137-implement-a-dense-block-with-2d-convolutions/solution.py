import numpy as np

def dense_net_block(input_data, num_layers, growth_rate, kernels, kernel_size=(3, 3)):
    # Your code here
    # pass
    batch_size, height , width , c = input_data.shape
    kh,kw = kernel_size
    pad_h = kernel_size[0]//2
    pad_w = kernel_size[1]//2
    #  If any kernel's input-channel dimension does not match the current feature-map channels, the function should raise a ValueError.
    if num_layers!=len(kernels):
        raise ValueError()

    current_features = input_data
    for i in range(num_layers):
        in_channels = current_features.shape[-1]
        kernel = kernels[i]
        expected_shape = (kh,kw,in_channels,growth_rate)
        if kernel.shape != expected_shape:
            raise ValueError()
        # Pre-activation ReLU standard in DenseNet composite layers
        activated = np.maximum(0,current_features)
        # Zero-padding ("same" padding) to preserve spatial dimensions
        padded = np.pad(
            activated,
            ((0,0),(pad_h,pad_h),(pad_w,pad_w),(0,0)),
            mode="constant",
        )
        conv_out = np.zeros((batch_size,height,width,growth_rate))
        kernel = kernels[i]

        # 2D convolution across batch, height, width and output channels
        for b in range(batch_size):
            for h in range(height):
                for w in range(width):
                    patch = padded[b,h:h+kernel_size[0],w:w+kernel_size[1],:]
                    for c in range(growth_rate):
                        conv_out[b,h,w,c] = np.sum(patch*kernel[:,:,:,c])
        # Concatenate new feature maps along the channel axis
        current_features = np.concatenate([current_features,conv_out],axis=-1)
    return current_features


'''
import numpy as np
np.random.seed(42)
X = np.random.randn(1, 1, 1, 2)
kernels = [np.random.randn(3, 3, 2 + i*1, 1) * 0.01 for i in range(2)]
print(dense_net_block(X, 2, 1, kernels))

    [[[[ 4.96714153e-01, -1.38264301e-01, -2.30186127e-03, -6.70426255e-05]]]]
'''