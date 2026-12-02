import numpy as np

def nag_optimizer(parameter, grad_fn, velocity, learning_rate=0.01, momentum=0.9):
    """
    Update parameters using the Nesterov Accelerated Gradient optimizer.
    Uses a "look-ahead" approach to improve convergence by applying momentum before computing the gradient.
    Args:
        parameter: Current parameter value
        grad_fn: Function that computes the gradient at a given position
        velocity: Current velocity (momentum term)
        learning_rate: Learning rate (default=0.01)
        momentum: Momentum coefficient (default=0.9)
    Returns:
        tuple: (updated_parameter, updated_velocity)
    """
    # Your code here
    # t = 0
    t = parameter - momentum*velocity
    velocity = momentum*velocity +learning_rate*grad_fn(t)
    parameter = parameter-velocity
    return np.round(parameter, 5), np.round(velocity, 5)

'''

import numpy as np
def gradient_function(x):
    if isinstance(x, np.ndarray):
        n = len(x)
        return x - np.arange(n)
    else:
        return x - 0
print(nag_optimizer(1., gradient_function, 0.5, 0.01, 0.9))
Expected
(0.5445, 0.4555)
Your Output
Failed
(0.5545, 0.4455)
'''



