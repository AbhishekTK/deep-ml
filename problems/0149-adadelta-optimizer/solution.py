import numpy as np

def adadelta_optimizer(parameter, grad, u, v, rho=0.95, epsilon=1e-6):
    """
    Update parameters using the AdaDelta optimizer.
    AdaDelta is an extension of AdaGrad that seeks to reduce its aggressive,
    monotonically decreasing learning rate.
    Args:
        parameter: Current parameter value
        grad: Current gradient
        u: Running average of squared gradients
        v: Running average of squared parameter updates
        rho: Decay rate for the moving average (default=0.95)
        epsilon: Small constant for numerical stability (default=1e-6)
    Returns:
        tuple: (updated_parameter, updated_u, updated_v)
    """
    # Your code here
    u = rho*u +(1-rho)*(grad**2)

    rms_v = np.sqrt(v+epsilon)
    rms_u = np.sqrt(u+epsilon)
    delta = -(rms_v/rms_u)*grad

    v = rho*v +(1-rho)*(delta**2)
    parameter = parameter+delta

    return np.round(parameter, 5), np.round(u, 5), np.round(v, 5)


    '''
    print(adadelta_optimizer(1., 0.5, 1., 1., 0.95, 1e-6))
    (0.49035, 0.9625, 0.96299)
    '''