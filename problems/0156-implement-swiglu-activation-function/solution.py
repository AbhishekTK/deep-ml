import numpy as np

def SwiGLU(x: np.ndarray) -> np.ndarray:
    """
    Args:
        x: np.ndarray of shape (batch_size, 2d)
    Returns:
        np.ndarray of shape (batch_size, d)
    """
    # Your code here
    # return scores
    b,d  = x.shape
    x= np.split(x, 2, axis=-1)
    return x[0]*x[1]*( 1/(1+np.exp(-x[1])))  