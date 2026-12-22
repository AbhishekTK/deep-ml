import numpy as np

def newton_schulz5(G, steps=5, eps=1e-7):
    # Implement the Newton-Schulz iteration for matrix orthogonalization/preconditioning
    # pass
    a,b,c = 3.4445,-4.7750,2.0315
    X = G.astype(np.float64)
    transposed = False
    if X.shape[0]>X.shape[1]:
        X = X.T
        transposed = True


    X = X/(np.linalg.norm(X)+eps)
    
    for i in range(steps):
        A = X @ X.T
        B_mat = b * A + c * (A @ A)
        X = a * X + B_mat @ X
    if transposed:
        X = X.T
    return X

def muon_step(theta, B, grad, eta, mu, ns_steps=5, eps=1e-7):
    """
    theta: np.ndarray, shape (M, N)
    B: np.ndarray, shape (M, N)
    grad: np.ndarray, shape (M, N)
    eta: float (learning rate)
    mu: float (momentum coefficient)
    ns_steps: int (Newton-Schulz steps)
    eps: float (numerical stability)
    Returns: updated theta, updated B
    """
    # Implement the Muon optimizer update step
    # pass
    Bt = mu*B + grad
    O_t = newton_schulz5(Bt, steps=ns_steps, eps=eps)
    M,N = theta.shape
    scale = np.sqrt(M*N)/(np.linalg.norm(Bt)+eps)
    theta_new = theta - eta * scale * O_t
    return theta_new,Bt
    

    '''
    import numpy as np
theta = np.eye(2)
B = np.zeros((2,2))
grad = np.ones((2,2))
eta = 0.1
mu = 0.9
theta_new, B_new = muon_step(theta, B, grad, eta, mu, ns_steps=2)
print(np.round(theta_new, 3).tolist())
Expected
[[0.944, -0.056], [-0.056, 0.944]]
    '''

