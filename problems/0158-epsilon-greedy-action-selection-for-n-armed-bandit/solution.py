import numpy as np

def epsilon_greedy(Q, epsilon=0.1):
    """
    Selects an action using epsilon-greedy policy.
    Q: np.ndarray of shape (n,) -- estimated action values
    epsilon: float in [0, 1]
    Returns: int, selected action index
    """
    # Your code here
    # pass
    if np.random.rand()<epsilon:
        return int(np.random.choice(len(Q)))
    else:
        return int(np.argmax(Q))