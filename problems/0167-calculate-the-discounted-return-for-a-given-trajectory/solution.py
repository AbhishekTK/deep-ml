import numpy as np

def discounted_return(rewards, gamma):
    """
    Compute the discounted return for a given list of rewards.
    Args:
      rewards (list of float): sequence of rewards R_{t+1}, R_{t+2}, ...
      gamma (f5loat): discount factor (0 <= gamma <= 1)
    Returns:
      float: discounted return G_t
    """

    rewards = np.array(rewards, dtype= np.float64)
    d= gamma**np.arange(len(rewards))
    return np.sum(rewards*d)


    