import numpy as np

def ucb_action(counts, values, t, c):
    """
    Choose an action using the UCB1 formula.
    Args:
      counts (np.ndarray): Number of times each action has been chosen
      values (np.ndarray): Average reward of each action
      t (int): Current timestep (starts from 1)
      c (float): Exploration coefficient
    Returns:
      int: Index of action to select
    # TODO: Implement the UCB action selection
    # pass
    ucb = [0*len(counts)]
    m = 0

    for i in range(len(counts)):
      ucb[i] = values[i]+ c*np.sqrt((np.log(t))/(counts[i]+10^-8))
      if ucb[i]>max(ucb) :
        m = i 
    return m
    """
    ucb = values + c*np.sqrt((np.log(t)/(counts+10**-8)))
    return int(np.argmax(ucb))








