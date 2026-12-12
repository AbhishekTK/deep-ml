import numpy as np

def bellman_update(V, transitions, gamma):
    """
    Perform one step of value iteration using the Bellman equation.
    Args:
      V: np.ndarray, state values, shape (n_states,)
      transitions: list of dicts. transitions[s][a] is a list of (prob, next_state, reward, done)
      gamma: float, discount factor
    Returns:
      np.ndarray, updated state values
    """
    # TODO: Implement Bellman update
    # pass
    n_state = len(V)
    Vn = np.zeros_like(V,dtype = float)

    for s in range(n_state):
      if not transitions[s]:
        continue
      av = []
      for a in transitions[s]:
        q = 0.0
        for p,ns,r,d in transitions[s][a]:
          t = r if d else r+gamma*V[ns]
          q+= t*p
        av.append(q)
      Vn[s] = max(av)
    return Vn


