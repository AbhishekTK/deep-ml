def gambler_value_iteration(ph, theta=1e-9):
    """
    Computes the optimal value function and policy for the Gambler's Problem.
    Args:
      ph: probability of heads
      theta: convergence threshold
    Returns:
      V: list of values for all states 0..100
      policy: list of optimal stakes for all states 0..100
    """
    # Your code here
    # pass
    goal = 100
    V = [0.0] *(goal+1)
    V[goal] = 1.0
    policy = [0]*(goal+1)
    while True:

      delta = 0.0
      for s in range(1,goal):
        max_stake = min(s,goal-s)
        best_value = 0.0
        best_stake = 0
        for stake in range(1,max_stake+1):
          win_state = s+stake
          lose_state = s-stake
          expected_value = ph*V[win_state]+(1.0-ph)*V[lose_state]
          if expected_value > best_value:
            best_value = expected_value
            best_stake = stake
        delta =max(delta,abs(best_value-V[s]))
        V[s] = best_value
        policy[s] = best_stake
      if delta<theta:
        break
    return V,policy
"""

    policy = [0]*(goal+1)
    eps = 1e-12
    for s in range(1,goal):
      max_stake = min(s,goal-s)
      best_stake = 0
      best_value = -1.0
      for stake in range(1,max_stake+1):
        expected_value = ph*V[s+stake]+(1.0-ph)*V[s-stake]
"""





















