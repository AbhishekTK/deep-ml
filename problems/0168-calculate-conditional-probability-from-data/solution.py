def conditional_probability(data, x, y):
    """
    Returns the probability P(Y=y|X=x) from list of (X, Y) pairs.
    Args:
      data: List of (X, Y) tuples
      x: value of X to condition on
      y: value of Y to check
    Returns:
      float: conditional probability, rounded to 4 decimal places
    """
    # Your code here
    cx,cy =0,0
    for e in data:
      if e[0]==x:
        cx+=1
        if e[1]==y:
          cy+=1
    if cx==0:
      return 0.0
    return round(cy/cx,4)






