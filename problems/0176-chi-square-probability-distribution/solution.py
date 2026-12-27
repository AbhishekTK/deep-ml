import math

def chi_square_probability(x, k):
    """
    Calculate the probability density of x in a Chi-square distribution
    with k degrees of freedom.
    """
    # your code here
    if x<0 or k<=0:
        return 0.0
    if x==0:
        if k<2:
            return float("inf")
        elif k==2:
            return 0.5
        else:
            return 0.0
    probability = (x**((k/2)-1))*(math.e**(-x/2))/((2**(k/2))*(math.gamma(k/2)))
    return round(probability, 3)

    '''
    print(chi_square_probability(0, 4))
Expected
0.0
Your Output
Passed
0.0
    print(chi_square_probability(0, 1))
Expected
inf
Your Output
Failed
0.0
    '''