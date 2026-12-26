import numpy as np

def simulate_clt(distribution: str, n: int, runs: int = 10000, seed: int = 42) -> dict:
    """
    Simulate the Central Limit Theorem.

    Args:
        distribution (str): The distribution to sample from ('uniform', 'exponential', 'bernoulli').
        n (int): Sample size.
        runs (int): Number of repeated experiments.
        seed (int): Random seed for reproducibility.

    Returns:
        dict: {'mean': float, 'std': float} of the standardized sample means.
    """
    np.random.seed(seed)
    # Your implementation here
    # pass
    r = {}
    
    if distribution =="uniform":
        s = np.random.uniform(0,1,size=(runs,n))
        mu = 0.5
        sigma = np.sqrt(1/12)
    elif distribution =="exponential":
        s= np.random.exponential(1.0, size=(runs,n))
        mu = 1.0
        sigma = 1.0
    elif distribution == "bernoulli":
        s = (np.random.rand(runs,n)<0.3).astype(float)
        mu = 0.3
        sigma = np.sqrt(0.3*0.7)

    else:
        raise ValueError(f'Unknown distribution: {distribution}')
    sample_means = np.mean(s,axis=1)
    stand_means = (sample_means-mu)/(sigma/np.sqrt(n))
    r['mean'] = float(np.mean(stand_means))
    r['std'] = float(np.std(stand_means))
    return r

'''
Seed with np.random.seed(seed) and draw a single (runs, n) array per call using exactly these calls:

'uniform': np.random.uniform(0, 1, size=(runs, n)), with mu = 0.5, sigma = sqrt(1/12)
'exponential': np.random.exponential(1.0, size=(runs, n)), with mu = 1.0, sigma = 1.0
'bernoulli': (np.random.rand(runs, n) < 0.3).astype(float), with mu = 0.3, sigma = sqrt(0.3*0.7)
Other sampling routines (np.random.binomial, np.random.choice, inverse-transform sampling) consume the seeded stream differently and will not match the expected values. Report the population standard deviation (ddof=0, i.e. plain .std()). Raise ValueError for any other distribution name.
Test Case
res = simulate_clt('uniform', n=5, runs=5000, seed=0)
print({'mean': round(res['mean'],3), 'std': round(res['std'],3)})
Expected
{'mean': -0.024, 'std': 1.005}
Your Output
Failed
{'mean': 0.497, 'std': 0.291}
'''