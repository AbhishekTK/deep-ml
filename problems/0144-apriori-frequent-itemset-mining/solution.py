import itertools
from collections import defaultdict

def apriori(transactions, min_support=0.5, max_length=None):
    """
    Returns: dict mapping frozenset(itemset) -> support (float)
    """
    # TODO: Implement the Apriori algorithm
    # pass
    tl = [set(t) for t in transactions]
    n = len(tl)
    if n ==0:
        raise ValueError
        # return {}
    fi = {}

    ic = defaultdict(int)
    for t in tl:
        for i in t:
            ic[frozenset([i])]+=1
    
    cf = {}
    for i,c in ic.items():
        s = c/n 
        if s>=min_support:
            cf[i] = s 
    fi.update(cf)

    k = 2

    while cf and (max_length is None or k<=max_length):
        pi = list(cf.keys())
        c = set()
        for i in range(len(pi)):
            for j in range(i+1,len(pi)):
                u = pi[i]|pi[j]
                if len(u)==k:
                    if all(
                        frozenset(sub) in cf
                        for sub in itertools.combinations(u,k-1)
                    ):
                        c.add(u)
        if not c:
            break

        cc = defaultdict(int)
        for t in tl:
            for ce in c:
                if ce.issubset(t):
                    cc[ce]+=1
        
        cf = {}
        for ce,co in cc.items():
            s = co/n 
            if s>=min_support:
                cf[ce]= s 
        fi.update(cf)
        k+=1 
    return fi










