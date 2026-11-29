# import itertools
# from collections import defaultdict

# def apriori(transactions, min_support=0.5, max_length=None):
#     """
#     Returns: dict mapping frozenset(itemset) -> support (float)
#     """
#     # TODO: Implement the Apriori algorithm
#     # pass
#     tl = [set(t) for t in transactions]
#     n = len(tl)
#     if n ==0:
#         raise ValueError
#         # return {}
#     fi = {}

#     ic = defaultdict(int)
#     for t in tl:
#         for i in t:
#             ic[frozenset([i])]+=1
    
#     cf = {}
#     for i,c in ic.items():
#         s = c/n 
#         if s>=min_support:
#             cf[i] = s 
#     fi.update(cf)

#     k = 2

#     while cf and (max_length is None or k<=max_length):
#         pi = list(cf.keys())
#         c = set()
#         for i in range(len(pi)):
#             for j in range(i+1,len(pi)):
#                 u = pi[i]|pi[j]
#                 if len(u)==k:
#                     if all(
#                         frozenset(sub) in cf
#                         for sub in itertools.combinations(u,k-1)
#                     ):
#                         c.add(u)
#         if not c:
#             break

#         cc = defaultdict(int)
#         for t in tl:
#             for ce in c:
#                 if ce.issubset(t):
#                     cc[ce]+=1
        
#         cf = {}
#         for ce,co in cc.items():
#             s = co/n 
#             if s>=min_support:
#                 cf[ce]= s 
#         fi.update(cf)
#         k+=1 
#     return fi



import itertools
from collections import defaultdict


def apriori(transactions, min_support=0.5, max_length=None):
    # Convert transactions to a list of sets
    transaction_list = [set(t) for t in transactions]
    n = len(transaction_list)

    # Validate inputs
    if n == 0:
        raise ValueError("transactions cannot be empty")
    if not (0.0 <= min_support <= 1.0):
        raise ValueError("min_support must be between 0.0 and 1.0")
    # if max_length is not None and max_length < 1:
    #     raise ValueError("max_length must be at least 1")

    frequent_itemsets = {}

    # Step 1: Count 1-itemsets
    item_counts = defaultdict(int)
    for transaction in transaction_list:
        for item in transaction:
            item_counts[frozenset([item])] += 1

    current_frequent = {
        itemset: count / n
        for itemset, count in item_counts.items()
        if (count / n) >= min_support
    }

    frequent_itemsets.update(current_frequent)
    k = 2

    # Step 2: Iteratively generate and prune k-itemsets
    while current_frequent and (max_length is None or k <= max_length):
        prev_itemsets = list(current_frequent.keys())

        candidates = set()
        for i in range(len(prev_itemsets)):
            for j in range(i + 1, len(prev_itemsets)):
                union_set = prev_itemsets[i] | prev_itemsets[j]
                if len(union_set) == k:
                    if all(
                        frozenset(sub) in current_frequent
                        for sub in itertools.combinations(union_set, k - 1)
                    ):
                        candidates.add(union_set)

        if not candidates:
            break

        candidate_counts = defaultdict(int)
        for transaction in transaction_list:
            for candidate in candidates:
                if candidate.issubset(transaction):
                    candidate_counts[candidate] += 1

        current_frequent = {
            candidate: count / n
            for candidate, count in candidate_counts.items()
            if (count / n) >= min_support
        }

        frequent_itemsets.update(current_frequent)
        k += 1

    return frequent_itemsets







