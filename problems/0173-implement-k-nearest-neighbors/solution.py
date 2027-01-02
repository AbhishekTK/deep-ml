import numpy as np

def k_nearest_neighbors(points, query_point, k):
    """
    Find k nearest neighbors to a query point
    
    Args:
        points: List of tuples representing points [(x1, y1), (x2, y2), ...]
        query_point: Tuple representing query point (x, y)
        k: Number of nearest neighbors to return
    
    Returns:
        List of k nearest neighbor points as tuples
        When distances are tied, points appearing earlier in the input list come first.
    """
    # pass
    if not points or k<=0:
        return []
    
    pts = np.asarray(points,dtype=np.float64)
    q = np.asarray(query_point,dtype=np.float64)


    dist = np.linalg.norm(pts-q,axis=1)
    nearest_indices = np.argsort(dist,kind="stable")[:k]
    return [points[i] for i in nearest_indices]
"""

print(k_nearest_neighbors([(1, 2), (3, 4), (1, 1), (5, 6), (2, 3)], (2, 2), 3))
    [(1, 2), (2, 3), (1, 1)]
"""
