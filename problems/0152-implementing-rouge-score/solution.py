# Implement your function below.
from collections import Counter
def rouge_1_score(reference: str, candidate: str) -> dict:
    """
    Compute ROUGE-1 score between reference and candidate texts.
    
    Returns a dictionary with precision, recall, and f1.
    """
    # Your code here
    # pass
    r = Counter(reference.lower().split())
    c = Counter(candidate.lower().split())

    o = sum(min(r[k],c[k]) for k in r)
    cr = sum(r.values())
    cc = sum(c.values())
    p = o/(cc) if cc>0 else 0.0
    r = o/cr if cr>0 else 0.0
    if p+r>0:
        f1= 2*p*r/(p+r)
    else:
        f1= 0.0
    return {"precision": p, "recall": r, "f1": f1}