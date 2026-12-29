from typing import Optional, Union

try:
    import numpy as np
except Exception:
    np = None

ArrayLike = Union[list, "np.ndarray"]

def flow_epe(pred: ArrayLike,
             gt: ArrayLike,
             mask: Optional[ArrayLike] = None,
             max_flow: Optional[float] = None) -> float:
    """
    Compute mean End-Point Error (EPE) between predicted and ground-truth optical flow.

    Args:
        pred, gt: (H, W, 2) lists or NumPy arrays.
        mask: optional (H, W) or broadcastable to (H, W); 1=include, 0=ignore.
        max_flow: optional float; clip per-pixel EPE to this value.

    Returns:
        float: mean EPE over valid pixels. Returns -1 on invalid input or if no valid pixels.
    """
    try:
        if pred is None or gt is None:
            return -1.0
        pred_arr = np.asarray(pred,dtype=np.float64)
        gt_arr = np.asarray(gt,dtype=np.float64)

        if (
            pred_arr.ndim!=3
            or pred_arr.shape != gt_arr.shape
            or pred_arr.shape[2]!=2
            or pred_arr.shape[0]==0
            or pred_arr.shape[1]==0
        ):
            return -1.0
        
        H,W, _ = pred_arr.shape

        valid = np.isfinite(pred_arr).all(axis=-1) & np.isfinite(gt_arr).all(axis=-1)

        if mask is not None:
            mask_arr = np.asarray(mask)
            if mask_arr.ndim >2:
                return -1.0
            try:
                mask_b = np.broadcast_to(mask_arr,(H,W))
            except ValueError:
                return -1.0
            valid = valid & np.isfinite(mask_b) & (mask_b>0.5)
        
        if not np.any(valid):
            return -1.0
        
        diff = pred_arr[valid] - gt_arr[valid]
        epe = np.hypot(diff[:,0],diff[:,1])

        if max_flow is not None:
            if max_flow < 0 or not np.isfinite(max_flow):
                return -1.0
            epe = np.minimum(epe,float(max_flow))
        return float(np.mean(epe))
    except Exception:
        return -1.0



    
            












"""
    # Your implementation here
    # pass
    M,N = len(pred),len(pred[0])
    e = 0.0
    for i in range(M):
        for j in range(N):
            e+= np.sqrt((pred[i][j][0]-gt[i][j][0])**2+(pred[i][j][1]-gt[i][j][1])**2)
    e/=M*N
    return round(e,4)


Test Case
pred = [[[2,0],[0,2]], [[3,4],[0,0]]]
gt   = [[[0,0],[0,0]], [[0,0],[0,0]]]
mask = [[0,1],[1,0]]  # include (0,1) and (1,0)
print(round(flow_epe(pred, gt, mask=mask), 4))
Expected
3.5
Your Output
Failed
2.25

import numpy as np
pred = np.array([[[1.0, 2.0],[np.nan, 0.0]]])
gt   = np.zeros((1,2,2))
print(round(flow_epe(pred, gt), 4))
Expected
2.2361
Your Output
Failed
nan

a = [[[1, 0]]]
b = [[[0, 0], [0, 0]]]
print([flow_epe(a, b), flow_epe([[[1, 0, 0]]], [[[0, 0, 0]]]), flow_epe([[1, 0], [0, 1]], [[0, 0], [0, 0]])])
Expected
[-1, -1, -1]
Your Output
Failed
Traceback (most recent call last):
  File "<string>", line 48, in <module>
  File "<string>", line 31, in flow_epe
TypeError: 'int' object is not subscriptable
"""


