import numpy as np

class DropoutLayer:
    def __init__(self, p: float):
        """Initialize the dropout layer.
        
        Attributes to set:
            self.p: the dropout rate
            self.mask: stores the dropout mask (initially None)
        """
        # Your code here
        if not(0<=p<1):
            raise ValueError()
        self.p = p   
        self.mask = None


    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        """Forward pass of the dropout layer.
        
        Generate a new mask on each training forward pass and store it in self.mask.
        """
        # Your code here
        if training:
            self.mask = np.random.binomial(1,1-self.p,x.shape)
            return (x * self.mask)/(1-self.p)
        else:
            return x

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Backward pass of the dropout layer.
        
        Use the stored self.mask from the most recent forward pass.
        """
        # Your code here
        if self.mask is None:
            
            raise ValueError
        return grad*self.mask/(1-self.p)



'''

import numpy as np
np.random.seed(42)
x = np.array([[1.0, 2.0], [3.0, 4.0]])
grad = np.array([[0.5, 0.2], [1.0, 2.0]])

dropout = DropoutLayer(0.2)

print(dropout.forward(x, training=True), dropout.forward(x, training=False), dropout.backward(grad)) 
(array([[1.25, 0.  ], [3.75, 5.  ]]), array([[1., 2.], [3., 4.]]), array([[0.625, 0.   ], [1.25 , 2.5  ]]))
'''