

from typing import Tuple
import numpy as np

def ensureInterval(x: Tuple[np.ndarray, np.ndarray]) -> str:

    if not isinstance(x, tuple):
        return "Not a Tuple !"
    
    if len(x) != 2:
        return "Not a Tuple of length 2 !"
    
    if isinstance(x[0], np.ndarray) and isinstance(x[1], np.ndarray):
        if x[0].shape != x[1].shape:
            return "Not a Tuple of same shape arrays !"
        
        if (x[0].flatten() == x[1].flatten()).all():
            return "Same endpoints of the interval !"
        
        elif (x[0].flatten() < x[1].flatten()).all():
            return True
        
        else:
            return "Invalid Interval !"

if __name__ == '__main__':
    interval1 = (np.array([1, 2]), np.array([3, 4]))
    interval2 = (np.array([5, 3]), np.array([4, 5]))
    result = ensureInterval(interval1)
    print(result)
    result = ensureInterval(interval2)
    print(result)


