import numpy as np
import torch
import scipy # type: ignore


if torch.backends.mps.is_available():
    mps_device = torch.device("mps")
    print(f"MPS device found: {mps_device}")
else:
    print("MPS device not found.")
    
a = scipy.sparse.csr_matrix(np.random.rand(1000, 1000))
print(f"Sparse matrix a: {a}")

