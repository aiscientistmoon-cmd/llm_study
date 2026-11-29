import torch

# 1D Tensor
x = torch.tensor([1,2,3])

# 2D Tensor
A = torch.tensor([[1,2],[3,4]])

print(x)
print(A)

# Check Shape
print(A.shape)
# Check Dimension
print(A.ndim)
# Check element numbel
print(A.numel())