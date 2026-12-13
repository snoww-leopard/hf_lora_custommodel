import torch

# 1. Create original tensor and new values
x = torch.tensor([10, 20, 30, 40, 50])
new_values = torch.tensor([99, 99]) # Must match the shape of the replaced slice

# 2. Generate a boolean condition mask based on position indices
indices = torch.arange(x.size(0))

print(indices)
condition = indices < (x.size(0) - 2)
print(condition)

# 3. If condition is True, keep old x; otherwise, use new_values
# Note: Use slicing on x to match the last 2 dimensions for the replacement tensor
result = torch.where(condition, x, 0) 
print(result)
result[-2:] = new_values

print(result)
# Output: tensor([10, 20, 30, 99, 99])