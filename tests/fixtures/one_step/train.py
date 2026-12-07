"""One reproducible optimizer step for the CUDA-to-NPU migration contract."""
from __future__ import annotations

import torch
from torch.cuda.amp import GradScaler, autocast

assert torch.cuda.is_available()
rank = 0
model = torch.nn.Linear(2, 1, bias=False).cuda()
with torch.no_grad():
    model.weight.fill_(0.25)
before = model.weight.detach().clone()
x = torch.tensor([[1.0, 2.0], [2.0, 1.0]], device="cuda")
y = torch.ones(2, 1).to(f"cuda:{rank}")
optimizer = torch.optim.SGD(model.parameters(), lr=0.125)
scaler = GradScaler(init_scale=16.0)

optimizer.zero_grad()
with autocast(dtype=torch.bfloat16):
    loss = (model(x).float() - y).square().mean()
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
torch.cuda.synchronize()

loss_value = loss.detach().item()
parameter_delta = (model.weight.detach() - before).abs().max().item()
assert torch.isfinite(loss).item() and parameter_delta > 0
print(f"loss={loss_value:.8f} max_parameter_delta={parameter_delta:.8f}")
