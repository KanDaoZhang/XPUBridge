import torch
import torch.cuda as tc
import torch.distributed as dist
from flash_attn import flash_attn_func
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader


def train(model_head, dataset, rank):
    tc.set_device(rank)
    dist.init_process_group(backend="nccl")
    device = tc.current_device()
    model_head.to(device)
    optimizer = torch.optim.AdamW(model_head.parameters())
    scaler = GradScaler()
    loader = DataLoader(dataset, batch_size=2, pin_memory=True)

    for query, key, value, labels in loader:
        query, key, value, labels = (t.to(device) for t in (query, key, value, labels))
        optimizer.zero_grad()
        with autocast(dtype=torch.float16):
            hidden = flash_attn_func(query, key, value, causal=True)
            logits = model_head(hidden.flatten(2))
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), labels.flatten(), ignore_index=-100
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        active = torch.nonzero(labels != -100)
        print("loss", loss.detach().item(), "active tokens", active.size(0))

    dist.destroy_process_group()
