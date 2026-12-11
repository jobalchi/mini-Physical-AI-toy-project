import torch
from minigrid.core.actions import Actions
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader

from mini_physical_ai.envs.grid_world import NUM_ACTIONS


def resolve_device(requested: str, cpu_threads: int) -> torch.device:
    if cpu_threads < 1:
        raise ValueError("CPU threads must be positive.")
    torch.set_num_threads(cpu_threads)
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in the current PyTorch session.")
    return torch.device(requested)


def run_epoch(
    model: torch.nn.Module,
    batches: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    model.train(optimizer is not None)
    total_loss = 0.0
    confusion = torch.zeros((NUM_ACTIONS, NUM_ACTIONS), dtype=torch.long)

    with torch.set_grad_enabled(optimizer is not None):
        for images, tokens, actions in batches:
            images, tokens, actions = images.to(device), tokens.to(device), actions.to(device)
            logits = model(images, tokens)
            loss = cross_entropy(logits, actions)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * actions.numel()
            predictions = logits.argmax(dim=1)
            indices = (actions * NUM_ACTIONS + predictions).cpu()
            confusion += torch.bincount(indices, minlength=NUM_ACTIONS**2).view_as(confusion)

    total = int(confusion.sum())
    support = confusion.sum(dim=1)
    return {
        "loss": total_loss / total,
        "accuracy": int(confusion.diag().sum()) / total,
        "action_recall": {
            Actions(action).name: float(confusion[action, action] / support[action])
            for action in range(NUM_ACTIONS) if support[action] > 0
        },
    }
