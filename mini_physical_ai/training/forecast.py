import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader

from mini_physical_ai.models.wam import STATE_FIELDS, WAM
from mini_physical_ai.models.wm_state import BOARD_CELLS


def run_forecast_epoch(
    model: WAM,
    batches: DataLoader,
    device: torch.device,
    state_weight: float,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    model.train(optimizer is not None)
    names = ("actions", *STATE_FIELDS)
    support = torch.zeros(model.horizon, dtype=torch.long, device=device)
    changed_support = torch.zeros_like(support)
    hits = {name: torch.zeros_like(support) for name in (*names, "scene", "changed_tiles")}
    totals = torch.zeros(2, device=device)

    with torch.set_grad_enabled(optimizer is not None):
        for images, tokens, batch in batches:
            batch = {name: value.to(device) for name, value in batch.items()}
            valid = batch["mask"]
            forecast = model.predict_chunk(images.to(device), tokens.to(device))

            losses = {}
            for name in names:
                logits = getattr(forecast, name)[valid]
                losses[name] = cross_entropy(logits.flatten(0, -2), batch[name][valid].flatten())
            state_loss = sum(losses[name] for name in STATE_FIELDS) / len(STATE_FIELDS)
            loss = losses["actions"] + state_weight * state_loss
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            totals += torch.stack((losses["actions"].detach(), state_loss.detach())) * valid.sum()
            support += valid.sum(dim=0)
            matches = {name: getattr(forecast, name).argmax(dim=-1).eq(batch[name]) for name in names}
            for name in ("actions", "position", "heading", "carrying"):
                hits[name] += (matches[name] & valid).sum(dim=0)
            hits["tiles"] += (matches["tiles"] & valid[..., None]).sum(dim=(0, 2))
            scene_matches = matches["tiles"].all(dim=-1) & matches["position"] & matches["heading"] & matches["carrying"]
            hits["scene"] += (scene_matches & valid).sum(dim=0)
            changed = batch["tiles"].ne(batch["current_tiles"][:, None, :]) & valid[..., None]
            changed_support += changed.sum(dim=(0, 2))
            hits["changed_tiles"] += (matches["tiles"] & changed).sum(dim=(0, 2))

    counts = support.tolist()
    changed_counts = changed_support.tolist()
    matches = {name: values.tolist() for name, values in hits.items()}
    per_step = []
    for index, count in enumerate(counts):
        if not count:
            break
        changed_count = changed_counts[index]
        per_step.append({
            "step": index + 1,
            "examples": count,
            "action_accuracy": matches["actions"][index] / count,
            "position_accuracy": matches["position"][index] / count,
            "heading_accuracy": matches["heading"][index] / count,
            "carrying_accuracy": matches["carrying"][index] / count,
            "scene_exact_accuracy": matches["scene"][index] / count,
            "tile_accuracy": matches["tiles"][index] / (count * BOARD_CELLS),
            "changed_tiles": changed_count,
            "changed_tile_accuracy": matches["changed_tiles"][index] / changed_count if changed_count else None,
        })

    action_loss, state_loss = (totals / sum(counts)).tolist()
    return {
        "loss": action_loss + state_weight * state_loss,
        "action_loss": action_loss,
        "state_loss": state_loss,
        "by_horizon": per_step,
    }
