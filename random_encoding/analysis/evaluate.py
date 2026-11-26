import torch
# NOTE: legacy/dead — `sample_batch_sliding` does not exist in data.py (never did).
# Kept for reference; not used by any live code path.
from random_encoding.data import sample_batch_sliding

def eval_over_starts(
    model,
    vocab,
    embed_dim,
    total_dim,
    eval_starts,
    context_scale=75.0,
    device="cpu",
    seed=123,
    batch_size=2000,
    noise_std=0.3,
):
    """
    Returns:
      starts: list of start_idx
      accs: list of accuracy for each start_idx
    """
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    accs = []

    model.eval()
    with torch.no_grad():
        for start_idx in eval_starts:
            x, y, _, _ = sample_batch_sliding(
                start_idx=start_idx,
                embed_dim=embed_dim,
                total_dim=total_dim,
                batch_size=batch_size,
                vocab=vocab,
                context_scale=context_scale,
                generator=g,
                device=device,
                noise_std=noise_std,
            )
            logits = model(x)
            pred = logits.argmax(dim=1)
            acc = (pred == y).float().mean().item()
            accs.append(acc)

    return list(eval_starts), accs
