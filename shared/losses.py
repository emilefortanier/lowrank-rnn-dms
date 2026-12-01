import torch


def loss_mse(output, y, mask):
    """
    Mean squared error between output and target, averaged over the decision window only
    (the mask is 1 there and 0 elsewhere).
    output, y, mask: (B, T, 1)
    """
    diff = (output - y) ** 2
    masked = diff * mask
    return masked.sum() / mask.sum().clamp(min=1)


def accuracy_old(output, y, mask):
    """
    Per-timestep accuracy: fraction of decision-window timesteps where the sign of the output
    matches the sign of the target. Superseded by accuracy_dms, which votes once per trial.
    output, y, mask: (B, T, 1)
    """
    correct = ((output * y) > 0).float()
    masked_correct = (correct * mask).sum()
    return masked_correct / mask.sum().clamp(min=1)


def accuracy_dms(output, y, mask):
    """
    Per-trial DMS accuracy: for each trial, take the sign of the mean readout over the decision
    window and compare it with the target sign; return the fraction of trials correct.
    output, y, mask: (B, T, 1)
    """
    m   = (mask[:, :, 0] == 1).float()            # (B, T) decision window
    den = m.sum(dim=1).clamp(min=1)
    dec = (output[:, :, 0] * m).sum(dim=1) / den  # mean readout over window, per trial
    tgt = (y[:, :, 0]      * m).sum(dim=1) / den
    return (torch.sign(dec) == torch.sign(tgt)).float().mean()
