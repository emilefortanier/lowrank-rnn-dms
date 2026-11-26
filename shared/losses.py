import torch


def loss_mse(output, y, mask):
    """
    Masked MSE loss.
    output, y, mask: (B, T, 1)
    Loss only over decision period
    """
    diff = (output - y) ** 2
    masked = diff * mask
    return masked.sum() / mask.sum().clamp(min=1)


def accuracy_old(output, y, mask):
    """
    Old way of computing accuracy.
    Fraction of masked timesteps where sign(output) matches sign(y), for all
    masked timesteps in the batch.
    output, y, mask: (B, T, 1)
    """
    correct = ((output * y) > 0).float()
    masked_correct = (correct * mask).sum()
    return masked_correct / mask.sum().clamp(min=1)


def accuracy_dms(output, y, mask):
    """
    Per-trial DMS accuracy: sign (mean readout over the decision window); fraction of trials correct.
    Same as Dubreuil's dms.accuracy_dms (and our pairwise_accuracy).
    output, y, mask: (B, T, 1)
    """
    m   = (mask[:, :, 0] == 1).float()            # (B, T) decision window
    den = m.sum(dim=1).clamp(min=1)
    dec = (output[:, :, 0] * m).sum(dim=1) / den  # mean readout over window, per trial
    tgt = (y[:, :, 0]      * m).sum(dim=1) / den
    return (torch.sign(dec) == torch.sign(tgt)).float().mean()
