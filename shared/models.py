import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from math import sqrt, floor


# Available neuron nonlinearities (torch side). Keys match config.nonlinearity and the
# numpy registry in dynamics.py; a new one has to be added in both.
NONLIN_TORCH = {
    "tanh": torch.tanh,
    "softplus": F.softplus,
}

# Slope phi'(0) at the origin. The recurrent init is scaled by 1/phi'(0) so the initial
# gain phi'(0)*g stays at 1 for any nonlinearity (W_rec std = (1/phi'(0)) / sqrt(N)):
NONLIN_PHI0 = {
    "tanh": 1.0,
    "softplus": 0.5,
}


def _resolve_nonlin(name):
    """Return the torch nonlinearity name"""
    try:
        return NONLIN_TORCH[name]
    except KeyError:
        raise ValueError(
            f"unknown nonlinearity {name!r}; choose from {sorted(NONLIN_TORCH)}"
        )


class ContinuousRNN(nn.Module):
    """
    Continuous-time rate RNN with a full-rank recurrent weight, Euler-integrated:

        h_{t+1} = h_t + noise + alpha * (-h_t + phi(h_t) W_rec^T + x_t W_in)
        out_t   = phi(h_t) W_out

    phi is the neuron nonlinearity ("tanh" or "softplus").
    """
    def __init__(
        self,
        input_size,
        hidden_size=128,
        output_size=1,
        alpha=0.2,
        noise_std_h=0.0,
        train_input_weights=True,
        nonlinearity="tanh",
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.alpha = alpha
        self.noise_std_h = noise_std_h
        self.nonlinearity = nonlinearity          # saved
        self._phi = _resolve_nonlin(nonlinearity)

        self.W_in = nn.Parameter(torch.empty(input_size, hidden_size))
        self.W_rec = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.W_out = nn.Parameter(torch.empty(hidden_size, output_size))
        self.h0 = nn.Parameter(torch.zeros(hidden_size))

        if not train_input_weights:
            self.W_in.requires_grad = False

        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            # scale the recurrent init by 1/phi'(0) so the initial gain is 1 for any nonlinearity
            gain = 1.0 / NONLIN_PHI0[self.nonlinearity]
            self.W_in.normal_()
            self.W_rec.normal_(std=gain / (self.hidden_size ** 0.5))
            self.W_out.normal_(std=1.0 / self.hidden_size)
            self.h0.zero_()

    def forward(self, x, return_dynamics=False):
        """
        x: (B, T, input_size)
        returns:
            output: (B, T, output_size)
            optionally trajectories: (B, T, hidden_size)
        """
        B, T, _ = x.shape
        h = self.h0.unsqueeze(0).expand(B, -1)   # (B, H)
        r = self._phi(h)

        noise = torch.randn(B, T, self.hidden_size, device=x.device) * self.noise_std_h
        output = torch.zeros(B, T, self.output_size, device=x.device)

        trajectories = None
        if return_dynamics:
            trajectories = torch.zeros(B, T, self.hidden_size, device=x.device)

        for t in range(T):
            h = h + noise[:, t, :] + self.alpha * (
                -h + r @ self.W_rec.t() + x[:, t, :] @ self.W_in
            )
            r = self._phi(h)
            output[:, t, :] = r @ self.W_out

            if return_dynamics:
                trajectories[:, t, :] = h

        if return_dynamics:
            return output, trajectories
        return output


class LowRankRNN(nn.Module):
    """
    Continuous-time rate RNN with the recurrent weight constrained to rank r:

        W_rec = m @ n.T / hidden_size     (m, n each [hidden_size, rank])

        h_{t+1} = h_t + noise + alpha * (-h_t + phi(h_t) @ n @ m.T / hidden_size + x_t @ W_in)
        out_t   = phi(h_t) @ W_out

    phi is the neuron nonlinearity ("tanh" or "softplus").
    """
    def __init__(
        self,
        input_size,
        hidden_size=128,
        output_size=1,
        rank=2,
        alpha=0.2,
        noise_std_h=0.0,
        train_input_weights=True,
        W_in_init=None,
        m_init=None,
        n_init=None,
        W_out_init=None,
        nonlinearity="tanh",
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.rank = rank
        self.alpha = alpha
        self.noise_std_h = noise_std_h
        self.nonlinearity = nonlinearity          # name (saved)
        self._phi = _resolve_nonlin(nonlinearity)  # actual numpy nonlin

        self.W_in  = nn.Parameter(torch.empty(input_size, hidden_size))
        self.m     = nn.Parameter(torch.empty(hidden_size, rank))
        self.n     = nn.Parameter(torch.empty(hidden_size, rank))
        self.W_out = nn.Parameter(torch.empty(hidden_size, output_size))
        self.h0    = nn.Parameter(torch.zeros(hidden_size))

        if not train_input_weights:
            self.W_in.requires_grad = False

        self.reset_parameters(W_in_init, m_init, n_init, W_out_init)

    def reset_parameters(self, W_in_init=None, m_init=None, n_init=None, W_out_init=None):
        with torch.no_grad():
            if W_in_init is None:
                self.W_in.normal_()
            else:
                self.W_in.copy_(W_in_init)

            if m_init is None:
                self.m.normal_(std=1.0)
            else:
                self.m.copy_(m_init)

            if n_init is None:
                self.n.normal_(std=1.0)
            else:
                self.n.copy_(n_init)

            if W_out_init is None:
                self.W_out.normal_(std=1.0 / self.hidden_size)
            else:
                self.W_out.copy_(W_out_init)

            self.h0.zero_()

    def forward(self, x, return_dynamics=False):
        """
        x: (B, T, input_size)
        returns:
            output: (B, T, output_size)
            optionally trajectories: (B, T, hidden_size)
        """
        B, T, _ = x.shape
        h = self.h0.unsqueeze(0).expand(B, -1)   # (B, H)
        r = self._phi(h)

        noise  = torch.randn(B, T, self.hidden_size, device=x.device) * self.noise_std_h
        output = torch.zeros(B, T, self.output_size, device=x.device)

        trajectories = None
        if return_dynamics:
            trajectories = torch.zeros(B, T, self.hidden_size, device=x.device)

        for t in range(T):
            h = h + noise[:, t, :] + self.alpha * (
                -h
                + r @ self.n @ self.m.t() / self.hidden_size
                + x[:, t, :] @ self.W_in
            )
            r = self._phi(h)
            output[:, t, :] = r @ self.W_out

            if return_dynamics:
                trajectories[:, t, :] = h

        if return_dynamics:
            return output, trajectories
        return output

    def svd_orthogonalization(self):
        """Re-express m, n in an orthogonal basis via the SVD of m @ n.T (for analysis)."""
        with torch.no_grad():
            W = (self.m @ self.n.t()).cpu().numpy()
            U, s, Vt = np.linalg.svd(W, full_matrices=False)
            U, s, Vt = U[:, :self.rank], s[:self.rank], Vt[:self.rank, :]
            sqrt_s = np.sqrt(s)
            self.m.copy_(torch.from_numpy(U   * sqrt_s).to(self.m.device))
            self.n.copy_(torch.from_numpy(Vt.T * sqrt_s).to(self.n.device))


