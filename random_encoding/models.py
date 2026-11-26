"""
random_encoding/models.py — the mixture-of-Gaussians SupportLowRankRNN (mean-field / GMM track).
The base ContinuousRNN / LowRankRNN live in shared/models.py.
"""
import torch
import torch.nn as nn
import numpy as np
from math import sqrt, floor

from shared.models import _resolve_nonlin, NONLIN_TORCH, NONLIN_PHI0   # shared nonlinearity registry


class SupportLowRankRNN(nn.Module):
    """
    This class implements the mixture-of-gaussians, low-rank RNN. The difference with the low-rank RNN is that
    all vectors are defined as transformation of a gaussian basis of dimensionality b for each population.

    For example the matrix m, instead of having Nxr free parameters, is parametrized by a tensor
    m_weights of shape (r, p, b) (where r is the rank, p is the number of populations). A gaussian basis of
    shape Nxb is sampled, and m is then computed from the basis and the weights, by assigning each neuron to a
    population monotonically.

    The weights defined above correspond to a linear transformation of the gaussian basis (ie the expectancy
    of the final distribution obtained is always zero). Affine transforms can be defined by setting biases.
    """

    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        noise_std_h=0.0,
        alpha=0.2,
        rank=1,
        n_populations=1,
        pop_fractions=None,
        gaussian_basis_dim=None,
        m_coeffs_init=None,
        n_coeffs_init=None,
        W_in_coeffs_init=None,
        W_out_coeffs_init=None,
        m_biases_init=None,
        n_biases_init=None,
        W_in_biases_init=None,
        train_biases=False,
        nonlinearity="tanh",
    ):
        """
        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std_h: float
        :param alpha: float
        :param rank: int
        :param n_populations: int, number of populations
        :param weights: list, proportion of total neurons per population
        :param gaussian_basis_dim: dimensionality of gaussian basis (default: 2R + input_size)
        :param m_coeffs_init:     (rank, n_populations, gaussian_basis_dim) — basis coefficients for m
        :param n_coeffs_init:     (rank, n_populations, gaussian_basis_dim) — basis coefficients for n
        :param W_in_coeffs_init:  (input_size, n_populations, gaussian_basis_dim)
        :param W_out_coeffs_init: (output_size, n_populations, gaussian_basis_dim)
        """
        super(SupportLowRankRNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.noise_std_h = noise_std_h
        self.alpha = alpha
        self.rank = rank
        self.n_populations = n_populations
        self.gaussian_basis_dim = (
            2 * rank + input_size if gaussian_basis_dim is None else gaussian_basis_dim
        )
        self.nonlinearity = nonlinearity              # recorded string (saved in checkpoints)
        self.non_linearity = _resolve_nonlin(nonlinearity)  # the callable (name kept for back-compat)

        self.gaussian_basis = nn.Parameter(
            torch.randn((self.gaussian_basis_dim, hidden_size)), requires_grad=False
        )
        self.pop_mask = nn.Parameter(
            torch.zeros((n_populations, hidden_size)), requires_grad=False
        )
        if pop_fractions is None:
            neurons_per_pop = hidden_size // n_populations
            for i in range(n_populations):
                self.pop_mask[i, neurons_per_pop * i: neurons_per_pop * (i + 1)] = 1
            self.pop_fractions = [neurons_per_pop / hidden_size] * n_populations
        else:
            k = 0
            self.pop_fractions = nn.Parameter(torch.tensor(pop_fractions), requires_grad=False)
            for i in range(n_populations):
                self.pop_mask[i, k: k + floor(pop_fractions[i] * hidden_size)] = 1
                k += floor(pop_fractions[i] * hidden_size)

        # Basis coefficients: entries of (gram factorization of) the covariance matrix found through GMM.
        # Coeffs get multiplied with gaussian_basis to produce the actual network weight vectors

        def _make_coeffs(init, *shape):
            data = init.clone() if init is not None else torch.empty(*shape).normal_()
            return nn.Parameter(data)

        def _make_coeffs_scaled(init, *shape, std):
            "Same as above, but with std instead of 1 / hidden_size ** 0.5"
            data = init.clone() if init is not None else torch.empty(*shape).normal_(std=std)
            return nn.Parameter(data)

        self.W_in_coeffs  = _make_coeffs(W_in_coeffs_init,  input_size,  n_populations, self.gaussian_basis_dim)
        self.m_coeffs     = _make_coeffs_scaled(m_coeffs_init,  rank, n_populations, self.gaussian_basis_dim, std=1 / hidden_size ** 0.5)
        self.n_coeffs     = _make_coeffs_scaled(n_coeffs_init,  rank, n_populations, self.gaussian_basis_dim, std=1 / hidden_size ** 0.5)
        self.W_out_coeffs = _make_coeffs_scaled(W_out_coeffs_init, output_size, n_populations, self.gaussian_basis_dim, std=1 / hidden_size)

        # Biases — direct additive offsets per population (not basis-expanded)
        def _make_bias(init, *shape):
            data = init.clone() if init is not None else torch.zeros(*shape)
            return nn.Parameter(data, requires_grad=train_biases)

        self.W_in_biases = _make_bias(W_in_biases_init, input_size,  n_populations)
        self.m_biases    = _make_bias(m_biases_init,    rank,        n_populations)
        self.n_biases    = _make_bias(n_biases_init,    rank,        n_populations)

        self.h0_coeffs = nn.Parameter(torch.zeros(n_populations, self.gaussian_basis_dim), requires_grad=False)

        self.W_in, self.m, self.n, self.W_out, self.h0 = [None] * 5
        self._define_proxy_parameters()

    def _define_proxy_parameters(self):
        # Each weight vector = sum over populations of (coeffs @ basis) * support_mask + bias * support_mask
        self.W_in = (
            torch.sum((self.W_in_coeffs @ self.gaussian_basis) * self.pop_mask, dim=1)
            + self.W_in_biases @ self.pop_mask
        )
        self.m = (
            torch.sum((self.m_coeffs @ self.gaussian_basis) * self.pop_mask, dim=1).t()
            + (self.m_biases @ self.pop_mask).t()
        )
        self.n = (
            torch.sum((self.n_coeffs @ self.gaussian_basis) * self.pop_mask, dim=1).t()
            + (self.n_biases @ self.pop_mask).t()
        )
        self.W_out = torch.sum(
            (self.W_out_coeffs @ self.gaussian_basis) * self.pop_mask, dim=1
        ).t()
        self.h0 = torch.sum(
            (self.h0_coeffs @ self.gaussian_basis) * self.pop_mask, dim=0
        )

    def forward(self, x, return_dynamics=False):
        """
        x: (B, T, input_size)
        returns:
            output: (B, T, output_size)
            optionally trajectories: (B, T, hidden_size)
        """
        B, T, _ = x.shape
        h = self.h0.unsqueeze(0).expand(B, -1)  # (B, H)
        r = self.non_linearity(h)

        noise = torch.randn(B, T, self.hidden_size, device=x.device) * self.noise_std_h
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
            r = self.non_linearity(h)
            output[:, t, :] = r @ self.W_out

            if return_dynamics:
                trajectories[:, t, :] = h

        if return_dynamics:
            return output, trajectories
        return output

    def clone(self):
        new_model = SupportLowRankRNN(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            output_size=self.output_size,
            noise_std_h=self.noise_std_h,
            alpha=self.alpha,
            rank=self.rank,
            n_populations=self.n_populations,
            pop_fractions=self.pop_fractions.tolist() if hasattr(self.pop_fractions, 'tolist') else self.pop_fractions,
            gaussian_basis_dim=self.gaussian_basis_dim,
            m_coeffs_init=self.m_coeffs.data.clone(),
            n_coeffs_init=self.n_coeffs.data.clone(),
            W_in_coeffs_init=self.W_in_coeffs.data.clone(),
            W_out_coeffs_init=self.W_out_coeffs.data.clone(),
            m_biases_init=self.m_biases.data.clone(),
            n_biases_init=self.n_biases.data.clone(),
            W_in_biases_init=self.W_in_biases.data.clone(),
            nonlinearity=self.nonlinearity,
        )
        new_model.gaussian_basis.data.copy_(self.gaussian_basis.data)
        new_model._define_proxy_parameters()
        return new_model

    def load_state_dict(self, state_dict, strict=True):
        """Override to recompute proxy parameters after loading weights."""
        super().load_state_dict(state_dict, strict)
        self._define_proxy_parameters()

    def resample_basis(self):
        """Resample the gaussian basis"""
        self.gaussian_basis.data.normal_()
        self._define_proxy_parameters()

    













