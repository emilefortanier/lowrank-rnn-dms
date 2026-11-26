import numpy as np

import torch
from sklearn.mixture import GaussianMixture, BayesianGaussianMixture
from random_encoding.models import SupportLowRankRNN


def stack_vecs(model):
    """
    Extracts the connectivity vectors of a LowRankRNN as a list of (hidden_size,) numpy arrays.
    Order: [m1, m2, ..., n1, n2, ..., W_in_row0, W_in_row1, ..., W_out_col0, ...]
    Total length: 2*rank + input_size + output_size arrays, each of shape (hidden_size,).
    This list is the input to gmm_fit, which treats each array as a feature dimension
    and each neuron as a data point to cluster into populations.
    """
    return (
            [model.m[:, i].detach().cpu().numpy() for i in range(model.rank)]
            + [model.n[:, i].detach().cpu().numpy() for i in range(model.rank)]
            + [model.W_in[i, :].detach().cpu().numpy() for i in range(model.input_size)]
            + [model.W_out[:, i].detach().cpu().numpy() for i in range(model.output_size)]
    )


def gram_factorization(G):
    """
    The rows of the returned matrix are the basis vectors whose Gramian matrix is G.
    :param G: ndarray representing a symmetric positive matrix
    :return: ndarray of shape (basis_dim, basis_dim)
    """
    w, v = np.linalg.eigh(G)
    x = v * np.sqrt(np.maximum(w, 0))  # clip negatives from numerical noise
    return x


def gmm_fit(neuron_weights,
            n_components=2,
            n_init=10,
            random_state=None,
            mean_precision_prior=None,
            weight_concentration_prior_type="dirichlet_process",
            weight_concentration_prior=None,
            ):
    """
    :param neuron_weights: list of (hidden_size,) arrays or (hidden_size, n_features) array
    :param n_components: number of populations to look for
    :param n_init: number of random seeds for the EM algorithm
    :param random_state: seed for reproducibility
    :param mean_precision_prior: high values force means close to 0
    :return: z — population label per neuron, fitted_model — the BayesianGaussianMixture object
    """
    if isinstance(neuron_weights, list):
        connectivity_matrix = np.vstack(neuron_weights).transpose()  # (hidden_size, n_features)
    else:
        connectivity_matrix = neuron_weights

    fitted_model = BayesianGaussianMixture(
        n_components=n_components,
        n_init=n_init,
        random_state=random_state,
        init_params="random",
        mean_precision_prior=mean_precision_prior,
        weight_concentration_prior_type=weight_concentration_prior_type,
        weight_concentration_prior=weight_concentration_prior,
    )
    fitted_model.fit(connectivity_matrix)
    pop_labels = fitted_model.predict(connectivity_matrix)
    return pop_labels, fitted_model


def to_support_net(model, pop_labels, new_size=None, take_means=False):
    """
    Build a SupportLowRankRNN from a trained LowRankRNN and GMM population labels.

    :param model:      trained LowRankRNN
    :param pop_labels: (hidden_size,) array of population labels from gmm_fit
    :param new_size:   hidden size of the support network (default: same as model)
    :param take_means: if True, initialise biases from population means; else zero biases
    :return: SupportLowRankRNN
    """


    connectivity_matrix = np.vstack(stack_vecs(model)).transpose()  # (hidden_size, 2R + input_size + output_size)
    _, counts = np.unique(pop_labels, return_counts=True)
    n_components = counts.shape[0]
    pop_fractions = (counts / model.hidden_size).tolist()

    if new_size is None:
        new_size = model.hidden_size

    # population means per weight type
    if take_means:
        means = np.vstack([connectivity_matrix[pop_labels == i].mean(axis=0) for i in range(n_components)])  # (n_components, basis_dim)
    else:
        means = np.zeros((n_components, connectivity_matrix.shape[1]))

    # per-population covariance matrices — one (basis_dim x basis_dim) per population
    covariances = [np.cov(connectivity_matrix[pop_labels == i].T) for i in range(n_components)]

    basis_dim = connectivity_matrix.shape[1]  # 2R + input_size + output_size

    # initialise coefficient tensors
    m_init     = torch.zeros(model.rank,        n_components, basis_dim)
    n_init     = torch.zeros(model.rank,        n_components, basis_dim)
    W_in_init  = torch.zeros(model.input_size,  n_components, basis_dim)
    W_out_init = torch.zeros(model.output_size, n_components, basis_dim)

    # bias tensors (population means)
    m_means    = torch.from_numpy(means[:, :model.rank]).t().float()
    n_means    = torch.from_numpy(means[:, model.rank: 2 * model.rank]).t().float()
    W_in_means = torch.from_numpy(means[:, 2 * model.rank: 2 * model.rank + model.input_size]).t().float()

    for i in range(n_components):
        G = covariances[i]
        coeffs = gram_factorization(G)  # (basis_dim, basis_dim) — rows are basis vectors
        for k in range(model.rank):
            m_init[k, i]    = torch.from_numpy(coeffs[k]).float()
            n_init[k, i]    = torch.from_numpy(coeffs[k + model.rank]).float()
        for k in range(model.input_size):
            W_in_init[k, i] = torch.from_numpy(coeffs[k + 2 * model.rank]).float()
        for k in range(model.output_size):
            W_out_init[k, i] = torch.from_numpy(coeffs[k + 2 * model.rank + model.input_size]).float()

    support_model = SupportLowRankRNN(
        input_size=model.input_size,
        hidden_size=new_size,
        output_size=model.output_size,
        noise_std_h=model.noise_std_h,
        alpha=model.alpha,
        rank=model.rank,
        n_populations=n_components,
        pop_fractions=pop_fractions,
        gaussian_basis_dim=basis_dim,
        m_coeffs_init=m_init,
        n_coeffs_init=n_init,
        W_in_coeffs_init=W_in_init,
        W_out_coeffs_init=W_out_init,
        m_biases_init=m_means,
        n_biases_init=n_means,
        W_in_biases_init=W_in_means,
    )
    return support_model
