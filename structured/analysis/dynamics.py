"""
dynamics.py — reduced (kappa) dynamics of a LowRankRNN, at any rank R.

Works straight from the stored m, n, W_in and the net's nonlinearity (there is no full
W_rec here). kappa coordinates use the Gram projection, since m_r may not remain orthogonal during training
ensures that the m_r we visualize are the actual m_r we found during training

layout (models.LowRankRNN):
    net.m, net.n     : (N, R)   W_rec = m @ n.T / N
    net.W_in         : (D, N)   drive I = u @ W_in
    net.nonlinearity : "tanh" | "softplus"  (read via net_nonlin; phi/phi' in NONLIN_NUMPY)

coordinates:
    M = net.m,  G = M.T @ M (gram correction)
    lift    : x     = M @ kappa + I_orth
    project : kappa = G^{-1} M.T x
    I_orth  = I - M G^{-1} M.T I          (part of the drive outside span(M))

velocity:
    F(x) = -x + M (N_mat.T phi(x)) / N + I        (full N-dim)
    kdot = project(F(lift(kappa)))                 (reduced, used for the flow fields)

needs numpy + scipy.optimize.root (no torch).
"""

import collections
import warnings
import numpy as np
from scipy.optimize import root



#%% small helpers

def _np(a):
    """Detach a torch tensor (or pass through a numpy array/scalar) to float64 numpy."""
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=float)



#%% nonlinearity handling.
# Current options are:
# tanh     : phi'(x) = 1 - tanh(x)^2
# softplus : phi(x)  = log(1+e^x) = logaddexp(0, x)
#            phi'(x) = sigmoid(x) = 0.5*(1 + tanh(x/2))


def _tanh(x):
    return np.tanh(x)


def _tanh_prime(x):
    return 1.0 - np.tanh(x) ** 2


def _softplus(x):
    return np.logaddexp(0.0, x)


def _softplus_prime(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))     # = sigmoid(x), overflow-free


NONLIN_NUMPY = {
    "tanh": (_tanh, _tanh_prime),
    "softplus": (_softplus, _softplus_prime),
}


def _pair(nonlin):
    try:
        return NONLIN_NUMPY[nonlin]
    except KeyError:
        raise ValueError(
            f"unknown nonlinearity {nonlin!r}; choose from {sorted(NONLIN_NUMPY)}"
        )


def phi(x, nonlin="tanh"):
    return _pair(nonlin)[0](np.asarray(x, dtype=float))


def phi_prime(x, nonlin="tanh"):
    """Per-neuron gain phi'(x) for the selected nonlinearity."""
    return _pair(nonlin)[1](np.asarray(x, dtype=float))


def net_nonlin(net):
    """nonlinearity of an already-trained net; falls back to 'tanh' if not recorded."""
    nl = getattr(net, "nonlinearity", None)
    if nl is None:
        warnings.warn("net has no .nonlinearity attribute; assuming 'tanh' for dynamics analysis")
        return "tanh"
    return nl



#%% connectivity extraction

def extract_connectivity(net):
    """
    (M, N_mat, N) as numpy arrays:
        M     : (N, R) = net.m   (left modes m_r)
        N_mat : (N, R) = net.n   (right modes n_r)
        N     : int    = net.hidden_size
    """
    M = _np(net.m)
    N_mat = _np(net.n)
    if M.ndim != 2 or N_mat.shape != M.shape:
        raise ValueError(f"expected m, n as (N, R); got {M.shape} and {N_mat.shape}")
    N = int(net.hidden_size)
    if M.shape[0] != N:
        raise ValueError(f"m has {M.shape[0]} rows but hidden_size={N}")
    return M, N_mat, N


def input_drive(net, u=None):
    """
    Map an input vector u of shape (D,) to the N-dim recurrent drive  I = u @ W_in.
    Collapses ANY input dimension D to a single (N,) vector. u=None -> zero drive.
    """
    N = int(net.hidden_size)
    if u is None:     # note u is here raw input
        return np.zeros(N)
    W_in = _np(net.W_in)                       # (D, N)
    u = _np(u).reshape(-1)                     # (D,)
    if u.shape[0] != W_in.shape[0]:
        raise ValueError(f"u has D={u.shape[0]} but W_in expects D={W_in.shape[0]}")
    return u @ W_in                            # (N,)


#%% gram-matrix coordinate machinery
def gram(M):
    """G = M.T @ M  (R x R). Gram matrix compesation for overlapping m vectors"""
    return M.T @ M


def gram_inv(M):
    """G^{-1} for direct usage in projection"""
    return np.linalg.inv(M.T @ M)


def project(x, M, Ginv=None):
    """
    kappa = G^{-1} M.T x — coordinates of x on the (non-orthogonal) modes M.
    x: (N,) for one state, or (K, N) for a stack of K states (a trajectory, or a grid
    of points) -> (K, R).
    """
    if Ginv is None:
        Ginv = gram_inv(M)
    x = np.asarray(x, dtype=float)
    return (x @ M) @ Ginv    # note: no division by N (unlike dubrieul)


def lift(kappa, M, I_orth=0.0):
    """
    x = M kappa + I_orth.
    kappa of shape (R,) -> (N,)  or  (K, R) -> (K, N). I
    """
    kappa = np.asarray(kappa, dtype=float)
    return kappa @ M.T + I_orth


def orthogonalize_input(I, M, Ginv=None):
    """
    Remove the span(M) component of the drive:  I_orth = I - M G^{-1} M.T I.
    """
    if Ginv is None:
        Ginv = gram_inv(M)
    I = np.asarray(I, dtype=float)
    return I - M @ (Ginv @ (M.T @ I))


#%% velocity and jacobians
def velocity(x, M, N_mat, N, I=0.0, nonlin="tanh"):
    """
    Full N-dim velocity  F(x) = -x + M (N_mat.T phi(x)) / N + I
    """
    x = np.asarray(x, dtype=float)
    rec = (phi(x, nonlin) @ N_mat) @ M.T / N   # (K,N)@(N,R)->(K,R)@(R,N)->(K,N)
    return -x + rec + I


def jacobian(x, M, N_mat, N, nonlin="tanh"):
    """
    Jacobian of F at a state x:
        DF = -Id + (1/N) M (N_mat * phi'(x)[:, None]).T     (N x N)
    """
    pp = phi_prime(x, nonlin)                  # (N,)
    return -np.eye(N) + (M @ (N_mat * pp[:, None]).T) / N


def reduced_jacobian(x, M, N_mat, N, nonlin="tanh"):
    """
    R x R Jacobian in mode coordinates, recurrent part only (drop the -Id leak,
    so the stability cut is Re(eig) <= 1 instead of <= 0):
        J[a, b] = (1/N) sum_j M[j,a] N_mat[j,b] phi'(x_j)
                = (M.T @ (N_mat * phi'(x)[:, None])) / N
    The G^{-1} from the projection cancels here, so the eigenvalues (and the fixed-point
    classification) come out exact even when the modes aren't orthogonal.
    """
    pp = phi_prime(x, nonlin)
    return (M.T @ (N_mat * pp[:, None])) / N


def reduced_velocity(kappa, M, N_mat, N, I=0.0, Ginv=None, nonlin="tanh"):
    """
    kappa-space velocity for the flow fields:  kdot = project(F(M kappa + I_orth)).
    The drive I enters both via I_orth in the lift and via its in-mode projection in F.
    kappa: (R,) or (K, R).
    """
    if Ginv is None:
        Ginv = gram_inv(M)
    N_ = N
    I = np.zeros(N_) if np.isscalar(I) else np.asarray(I, dtype=float)
    I_orth = orthogonalize_input(I, M, Ginv)
    x = lift(kappa, M, I_orth)
    F = velocity(x, M, N_mat, N_, I, nonlin)
    return project(F, M, Ginv)


#%% fixed points (find + classify)
FixedPoint = collections.namedtuple(
    "FixedPoint", ["kappa", "x", "eigvals", "index", "kind", "spiral"]
)


def classify_fixed_point(x, M, N_mat, N, threshold=1.0, imag_tol=1e-8, nonlin="tanh"):
    """
    Classify the fixed point at x from the reduced R x R Jacobian spectrum.
    Returns (eigvals, index, kind, spiral):
        eigvals : complex (R,)
        index   : #{ Re(eig) > threshold }  (unstable directions)
        kind    : 'stable' (0) / 'source' (R) / 'saddle-k' (0<k<R)
        spiral  : any |Im(eig)| > imag_tol  (rotational structure)
    """
    Jr = reduced_jacobian(x, M, N_mat, N, nonlin)
    eig = np.linalg.eigvals(Jr)                # complex; imaginary part kept
    R = M.shape[1]
    index = int(np.sum(np.real(eig) > threshold))
    if index == 0:
        kind = "stable"
    elif index == R:
        kind = "source"
    else:
        kind = f"saddle-{index}"
    spiral = bool(np.any(np.abs(np.imag(eig)) > imag_tol))
    return eig, index, kind, spiral


def _solve_worker(args):
    """Top-level (picklable) worker for the optional parallel fixed-point search."""
    x0, M, N_mat, N, I, nojac, nonlin = args

    def F(x):
        return -x + (phi(x, nonlin) @ N_mat) @ M.T / N + I

    def FJac(x):
        pp = phi_prime(x, nonlin)
        return -np.eye(N) + (M @ (N_mat * pp[:, None]).T) / N

    sol = root(F, x0, jac=None if nojac else FJac)
    return sol.x if sol.success else None


def find_fixed_points(
    net,
    I=None,
    kappa_lims=None,
    grid_points=5,
    kappa_starts=None,
    dedup_tol=1e-2,
    nojac=False,
    n_jobs=1,
    nonlin=None,
):
    """
    Fixed points of F, via scipy.optimize.root from starts lifted off a grid in
    kappa-space. Works at any R (the grid spans all R axes); solved in full N-D, with
    kappa read out by the Gram projection.

    net          : LowRankRNN
    I            : (N,) drive or None (zero). Use input_drive(net, u).
    kappa_lims   : R (lo, hi) tuples for the start grid (default (-3, 3) per axis)
    grid_points  : starts per axis -> grid_points**R total
    kappa_starts : (K, R) explicit starts, overrides the grid
    dedup_tol    : merge fixed points closer than this in kappa-space
    nojac        : skip the analytic Jacobian (use for a non-smooth phi like relu)
    n_jobs       : 1 = serial; >1 = ProcessPoolExecutor
    nonlin       : name; None -> net.nonlinearity (falls back to 'tanh')

    Returns list[FixedPoint] with .kappa, .x, .eigvals, .index, .kind, .spiral.
    """
    M, N_mat, N = extract_connectivity(net)
    Ginv = gram_inv(M)
    R = M.shape[1]
    if nonlin is None:
        nonlin = net_nonlin(net)

    I = np.zeros(N) if I is None else np.asarray(I, dtype=float)    # check if there is an actual input vector, if in
    I_orth = orthogonalize_input(I, M, Ginv)

    # Build the kappa-space grid of starting points
    if kappa_starts is None:
        if kappa_lims is None:
            kappa_lims = [(-3.0, 3.0)] * R
        if len(kappa_lims) != R:
            raise ValueError(f"kappa_lims must have R={R} entries, got {len(kappa_lims)}")
        axes = [np.linspace(lo, hi, grid_points) for (lo, hi) in kappa_lims]
        mesh = np.meshgrid(*axes, indexing="ij")
        kappa_starts = np.stack([g.ravel() for g in mesh], axis=1)  # (grid_points**R, R)
    kappa_starts = np.asarray(kappa_starts, dtype=float)

    x0s = lift(kappa_starts, M, I_orth)                              # (K, N)

    # Solve from each start
    if n_jobs == 1:
        def F(x):
            return velocity(x, M, N_mat, N, I, nonlin)

        def FJac(x):
            return jacobian(x, M, N_mat, N, nonlin)

        raw = []
        for x0 in x0s:
            sol = root(F, x0, jac=None if nojac else FJac)
            raw.append(sol.x if sol.success else None)
    else:
        from concurrent.futures import ProcessPoolExecutor
        args = [(x0, M, N_mat, N, I, nojac, nonlin) for x0 in x0s]
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            raw = list(ex.map(_solve_worker, args))

    # Deduplicate in kappa-space and classify
    fps, seen = [], []
    for x_sol in raw:
        if x_sol is None:
            continue
        k = project(x_sol, M, Ginv)                                 # (R,)
        if any(np.linalg.norm(k - ks) < dedup_tol for ks in seen):    # check for duplications, if distance new fixed points
                                                                      # from all found fixed points is large enough it's a new fixed point
            continue
        seen.append(k)
        eig, index, kind, spiral = classify_fixed_point(x_sol, M, N_mat, N, nonlin=nonlin)
        fps.append(FixedPoint(kappa=k, x=x_sol, eigvals=eig,
                              index=index, kind=kind, spiral=spiral))
    return fps


def summarize_fixed_points(fps):
    """print a list[FixedPoint] as a table."""
    if not fps:
        print("no fixed points found")
        return
    R = len(fps[0].kappa)
    header = "  ".join([f"k{r+1}" for r in range(R)])
    print(f"{'#':>2}  {header:>{6*R}}  {'kind':<9} {'spiral':<7} eigenvalues (Re±Imj)")
    print("-" * (20 + 6 * R + 40))
    for i, fp in enumerate(fps):
        kstr = "  ".join(f"{k:+.3f}" for k in fp.kappa)
        estr = ", ".join(
            f"{e.real:+.3f}{'+' if e.imag >= 0 else '-'}{abs(e.imag):.3f}j" for e in fp.eigvals
        )
        print(f"{i:>2}  {kstr}  {fp.kind:<9} {str(fp.spiral):<7} [{estr}]")
