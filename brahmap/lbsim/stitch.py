# copied from https://github.com/martamonelli/STITCH/tree/15fa8788cff869b7a458c99ec557e90655fb9350

import numpy as np

from scipy.sparse.linalg import cg, LinearOperator
from scipy.interpolate import CubicSpline


class EmbeddingOperator:
    '''
    Embedding operator P: R^n -> R^n_tot, a 0/1 matrix with exactly one 1 per column.
    It places the n entries of a vector at the positions `idx` of a longer timeline of
    length n_tot, filling every other position with zeros.

    The matrix is never built: P is a scatter and its transpose P^T is a gather.

    For n_tot = 5, n = 3 and idx = [0, 1, 2]:

        P = [[1,0,0],
             [0,1,0],
             [0,0,1],
             [0,0,0],
             [0,0,0]]

    ARGUMENTS____________________________________________
    idx:   positions (in the extended timeline) of the n embedded samples, shape (n,)
    n_tot: length of the extended timeline
    '''
    def __init__(self, idx, n_tot):
        idx = np.asarray(idx, dtype=int)
        if idx.ndim != 1:
            raise ValueError("idx must be one-dimensional")
        if len(np.unique(idx)) != len(idx):
            raise ValueError("idx must not contain repeated positions")
        if len(idx) > 0 and (idx.min() < 0 or idx.max() >= n_tot):
            raise ValueError("idx must lie in [0, n_tot)")
        self.idx = idx
        self.n = len(idx)
        self.n_tot = n_tot

    def __call__(self, v):
        '''P v: embeds v (length n) into a vector of length n_tot'''
        if len(v) != self.n:
            raise ValueError(f"expected a vector of length {self.n}, got {len(v)}")
        z = np.zeros(self.n_tot)
        z[self.idx] = v
        return z

    def T(self, w):
        '''P^T w: extracts from w (length n_tot) the entries at the embedded positions'''
        if len(w) != self.n_tot:
            raise ValueError(f"expected a vector of length {self.n_tot}, got {len(w)}")
        return w[self.idx]


def _embedding_operators(nsamp_x, nsamp_y):
    '''
    Returns (P_y, P_x), the embedding operators of the observed samples y and of the
    synthetic samples x into the extended timeline [y, x] of length nsamp_y + nsamp_x.
    (x is appended to y.)

    Only these two operators encode where the data and the extension sit: gaps or flagged
    samples can be handled by changing the `idx` arrays alone.
    '''
    n_tot = nsamp_y + nsamp_x
    P_y = EmbeddingOperator(np.arange(nsamp_y), n_tot)
    P_x = EmbeddingOperator(np.arange(nsamp_y, n_tot), n_tot)
    return P_y, P_x


def _Cinv_func(Pinv, w):
    '''
    Applies the inverse of the circulant covariance C to w:  C^-1 w = IDFT(Pinv * DFT(w)).

    ARGUMENTS____________________________________________
    Pinv:  inverse of the power spectrum, as a function of frequency (same length as w)
    w:     vector of length n_tot
    '''
    if len(w) != len(Pinv):
        raise ValueError("w and Pinv must have the same length")

    result_complex = np.fft.ifft(Pinv * np.fft.fft(w))
    imag_max = np.max(np.abs(result_complex.imag))
    real_max = np.max(np.abs(result_complex.real))

    assert imag_max / max(real_max, 1.0) < 1e-10, "result_complex has a large imaginary part"
    return result_complex.real


def _P_oof_func(freqs,sigma,fknee_hz,alpha,fmin_hz):
    '''
    Theoretical formula for 1/f power spectrum in frequency
    See "toast" engine in https://litebird-sim.readthedocs.io/en/latest/noise.html#litebird_sim.noise.add_one_over_f_noise
    '''
    f_alpha = np.abs(freqs)**alpha
    return sigma**2*(f_alpha + fknee_hz**alpha)/(f_alpha + fmin_hz**alpha)*len(freqs)


def _bins(n, bin_size):
    '''
    Splits n samples in bins of bin_size samples; the last bin takes whatever is left.
    Returns the first sample of each bin, the number of samples in each bin and the position
    of the center of each bin (in units of samples).
    '''
    starts = np.arange(0, n, bin_size)
    counts = np.diff(np.append(starts, n))
    centers = starts + (counts - 1)/2
    return starts, counts, centers


def inpainting_func(tod, nsamp_x, net_detector_ukrts, fknee_hz, alpha, fmin_hz, sampling_rate_hz, bin_size=1):
    '''
    Given a TOD chunk y, returns a synthetic extension x such that the extended timeline [x, y]
    is statistically consistent with a circulant 1/f noise covariance C.

    With the embedding operators P_y (y -> [y, 0]) and P_x (x -> [0, x]), the extension is the
    conditional maximum of p(x | y, C), i.e. the solution of

        (P_x^T C^-1 P_x) x = - (P_x^T C^-1 P_y) y

    which is solved with conjugate gradient, applying C^-1 with FFTs.

    ARGUMENTS____________________________________________
    tod:                 noise TOD chunk y, length must be divisible by bin_size
    nsamp_x:             number of samples of the extension x
    net_detector_ukrts:  detector NET in uK sqrt(s)
    fknee_hz:            knee frequency of the 1/f noise (>= 0)
    alpha:               spectral slope of the 1/f noise
    fmin_hz:             minimum frequency of the 1/f noise (> 0)
    sampling_rate_hz:    sampling rate of the TOD
    bin_size:            samples are averaged in bins of this size before solving; the solution
                         is then interpolated back to the original sampling with a cubic spline

    RETURNS______________________________________________
    the extension x, with nsamp_x samples (it is appended to the chunk: the extended timeline is [y, x])
    '''
    if fknee_hz < 0:
        raise ValueError("fknee_hz cannot be negative")
    if fmin_hz <= 0:
        raise ValueError("fmin_hz must be positive")
    if bin_size <= 0:
        raise ValueError("bin_size has to be a positive integer")

    nsamp_y = len(tod)

    # average the chunk in bins of bin_size samples; the last bin takes whatever is left
    starts_y, counts_y, _ = _bins(nsamp_y, bin_size)
    tod_binned = np.add.reduceat(tod, starts_y)/counts_y

    # the extension is binned in the same way
    starts_x, counts_x, centers_x = _bins(nsamp_x, bin_size)
    nsamp_x_binned = len(starts_x)
    nsamp_y_binned = len(starts_y)

    nsamp_tot_binned = nsamp_x_binned + nsamp_y_binned
    sampling_rate_hz_binned = sampling_rate_hz/bin_size

    if nsamp_x % bin_size != 0:
        print("trucation because nsamp_x is not divisible by bin_size, shouldn't be a problem")

    # full frequencies and power spectrum
    freqs_binned = np.fft.fftfreq(nsamp_tot_binned, d=1/(sampling_rate_hz_binned))
    sigma_binned = net_detector_ukrts * np.sqrt(sampling_rate_hz_binned) / 1e6 #as in rescale_noise
    P_oof_binned = _P_oof_func(freqs_binned,sigma_binned,fknee_hz,alpha,fmin_hz)

    if np.any(P_oof_binned <= 0):
        raise ValueError("power spectrum must be positive")

    Pinv_oof_binned = 1/P_oof_binned

    # embedding operators of y and x into the extended timeline [y, x]
    P_y, P_x = _embedding_operators(nsamp_x_binned, nsamp_y_binned)

    # right-hand side: b = - P_x^T C^-1 P_y y
    b = -P_x.T(_Cinv_func(Pinv_oof_binned, P_y(tod_binned)))

    # left-hand side operator: x -> P_x^T C^-1 P_x x
    def _lhs(x):
        return P_x.T(_Cinv_func(Pinv_oof_binned, P_x(x)))

    # define the LinearOperator for CG
    A_op = LinearOperator((nsamp_x_binned,nsamp_x_binned), matvec=_lhs)

    # initial guess for the CG solution, x0
    if fknee_hz > 0:
        nsamp_fknee = sampling_rate_hz/(fknee_hz)
        nsamp_avg = max(1, int(nsamp_fknee//2))

        avg_head = np.mean(tod[:nsamp_avg])
        avg_tail = np.mean(tod[-nsamp_avg:])
        x0 = avg_tail + np.arange(nsamp_x_binned)/nsamp_x_binned*(avg_head-avg_tail)
    else:
        x0 = np.zeros(nsamp_x_binned)

    x_sol, info = cg(A_op, b, rtol=1e-10, x0=x0)

    if info != 0:
        raise RuntimeError(f"CG did not converge (info={info})")

    cs = CubicSpline(centers_x, x_sol)

    return cs(np.arange(nsamp_x))
