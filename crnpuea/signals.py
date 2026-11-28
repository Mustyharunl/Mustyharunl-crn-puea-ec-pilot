"""Python port of the thesis data generator (Objective 2 'sequence' dataset) and feature extractor.

Parameters follow the MATLAB script: fs=10 MHz, fc=1 MHz, 10 samples/symbol, 10 symbols/block,
32 blocks/signal (3200 samples), Rayleigh fading with 100 Hz Doppler normalised to unit mean power,
AWGN with noise_std = sqrt(1/(2*snr_lin)), nine features per 100-sample block.

fsk_mode:
  'matlab'    : replicates comm.FSKModulator('ModulationOrder',8,'FrequencySeparation',25e3,'SamplesPerSymbol',10)
                with the default SymbolRate (100 in the thesis author's MATLAB, so the modulator sample rate is
                1 kHz). All eight tones (+-12.5, 37.5, 62.5, 87.5 kHz) then advance the phase by pi (mod 2*pi)
                per sample, so every symbol maps to the SAME aliased tone: the output is an alternating +1/-1
                sequence that carries no symbol information. (Confirmed on the author's machine: std = 1.0002
                for 3200 samples, SymbolRate = 100, |s| = 1.)
  'corrected' : proper CPFSK, symbol rate fs/sps, tones at +-12.5/37.5/62.5/87.5 kHz.
"""
import numpy as np

FS, FC, SPS = 10e6, 1e6, 10
SYMS_PER_BLOCK, SEQ_LEN = 10, 32
NUM_SYMBOLS = SYMS_PER_BLOCK * SEQ_LEN
SIG_LEN = NUM_SYMBOLS * SPS
BLOCK_LEN = SYMS_PER_BLOCK * SPS
FD = 100.0
N_ALPHA, ALPHA_LIMIT, N_LAGS = 50, FS / 10, 6
SNR_DB = (-10, -5, 0, 5, 10)
KNOWN_CLASSES = ["KnownPUEA", "Noise", "PU"]          # same alphabetical order as MATLAB categories
UNKNOWN_INDEX = 3
FEATURE_NAMES = ["Mean", "Variance", "Skewness", "Kurtosis", "PeakPower",
                 "FreqCentroid", "FreqSpread", "CyclicStrength", "AlphaPeak"]


def _fsk8(syms, fsk_mode):
    f_sym = (2 * syms - 7) * 12.5e3                       # tone for each symbol
    f = np.repeat(f_sym, SPS)
    sample_rate = SPS * 100.0 if fsk_mode == "matlab" else FS
    step = np.mod(2 * np.pi * f / sample_rate, 2 * np.pi)  # per-sample phase increment, reduced mod 2*pi
    return np.exp(1j * np.cumsum(step))


def baseband(kind, rng, fsk_mode="matlab"):
    if kind == "PU":                                      # OOK
        return np.repeat(rng.integers(0, 2, NUM_SYMBOLS), SPS).astype(complex)
    if kind == "KnownPUEA":                               # 8-FSK
        return _fsk8(rng.integers(0, 8, NUM_SYMBOLS), fsk_mode)
    if kind == "UnknownPUEA":                             # 16-QAM, unit average power
        i = 2 * rng.integers(0, 4, NUM_SYMBOLS) - 3
        q = 2 * rng.integers(0, 4, NUM_SYMBOLS) - 3
        return np.repeat((i + 1j * q) / np.sqrt(10), SPS)
    if kind == "PseudoUnknown8PSK":                       # design-phase pseudo-unknown family
        return np.repeat(np.exp(2j * np.pi * rng.integers(0, 8, NUM_SYMBOLS) / 8), SPS)
    if kind == "Noise":
        return np.zeros(SIG_LEN, dtype=complex)
    raise ValueError(kind)


def rayleigh_flat(rng, n_osc=32, n_knots=33):
    """Flat Rayleigh fading (sum of sinusoids, Doppler FD). Evaluated at n_knots time points and
    linearly interpolated: with FD=100 Hz the gain changes by < 0.2 rad over one 320 us signal."""
    t_k = np.linspace(0, SIG_LEN / FS, n_knots)
    theta = rng.uniform(0, 2 * np.pi, n_osc)
    phi = rng.uniform(0, 2 * np.pi, n_osc)
    h_k = np.exp(1j * (2 * np.pi * FD * np.outer(t_k, np.cos(theta)) + phi)).sum(axis=1) / np.sqrt(n_osc)
    t = np.arange(SIG_LEN) / FS
    return np.interp(t, t_k, h_k.real) + 1j * np.interp(t, t_k, h_k.imag)


_T = np.arange(BLOCK_LEN) / FS
_ALPHA = np.linspace(-ALPHA_LIMIT, ALPHA_LIMIT, N_ALPHA)
_EXP = np.exp(-1j * 2 * np.pi * np.outer(_T, _ALPHA))     # (L, N_ALPHA)
_FREQS = np.linspace(-FS / 2, FS / 2, BLOCK_LEN)


def block_features(rb):
    """rb: (B, 100) complex -> (B, 9) features, matching obj1_extract_features."""
    mag = np.abs(rb)
    f1 = mag.mean(1)
    f2 = mag.var(1, ddof=1)
    c = mag - f1[:, None]
    m2, m3, m4 = (c ** 2).mean(1), (c ** 3).mean(1), (c ** 4).mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f3, f4 = m3 / m2 ** 1.5, m4 / m2 ** 2
    X = np.abs(np.fft.fftshift(np.fft.fft(rb, axis=1), axes=1))
    X2 = X ** 2
    sx = X2.sum(1)
    f5 = X.max(1)
    f6 = (_FREQS * X2).sum(1) / sx
    f7 = np.sqrt(np.abs((((_FREQS - f6[:, None]) ** 2) * X2).sum(1) / sx))
    caf = np.zeros((len(rb), N_ALPHA))
    for tau in range(N_LAGS):
        lag = np.zeros_like(rb)
        lag[:, tau:] = rb[:, : BLOCK_LEN - tau]
        caf += np.abs((rb * np.conj(lag)) @ _EXP)
    caf /= BLOCK_LEN
    idx = caf.argmax(1)
    f8, f9 = caf[np.arange(len(rb)), idx], _ALPHA[idx]
    return np.column_stack([f1, f2, f3, f4, f5, f6, f7, f8, f9])


def make_signal_features(kind, snr_db, rng, fsk_mode="matlab"):
    s = baseband(kind, rng, fsk_mode)
    if kind != "Noise":
        s = s * np.exp(2j * np.pi * FC * np.arange(SIG_LEN) / FS)
        s = s * rayleigh_flat(rng)
        s = s / np.sqrt(np.mean(np.abs(s) ** 2))
    noise_std = np.sqrt(1 / (2 * 10 ** (snr_db / 10)))
    r = s + noise_std * (rng.standard_normal(SIG_LEN) + 1j * rng.standard_normal(SIG_LEN))
    return block_features(r.reshape(SEQ_LEN, BLOCK_LEN)).T      # (9, 32)


def make_dataset(n_per_class=1000, seed=42, fsk_mode="matlab", pseudo_per_snr=400, verbose=True):
    rng = np.random.default_rng(seed)
    known_X, known_y, known_snr, unk_X, unk_snr, ps_X, ps_snr = [], [], [], [], [], [], []
    for snr in SNR_DB:
        for i in range(n_per_class):
            for kind in ("PU", "KnownPUEA", "UnknownPUEA", "Noise"):
                f = make_signal_features(kind, snr, rng, fsk_mode)
                if kind == "UnknownPUEA":
                    unk_X.append(f); unk_snr.append(snr)
                else:
                    known_X.append(f); known_y.append(KNOWN_CLASSES.index(kind)); known_snr.append(snr)
        for i in range(pseudo_per_snr):
            ps_X.append(make_signal_features("PseudoUnknown8PSK", snr, rng, fsk_mode)); ps_snr.append(snr)
        if verbose:
            print(f"  generated SNR {snr:+d} dB", flush=True)
    Xk, yk, sk = np.array(known_X, np.float32), np.array(known_y), np.array(known_snr)
    perm = rng.permutation(len(Xk))
    n_tr, n_va = int(len(Xk) * 0.70), int(len(Xk) * 0.15)
    tr, va, te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
    mu = Xk[tr].transpose(1, 0, 2).reshape(9, -1).mean(1)
    sd = Xk[tr].transpose(1, 0, 2).reshape(9, -1).std(1, ddof=1) + 1e-9
    nm = lambda X: ((X - mu[None, :, None]) / sd[None, :, None]).astype(np.float32)
    Xu, Xp = np.array(unk_X, np.float32), np.array(ps_X, np.float32)
    return dict(
        Xtr=nm(Xk[tr]), ytr=yk[tr], snr_tr=sk[tr],
        Xva=nm(Xk[va]), yva=yk[va], snr_va=sk[va],
        Xte=nm(np.concatenate([Xk[te], Xu])),
        yte=np.concatenate([yk[te], np.full(len(Xu), UNKNOWN_INDEX)]),
        snr_te=np.concatenate([sk[te], np.array(unk_snr)]),
        Xps=nm(Xp), snr_ps=np.array(ps_snr), mu=mu, sd=sd, fsk_mode=fsk_mode)
