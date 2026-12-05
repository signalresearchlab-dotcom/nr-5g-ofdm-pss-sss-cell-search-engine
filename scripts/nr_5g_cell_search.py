#!/usr/bin/env python3
"""
Signal Research Lab — 3GPP 5G NR (FR1) Blind OFDM Cell Search & Synchronization Engine
Implements 3GPP TS 38.211 PSS (N_ID_2) & SSS (N_ID_1) m-sequences, Cyclic-Prefix
Timing/CFO Estimation, and Physical Cell ID (PCI 0..1007) Detection at 30.72 MSPS.
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def generate_pss_sequence(nid2: int) -> np.ndarray:
    """3GPP TS 38.211 Section 7.4.2.2.1 Primary Synchronization Signal (length 127)."""
    x = np.zeros(127, dtype=int)
    x[:7] = [0, 1, 1, 0, 1, 1, 1]
    for i in range(120):
        x[i + 7] = (x[i + 4] + x[i]) % 2
    m = (np.arange(127) + 43 * nid2) % 127
    return (1.0 - 2.0 * x[m]).astype(np.float64)

def generate_sss_sequence(nid1: int, nid2: int) -> np.ndarray:
    """3GPP TS 38.211 Section 7.4.2.3.1 Secondary Synchronization Signal (length 127)."""
    x0 = np.zeros(127, dtype=int)
    x1 = np.zeros(127, dtype=int)
    x0[:7] = [1, 0, 0, 0, 0, 0, 0]
    x1[:7] = [1, 0, 0, 0, 0, 0, 0]
    for i in range(120):
        x0[i + 7] = (x0[i + 4] + x0[i]) % 2
        x1[i + 7] = (x1[i + 1] + x1[i]) % 2
    d0 = 1.0 - 2.0 * x0
    d1 = 1.0 - 2.0 * x1

    m0 = 15 * (nid1 // 112) + 5 * nid2
    m1 = nid1 % 112
    n = np.arange(127)
    return (d0[(n + m0) % 127] * d1[(n + m1) % 127]).astype(np.float64)

def map_ssb_symbol(seq_127: np.ndarray, nfft: int = 1024, cp_len: int = 72) -> np.ndarray:
    """Map 127-subcarrier SS/PBCH sequence onto centered 1024-FFT OFDM symbol with Cyclic Prefix."""
    grid = np.zeros(nfft, dtype=np.complex128)
    # Center around DC (k = -63..+63 excluding DC=0)
    neg_bins = np.arange(nfft - 63, nfft)
    pos_bins = np.arange(1, 65)
    bins = np.concatenate([neg_bins, pos_bins])
    grid[bins] = seq_127
    td = np.fft.ifft(grid) * math.sqrt(nfft)
    return np.concatenate([td[-cp_len:], td])

def run_5g_nr_cell_search() -> dict:
    fs = 30.72e6        # 30.72 MSPS (30 kHz SCS x 1024 FFT)
    nfft = 1024
    cp_len = 72
    sym_len = nfft + cp_len  # 1096 samples per OFDM symbol
    n_syms = 14              # 1 slot (0.5 ms at 30 kHz SCS)
    n_smp = sym_len * n_syms
    rng = np.random.default_rng(2026)

    # True Cell Parameters: PCI = 428 -> N_ID_1 = 142, N_ID_2 = 2
    true_nid1 = 142
    true_nid2 = 2
    true_pci = 3 * true_nid1 + true_nid2
    true_cfo_hz = 4120.0
    true_offset = 184

    # 1. Build 5G NR Slot with SS/PBCH Block (PSS at Sym 2, SSS at Sym 4) + QPSK PDSCH Traffic
    tx = np.zeros(n_smp, dtype=np.complex128)
    for s in range(n_syms):
        grid = np.zeros(nfft, dtype=np.complex128)
        # Background QPSK traffic on outer resource blocks
        active = np.concatenate([np.arange(65, 320), np.arange(nfft - 320, nfft - 64)])
        grid[active] = (rng.choice([-1, 1], size=len(active)) + 1j * rng.choice([-1, 1], size=len(active))) / math.sqrt(2.0) * 0.45
        td = np.fft.ifft(grid) * math.sqrt(nfft)
        sym_td = np.concatenate([td[-cp_len:], td])

        if s == 2:
            sym_td += 1.35 * map_ssb_symbol(generate_pss_sequence(true_nid2), nfft, cp_len)
        elif s == 4:
            sym_td += 1.35 * map_ssb_symbol(generate_sss_sequence(true_nid1, true_nid2), nfft, cp_len)

        tx[s * sym_len : (s + 1) * sym_len] = sym_td

    # Apply unknown timing delay, 3-tap multipath channel, +4120 Hz CFO, and AWGN (+12 dB SNR)
    ch = np.array([1.0 + 0.0j, 0.28 * np.exp(-1j * 0.8), 0.12 * np.exp(1j * 1.4)])
    rx = np.convolve(np.roll(tx, true_offset), ch, mode="same")
    t = np.arange(n_smp) / fs
    rx = rx * np.exp(1j * 2.0 * np.pi * true_cfo_hz * t)
    sig_pwr = float(np.mean(np.abs(rx) ** 2))
    noise_sigma = math.sqrt(sig_pwr / (10.0 ** (12.0 / 10.0)) / 2.0)
    rx += noise_sigma * (rng.standard_normal(n_smp) + 1j * rng.standard_normal(n_smp))

    # 2. Blind Cyclic Prefix (CP) Autocorrelation for OFDM Symbol Timing & Fractional CFO
    cp_metric = np.zeros(sym_len, dtype=float)
    cp_phase = np.zeros(sym_len, dtype=np.complex128)
    for d in range(sym_len):
        acc = 0j
        for s in range(n_syms - 1):
            idx0 = d + s * sym_len
            if idx0 + nfft + cp_len < n_smp:
                seg_a = rx[idx0 : idx0 + cp_len]
                seg_b = rx[idx0 + nfft : idx0 + nfft + cp_len]
                acc += np.vdot(seg_a, seg_b)
        cp_metric[d] = abs(acc)
        cp_phase[d] = acc

    est_sym_start = int(np.argmax(cp_metric))
    # Fractional CFO from CP correlation phase angle: angle = 2*pi*df*NFFT/fs
    est_cfo_hz = float(np.angle(cp_phase[est_sym_start]) * fs / (2.0 * np.pi * nfft))
    rx_cfo_clean = rx * np.exp(-1j * 2.0 * np.pi * est_cfo_hz * t)

    # 3. Blind 3-Hypothesis PSS Detection (N_ID_2 in {0, 1, 2}) across candidate OFDM symbols
    pss_scores = np.zeros(3, dtype=float)
    best_pss_sym = 0
    best_nid2 = 0
    best_peak = -1.0

    neg_bins = np.arange(nfft - 63, nfft)
    pos_bins = np.arange(1, 65)
    ssb_bins = np.concatenate([neg_bins, pos_bins])

    for s in range(n_syms - 1):
        idx = est_sym_start + s * sym_len + cp_len
        if idx + nfft > n_smp:
            continue
        fd_sym = np.fft.fft(rx_cfo_clean[idx : idx + nfft]) / math.sqrt(nfft)
        rx_ssb = fd_sym[ssb_bins]
        for nid2 in range(3):
            ref_pss = generate_pss_sequence(nid2)
            score = abs(np.vdot(ref_pss, rx_ssb)) ** 2
            if score > best_peak:
                best_peak = score
                best_nid2 = nid2
                best_pss_sym = s
                for k in range(3):
                    pss_scores[k] = abs(np.vdot(generate_pss_sequence(k), rx_ssb)) ** 2

    # 4. Blind 336-Hypothesis SSS Detection (N_ID_1 in 0..335) at PSS + 2 OFDM symbols
    sss_sym = best_pss_sym + 2
    idx_sss = est_sym_start + sss_sym * sym_len + cp_len
    fd_sss = np.fft.fft(rx_cfo_clean[idx_sss : idx_sss + nfft]) / math.sqrt(nfft)
    rx_sss = fd_sss[ssb_bins]

    # Channel equalization using detected PSS reference (2 symbols earlier)
    idx_pss = est_sym_start + best_pss_sym * sym_len + cp_len
    fd_pss = np.fft.fft(rx_cfo_clean[idx_pss : idx_pss + nfft]) / math.sqrt(nfft)
    h_est = fd_pss[ssb_bins] * generate_pss_sequence(best_nid2)
    rx_sss_eq = rx_sss / (h_est + 1e-12)

    sss_scores = np.zeros(336, dtype=float)
    for nid1 in range(336):
        ref_sss = generate_sss_sequence(nid1, best_nid2)
        sss_scores[nid1] = float(np.real(np.vdot(ref_sss, rx_sss_eq))) ** 2

    best_nid1 = int(np.argmax(sss_scores))
    detected_pci = 3 * best_nid1 + best_nid2

    # Generate 4-Panel 5G NR Physical-Layer Cell Search Dashboard
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(14.5, 9.5), facecolor="#0b1320")
    for ax in axs.flat:
        ax.set_facecolor("#111c2e")
        ax.tick_params(colors="#94a3b8")
        ax.grid(True, linestyle="--", alpha=0.25, color="#64748b")

    # Panel 1: Cyclic Prefix Autocorrelation Timing Lock
    axs[0, 0].plot(np.arange(sym_len), cp_metric / np.max(cp_metric), color="#38bdf8", lw=1.4)
    axs[0, 0].axvline(est_sym_start, color="#f43f5e", linestyle="--", lw=1.2, label=f"Detected Symbol Boundary (Sample {est_sym_start})")
    axs[0, 0].set_title(f"1. Blind Cyclic Prefix (CP) Timing & CFO Lock (Est CFO: {est_cfo_hz:.1f} Hz vs {true_cfo_hz:.1f} Hz)", color="white", fontsize=10.2)
    axs[0, 0].set_xlabel("Sample Offset Within 1096-Sample OFDM Symbol", color="#94a3b8")
    axs[0, 0].set_ylabel("Normalized CP Correlation", color="#94a3b8")
    axs[0, 0].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)

    # Panel 2: 3-Hypothesis PSS Sector ID (N_ID_2) Correlation
    colors_pss = ["#10b981" if i == best_nid2 else "#475569" for i in range(3)]
    axs[0, 1].bar(["N_ID^(2) = 0", "N_ID^(2) = 1", "N_ID^(2) = 2"], pss_scores / np.max(pss_scores), color=colors_pss, width=0.45)
    axs[0, 1].set_title(f"2. 3GPP TS 38.211 PSS Sector Correlation (Locked N_ID^(2) = {best_nid2})", color="white", fontsize=10.5)
    axs[0, 1].set_ylabel("Normalized PSS Correlation Energy", color="#94a3b8")

    # Panel 3: 336-Hypothesis SSS Cell Group ID (N_ID_1) Search
    axs[1, 0].plot(np.arange(336), sss_scores / np.max(sss_scores), color="#a855f7", lw=1.2)
    axs[1, 0].scatter([best_nid1], [1.0], color="#10b981", s=80, zorder=5, label=f"Locked N_ID^(1) = {best_nid1} → PCI = {detected_pci}")
    axs[1, 0].set_title(f"3. 336-Hypothesis SSS M-Sequence Search (PCI = 3×{best_nid1} + {best_nid2} = {detected_pci})", color="white", fontsize=10.5)
    axs[1, 0].set_xlabel("Cell Identity Group N_ID^(1) (0 – 335)", color="#94a3b8")
    axs[1, 0].set_ylabel("Normalized Equalized SSS Score", color="#94a3b8")
    axs[1, 0].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)

    # Panel 4: Equalized SSS BPSK Constellation After Channel & CFO Compensation
    axs[1, 1].scatter(np.real(rx_sss_eq), np.imag(rx_sss_eq), color="#38bdf8", s=24, alpha=0.85, label="Equalized 127-Subcarrier SSS Symbols")
    axs[1, 1].axvline(0, color="#64748b", lw=0.8)
    axs[1, 1].axhline(0, color="#64748b", lw=0.8)
    axs[1, 1].set_title("4. Channel-Equalized 5G NR SSS Constellation (127 Subcarriers)", color="white", fontsize=10.5)
    axs[1, 1].set_xlabel("In-Phase (I)", color="#94a3b8")
    axs[1, 1].set_ylabel("Quadrature (Q)", color="#94a3b8")
    axs[1, 1].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)

    fig.suptitle("Signal Research Lab — 3GPP 5G NR (FR1) Blind OFDM Cell Search, CFO Sync & PCI Forensics", color="white", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_png = out_dir / "nr_5g_cell_search_dashboard.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    report = {
        "standard": "3GPP TS 38.211 5G NR FR1 (30 kHz SCS, 1024-FFT)",
        "sample_rate_hz": fs,
        "true_symbol_offset": true_offset,
        "detected_symbol_offset": est_sym_start,
        "timing_error_samples": abs(est_sym_start - true_offset),
        "true_cfo_hz": true_cfo_hz,
        "estimated_cfo_hz": round(est_cfo_hz, 2),
        "cfo_error_hz": round(abs(est_cfo_hz - true_cfo_hz), 2),
        "true_pci": true_pci,
        "detected_pci": detected_pci,
        "pci_lock_verified": (detected_pci == true_pci),
    }
    (out_dir / "nr_5g_cell_search_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    print(json.dumps(run_5g_nr_cell_search(), indent=2))
