"""Turn the LTspice .raw files in this folder into csv/ and figures/.
Run:  python make_plots.py   (needs numpy and matplotlib)"""
import csv, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = pathlib.Path(__file__).parent
R1 = 250.0
LOADS = {0: {"iload": 2.6e-6}, 1: {"iload": 650e-6}}  # .step order in t3 and t4
VMIN, VMAX = 1.71, 3.6  # LSM6DSV16X supply range (datasheet Table 4)
TMIN, TMAX = 3.3 * 0.97, 3.3 * 1.03  # tighter reference: Pi converter's ~3 % accuracy (for comparison)
ILOW = 2.6e-6  # power-down current of the IMU (datasheet Table 4)


def band(a):
    a.axhline(VMAX, color="r", ls="--", lw=1)  # IMU max supply
    a.axhspan(TMIN, TMAX, color="g", alpha=0.12)  # 3 % reference band


def load_raw(raw_name, csv_name, cols, params=None):
    """Read an LTspice binary .raw file (float64 x axis, float32 for the rest) and write the chosen columns to csv/."""
    b = (D / f"{raw_name}.raw").read_bytes()
    mark = "Binary:\n".encode("utf-16le")
    i = b.find(mark)
    if i < 0:
        raise SystemExit(f"{raw_name}.raw is not a binary LTspice raw file")
    head = b[:i].decode("utf-16le")
    names = [l.split("\t")[2] for l in head.split("Variables:\n")[1].splitlines() if l.startswith("\t")]
    npts = int(head.split("No. Points:")[1].split()[0])
    dt = np.dtype([("0", "<f8")] + [(str(k), "<f4") for k in range(1, len(names))])
    a = np.frombuffer(b[i + len(mark):], dtype=dt, count=npts)
    x = abs(a["0"])  # LTspice marks some compressed time points with a minus sign
    data = {"step": np.cumsum(np.r_[0, np.diff(x) < 0]), names[0]: x}  # x restarts at each .step
    lower = {n.lower(): str(k) for k, n in enumerate(names)}
    for c in cols:
        data[c] = a[lower[c.lower()]].astype(float)
    with open(D / "csv" / f"{csv_name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(data)
        w.writerows(zip(*data.values()))
    return data, params or {}


def steps(data, params):
    for s in np.unique(data["step"]).astype(int):
        m = data["step"] == s
        yield s, params.get(s, {}), {k: v[m] for k, v in data.items()}


# ---------- T1: DC sweep (load x line x temperature) ----------
d, p = load_raw("t1_dc_sweep", "t1_dc_sweep", ["V(out1)", "V(vg)", "I(Vin1)", "I(R1)"],
                {s: {"vin": (4.75, 5, 5.25)[s % 3], "temp": (-40, 27, 85)[s // 3]} for s in range(9)})
rows = []
fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
fig2, ax2 = plt.subplots(1, 2, figsize=(11, 4))
fig3, ax3 = plt.subplots(figsize=(6, 4))
for s, pr, t in steps(d, p):
    il = t["I_load1"]
    vin, temp = pr["vin"], pr["temp"]
    vo = t["V(out1)"]
    pin = vin * -t["I(Vin1)"]
    pout = vo * il
    pr1 = t["I(R1)"] ** 2 * R1
    pz = t["V(vg)"] * t["I(R1)"]  # zener carries the bias current
    pfet = pin - pout - pr1 - pz  # residual = pass-device loss
    eff = 100 * pout / pin
    k = {-40: 0, 27: 1, 85: 2}[round(temp)]
    ax[k].plot(il * 1e6, vo, label=f"Vin={vin:g} V")
    if vin == 5:
        ax2[0].plot(il * 1e6, eff, label=f"{temp:g} °C")
    if vin == 5 and round(temp) == 27:
        ax3.stackplot(il * 1e6, pout * 1e3, pfet * 1e3, pr1 * 1e3, pz * 1e3,
                      labels=["Pout (load)", "Pass FET", "R1", "Zener"])
        i0 = np.argmin(abs(il - 650e-6))
        loss_650 = dict(pout=pout[i0], pfet=pfet[i0], pr1=pr1[i0], pz=pz[i0], pin=pin[i0])
    for frac in (ILOW, 65e-6, 162.5e-6, 325e-6, 487.5e-6, 650e-6):
        i = np.argmin(abs(il - frac))
        rows.append((vin, temp, il[i] * 1e6, vo[i], eff[i], (pin - pout)[i] * 1e3))
for k, tt in enumerate((-40, 27, 85)):
    ax[k].axhline(VMAX, color="r", ls="--", lw=1, label="3.6 V IMU max")
    ax[k].axhspan(TMIN, TMAX, color="g", alpha=0.12, label="3.3 V ±3 % (reference)")
    ax[k].set(title=f"{tt} °C", xlabel="Load current (uA)")
    ax[k].grid(alpha=0.3)
ax[0].set_ylabel("Vout (V)")
ax[0].legend(fontsize=8)
fig.suptitle("T1: Output voltage vs load, line and temperature")
fig.tight_layout()
fig.savefig(D / "figures" / "figure_1_vout_vs_load.png", dpi=150)
ax2[0].set(title="Efficiency vs load (Vin = 5 V)", xlabel="Load current (uA)", ylabel="Efficiency (%)")
ax2[0].axhline(60, color="r", ls="--", label="60 % target")
ax2[0].legend(fontsize=8)
ax2[0].grid(alpha=0.3)
ax2[1].axis("off")
fig2.tight_layout()
fig2.savefig(D / "figures" / "extra_efficiency_vs_load.png", dpi=150)
ax3.set(title="Power breakdown at Vin = 5 V, 27 °C", xlabel="Load current (uA)", ylabel="Power (mW)")
ax3.legend(loc="upper left", fontsize=8)
fig3.tight_layout()
fig3.savefig(D / "figures" / "figure_2_power_breakdown.png", dpi=150)
with open(D / "csv" / "t1_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Vin_V", "Temp_C", "Iload_uA", "Vout_V", "Eff_pct", "Ploss_mW"])
    w.writerows(rows)
print("T1 loss at 650 uA, 5 V, 27 C (mW):", {k: round(v * 1e3, 3) for k, v in loss_650.items()})
vo_all = np.array([r[3] for r in rows])
print(f"T1 Vout range {vo_all.min():.3f}..{vo_all.max():.3f} V; IMU range {VMIN}..{VMAX}")
bad = [(r[0], r[1], round(r[2], 1), round(r[3], 3)) for r in rows if not VMIN <= r[3] <= VMAX]
print("T1 outside IMU range (Vin, T, Iload uA, Vout):", bad)
tight = [r for r in rows if not TMIN <= r[3] <= TMAX]
print(f"T1 outside the 3 % reference band: {len(tight)} of {len(rows)} sampled points")
print("T1 rows at 2.6 uA:", [(r[0], r[1], round(r[3], 3), round(r[4], 2)) for r in rows if r[2] < 3])
print("T1 rows at 650 uA, 5 V:", [(r[1], round(r[3], 3), round(r[4], 2)) for r in rows if r[0] == 5 and r[2] > 640])
print("T1 eff max %.2f %%" % max(r[4] for r in rows))


def settle(t, v, t0, tol):
    """First time after t0 from which v stays within tol of its final value."""
    m = t >= t0
    tt, vv = t[m], v[m]
    out = abs(vv - vv[-1]) > tol
    return (tt[np.where(out)[0][-1]] - t0) if out.any() else 0.0


# ---------- T2: load step ----------
d, _ = load_raw("t2_load_step", "t2_load_step", ["V(out1)", "V(vg)", "I(Vin1)", "I(I_load1)"])
t, vo, il = d["time"], d["V(out1)"], d["I(I_load1)"]
fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
ax[0].plot(t, il * 1e6)
ax[0].set_ylabel("Iload (uA)")
ax[1].plot(t, vo)
band(ax[1])
ax[1].set(ylabel="Vout (V)", xlabel="Time (s)")
for a in ax:
    a.grid(alpha=0.3)
fig.suptitle("T2: Load step 650 uA → 2.6 uA (power-down) → 650 uA (Vin = 5 V)")
fig.tight_layout()
fig.savefig(D / "figures" / "figure_3_load_step.png", dpi=150)
T_UN, T_RE = 5e-3, 2.005  # unload (650 -> 2.6 uA) and reload (2.6 -> 650 uA) times
m0 = (t > T_UN - 1e-3) & (t < T_UN)
m1 = (t > T_UN) & (t < T_RE)
m2 = t > T_RE
print(f"T2 Vout before {vo[m0][-1]:.4f}; unload: peak {vo[m1].max():.4f}, end {vo[m1][-1]:.4f}, "
      f"settle(1 mV) {settle(t[m1], vo[m1], T_UN, 1e-3)*1e3:.1f} ms; "
      f"reload: min {vo[m2].min():.4f}, final {vo[-1]:.4f}, settle(1 mV) {settle(t[m2], vo[m2], T_RE, 1e-3)*1e3:.1f} ms")
print(f"T2 immediate jump at unload: {vo[(t>T_UN)&(t<T_UN+0.1e-3)].max()-vo[m0][-1]:.4f} V")

# ---------- T3: line step ----------
d, p = load_raw("t3_line_step", "t3_line_step", ["V(in1)", "V(out1)", "I(Vin1)"], LOADS)
fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
for s, pr, tt_ in steps(d, p):
    lab = f"Iload={pr['iload']*1e6:g} uA"
    ax[0].plot(tt_["time"], tt_["V(in1)"], label=lab)
    ax[1].plot(tt_["time"], tt_["V(out1)"], label=lab)
    vo = tt_["V(out1)"]
    t = tt_["time"]
    print(f"T3 {lab}: Vout 4.75V={vo[(t>2.0)&(t<2.005)][-1]:.4f}  5.25V={vo[(t>4.0)&(t<4.005)][-1]:.4f}"
          f"  5V={vo[(t>3e-3)&(t<5e-3)][-1]:.4f}  pk-pk={vo.max()-vo.min():.4f}")
ax[0].set_ylabel("Vin (V)")
band(ax[1])
ax[1].set(ylabel="Vout (V)", xlabel="Time (s)")
ax[1].legend(fontsize=8)
for a in ax:
    a.grid(alpha=0.3)
fig.suptitle("T3: Line step 5 V → 4.75 V → 5.25 V → 5 V")
fig.tight_layout()
fig.savefig(D / "figures" / "figure_A1_line_step.png", dpi=150)

# ---------- T4: startup ----------
d, p = load_raw("t4_startup", "t4_startup", ["V(in1)", "V(out1)", "V(vg)", "I(Vin1)"], LOADS)
fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
for s, pr, tt_ in steps(d, p):
    lab = f"Iload={pr['iload']*1e6:g} uA"
    t = tt_["time"] * 1e3
    ax[0].plot(t, tt_["V(in1)"], label=lab)
    ax[1].plot(t, tt_["V(out1)"], label=lab)
    ax[2].plot(t, -tt_["I(Vin1)"] * 1e3, label=lab)
    vo = tt_["V(out1)"]
    print(f"T4 {lab}: Vout final {vo[-1]:.4f}, max {vo.max():.4f} (overshoot {vo.max()-vo[-1]:+.4f} V), "
          f"min {vo.min():.4f}, peak Iin {(-tt_['I(Vin1)']).max()*1e3:.2f} mA")
ax[0].set_ylabel("Vin (V)")
ax[1].set_ylabel("Vout (V)")
ax[2].set(ylabel="Input current (mA)", xlabel="Time (ms)")
ax[1].legend(fontsize=8)
for a in ax:
    a.grid(alpha=0.3)
fig.suptitle("T4: Startup, 1 ms input ramp")
fig.tight_layout()
fig.savefig(D / "figures" / "figure_A2_startup.png", dpi=150)

# ---------- Mode switching (from linear_regulator_modes.asc) ----------
d, _ = load_raw("linear_regulator_modes", "modes", ["V(out1)", "I(I_load1)", "I(Vin1)"])
t = d["time"]
fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
ax[0].plot(t, d["I(I_load1)"] * 1e6)
ax[0].set_ylabel("Iload (uA)")
ax[1].plot(t, d["V(out1)"])
band(ax[1])
ax[1].set(ylabel="Vout (V)", xlabel="Time (s)")
for a in ax:
    a.grid(alpha=0.3)
fig.suptitle("Mode switching: 650 → 190 → 100 → 20 → 650 uA")
fig.tight_layout()
fig.savefig(D / "figures" / "figure_A3_modes.png", dpi=150)
