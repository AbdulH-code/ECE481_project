# Linear regulator simulations (5 V to 3.3 V, LSM6DSV16X IMU)

## What you need
- LTspice (we used version 26)
- Python 3 with numpy and matplotlib, only for the plots: `pip install numpy matplotlib`

Keep all the files in this folder together. `AO3400.asy` and `fets.lib` are the MOSFET model.

## Run a simulation
1. Open `linear_regulator_modes.asc` in LTspice and click Run.
2. Click the OUT1 wire to plot the output voltage.
3. Press Ctrl+L to open the log. At 650 uA it should show `vout_hp` = 3.273 V and `eff_hp` = 13.85 %.

The other files run the same way:

| File | Test | Report |
|---|---|---|
| `linear_regulator_modes.asc` | IMU modes: 650, 190, 100, 20 uA | Table 1, Figure A3 |
| `linear_regulator_steady_state.asc` | Full load, 650 uA | Section 3 schematic |
| `linear_regulator_temp.asc` | Full load, -20 to 150 C | not used |
| `t1_dc_sweep.cir` | Load, input voltage and temperature sweep | Table 1 (power-down), Figures 1 and 2 |
| `t2_load_step.cir` | 650 uA to 2.6 uA and back | Figure 3 |
| `t3_line_step.cir` | Input 5, 4.75, 5.25, 5 V | Figure A1 |
| `t4_startup.cir` | Input ramps from 0 to 5 V in 1 ms | Figure A2 |

The load currents come from Table 4 of the LSM6DSV16X datasheet.

## Remake the CSV files and plots
Each run saves a `.raw` file in this folder. **Our `.raw` files are already included in this repo, so this works right away:**

    python make_plots.py

It writes the data to `csv/` and the plots to `figures/`.

## CSV columns
- All data is simulated. Nothing was measured on hardware.
- `time` is in seconds, `V(...)` in volts, `I(...)` and `I_load1` in amps. `t1_summary.csv` has units in its column names.
- `I(Vin1)` is negative because LTspice counts current into the source.
- `step` in `t1`: 0-2 are -40 C, 3-5 are 27 C, 6-8 are 85 C. Each group is 4.75, 5, 5.25 V.
- `step` in `t3` and `t4`: 0 is 2.6 uA, 1 is 650 uA.
