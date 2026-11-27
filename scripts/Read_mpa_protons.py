from datetime import datetime, timedelta, timezone
from pprint import pprint

import numpy as np
from matplotlib import pyplot as plt

import el_paso as ep
from el_paso.dataset import DataSet, GFZDataSet, PRBEMDataSet
from el_paso.dataset.interp_functions import TargetType
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import Normalize,LogNorm

ep.setup_logging()
saving_strategy = ep.saving_strategies.MonthlyRBStrategy(
    base_data_path="/home/xlyu/LANL_Geotail/Processed_data",
    mission="LANL_GeoGrid",
    satellite="geogrid_020",
    instrument="mpa-ions",
    mag_field="T89",
    data_standard=ep.data_standards.GFZStandard(),
)
start_time = datetime(2013, 3, 16, tzinfo=timezone.utc)
end_time = datetime(2013, 3, 17, 23, 59, 59, tzinfo=timezone.utc)
gfz_data_set = GFZDataSet(saving_strategy, start_time, end_time)
print(gfz_data_set.possible_variables)
# 1. Convert time from MATLAB datenum
# ------------------------------------------
time_matlab = np.asarray(gfz_data_set.time).ravel()

time_dt = np.array([
    datetime.fromordinal(int(t))
    + timedelta(days=float(t) % 1)
    - timedelta(days=366)
    for t in time_matlab
])
# ------------------------------------------
# 2. Get variables
# ------------------------------------------
FPDO = np.asarray(gfz_data_set.FIDU_SA)#/1e3
Lstar = np.asarray(gfz_data_set.Lstar)
Energy = np.asarray(gfz_data_set.energy_FIDU)
Lstar90 = np.squeeze(Lstar[:, 17])

print("FPDO shape   :", FPDO.shape)
print("Energy shape :", Energy.shape)
print("Lstar shape  :", Lstar90.shape)
print("Time shape   :", time_dt.shape)

# ------------------------------------------
# 3. Prepare energy axis
# ------------------------------------------
# If Energy is time-dependent but identical at every time,
# use the first time step.
if Energy.ndim == 2:
    energy_plot = Energy[0, :]
else:
    energy_plot = Energy.squeeze()

# FPDO should ideally be (time, energy)
# If it is (energy, time), transpose it.
if FPDO.shape[0] != len(time_dt) and FPDO.shape[1] == len(time_dt):
    FPDO = FPDO.T

# Mask invalid/non-positive values for LogNorm
FPDO_plot = np.ma.masked_invalid(FPDO)
FPDO_plot = np.ma.masked_less_equal(FPDO_plot, 0)

# ------------------------------------------
# 4. Color normalization
# ------------------------------------------
valid_flux = FPDO_plot.compressed()

vmin = 1e4#np.nanpercentile(valid_flux, 2)
vmax = 5e8 # np.nanpercentile(valid_flux, 98)

norm = LogNorm(vmin=vmin, vmax=vmax)

# ------------------------------------------
# 5. Plot
# ------------------------------------------
fig = plt.figure(figsize=(12, 7))

gs = fig.add_gridspec(
    2,
    2,
    width_ratios=[1, 0.025],
    height_ratios=[2, 1],
    hspace=0.08,
    wspace=0.05,
)

# Main panels
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)

# Dedicated colorbar axis
cax = fig.add_subplot(gs[0, 1])

# ------------------------------------------
# Top: FPDU spectrogram
# ------------------------------------------
pcm = ax1.pcolormesh(
    time_dt,
    energy_plot,
    FPDO_plot.T,
    shading="auto",
    cmap="turbo",
    norm=norm,
)

ax1.set_yscale("log")
ax1.set_ylabel("Energy [MeV]")
ax1.set_title("LANL GeoGrid020 MPA ion Flux")

cbar = fig.colorbar(
    pcm,
    cax=cax,
)

cbar.set_label(
    r"FIDU$_{SA}$"
)

# Don't show x tick labels on top panel
ax1.tick_params(
    axis="x",
    labelbottom=False,
)

# ------------------------------------------
# Bottom: L*
# ------------------------------------------
ax2.plot(
    time_dt,
    Lstar90,
    lw=1.2,
)

ax2.set_ylabel(r"$L^*$")
ax2.set_xlabel("Time (UTC)")
ax2.grid(alpha=0.3)

# ------------------------------------------
# Time axis
# ------------------------------------------
ax2.xaxis.set_major_locator(
    mdates.HourLocator(interval=6)
)

ax2.xaxis.set_major_formatter(
    mdates.DateFormatter("%m-%d\n%H:%M")
)

ax2.xaxis.set_minor_locator(
    mdates.HourLocator(interval=1)
)

ax2.set_xlim(
    time_dt[0],
    time_dt[-1],
)

plt.savefig(
    "LANL_GeoGrid020_mpa_ions.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()
