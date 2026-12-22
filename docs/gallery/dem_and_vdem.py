import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from eclipse import read_atmosphere
from eclipse.synthesis import build_em_tv, compute_dem, line_of_sight_velocity

# The core of the active region, 20 Mm across.
atmosphere = read_atmosphere("muram_ar_1160000.h5").cropped(
    x=(-10, 10) * u.Mm, y=(-10, 10) * u.Mm)

# The electron density, from the mass for each free electron in the simulation, 1.19 u.
n_e = atmosphere.electron_density_from(1.19).to_value(u.cm**-3).astype(float)
dz = atmosphere.cell_thickness("z").to_value(u.cm)
velocity = line_of_sight_velocity(atmosphere.velocity("z").to_value(u.cm / u.s), "z")
logT = np.log10(atmosphere.temperature.to_value(u.K))

# The centres of the temperature and velocity bins.
logT_bins = np.arange(4.0, 7.51, 0.05)
velocity_bins = (np.arange(-150, 151, 5) * u.km / u.s).to_value(u.cm / u.s)

# The DEM in cm^-5 per unit log10(T), as [y, x, log T].
dem, mean_n_e = compute_dem(logT, np.log10(n_e), dz, logT_bins, "z")
# The emission measure in each bin in cm^-5, as [y, x, log T, velocity].
vdem = build_em_tv(logT, velocity, logT_bins, velocity_bins, n_e**2 * dz[:, None, None], "z")

# The mean over the pixels, with the DEM per kelvin.
dem_per_K = dem.mean(axis=(0, 1)) / (10**logT_bins * np.log(10))
mean_vdem = vdem.mean(axis=(0, 1))

fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
axes[0].step(logT_bins, dem_per_K, where="mid")
axes[0].set_yscale("log")
axes[0].set_xlabel("log10(T / K)")
axes[0].set_ylabel("DEM [cm^-5 K^-1]")
axes[0].set_title("DEM")
image = axes[1].pcolormesh(logT_bins, velocity_bins / 1e5, mean_vdem.T,
                           norm=LogNorm(mean_vdem.max() / 1e6, mean_vdem.max()))
axes[1].set_xlabel("log10(T / K)")
axes[1].set_ylabel("Velocity [km/s]")
axes[1].set_title("VDEM")
fig.colorbar(image, ax=axes[1], label="Emission measure [cm^-5]")
plt.show()
