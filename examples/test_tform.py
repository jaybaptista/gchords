# %%
import numpy as np
import matplotlib.pyplot as plt
# from gchords.mah import cosmo
from colossus.cosmology import cosmology

from gchords.sampler import ValcinAgeModel

cosmo = cosmology.setCosmology('planck18') 
relative = True
# %%

model_ref = ValcinAgeModel(t_max=13.8)
t_grid = np.linspace(0, 12, 1000)

sigma, mu = model_ref._sigma, model_ref._mu

# delta_t = np.array([-0.2, -0.1, -0.03, 0, 0.03, 0.1, 0.2])
delta_t = np.array([-0.03, 0, 0.03])

z_scores = (mu + delta_t) / sigma

cmap = plt.get_cmap("Spectral")
colors = [cmap(v) for v in np.linspace(0, 1, len(delta_t))]

fig, ax = plt.subplots(dpi=300, figsize=(4,4))
for i, dt in enumerate(delta_t):
    model_2 = ValcinAgeModel(t_max=13.8 + dt)
    if relative:
        ax.plot(t_grid, (model_ref.cdf(t_grid) - model_2.cdf(t_grid)) / model_ref.cdf(t_grid), color=colors[i], label=fr'$\Delta t = {dt}$')  # label=fr'$z = {z_scores[i]:.1f}$')
    else:
        ax.plot(t_grid, model_ref.cdf(t_grid) - model_2.cdf(t_grid), color=colors[i], label=fr'$\Delta t = {dt}$')  # label=fr'$z = {z_scores[i]:.1f}$')

ax.set_xlabel(r'$t \; \mathrm{[Gyr]}$')
# ax.set_ylabel(r'$\Phi(t_\mathrm{trunc} = 13.8) - \Phi(t_\mathrm{trunc} = 13.8 + \Delta t)$')

if relative:
    ax.set_ylabel(r'$\Delta \Phi / \Phi( t \, |\, t_\mathrm{trunc} = 13.8)$')
else:
    ax.set_ylabel(r'$\Delta \Phi$')
ax.legend()
plt.show()
# %%

linestyles = ['-', '--', '-.', ':']

fig, ax = plt.subplots(figsize=(3,3), dpi=300)
for i, dt in enumerate(delta_t):
    model_2 = ValcinAgeModel(t_max=13.8 + dt)
    ax.plot(t_grid, model_2.cdf(t_grid), color=colors[i], label=fr'$\Delta t = {dt}$', linestyle=linestyles[i])  # label=fr'$z = {z_scores[i]:.1f}$')
ax.set_yscale('log')
ax.set_xlim(0, 4)
ax.set_xlabel(r'$t \; \mathrm{[Gyr]}$')
ax.set_ylabel(r'$\Phi(t \, |\, t_\mathrm{trunc})$')
ax.legend()
plt.show()

# %%
