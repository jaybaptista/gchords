# %%
import gchords
import numpy as np
import matplotlib.pyplot as plt

# %%
mix_model = gchords.GCSDornanMixture(scatter=0, alpha=0, z_form_weight=False)

masses = np.logspace(8, 14, 200)
zs = [0, 2, 5, 10]
cmap = plt.get_cmap("viridis")
colors = [cmap(v) for v in np.linspace(0, 0.9, len(zs))]

fig, ax = plt.subplots(dpi=400, figsize=(5, 4))

for z, c in zip(zs, colors):
    ax.plot(
        np.log10(masses),
        np.log10(mix_model.mass(masses, z=z)),
        color=c,
        linewidth=4,
        label=rf"$z={z}$",
    )

ax.set_xlabel(r"$\log_{10} (M_\mathrm{halo} / M_\odot)$", fontsize=18)
ax.set_ylabel(r"$\log_{10} (M_\mathrm{gcs} / M_\odot)$", fontsize=18)
ax.tick_params(labelsize=14)
ax.text(
    0.05,
    0.9,
    r"$\alpha=0$",
    transform=ax.transAxes,
    fontsize=18,
    weight="bold",
)
ax.grid(alpha=0.2, linewidth=1)
ax.legend(loc="lower right", fontsize=16)
fig.savefig("plot_alpha0_mhalo.pdf", dpi=400, bbox_inches="tight")
plt.show()
# %%
