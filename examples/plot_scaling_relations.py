# %%
from pathlib import Path

import gchords
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "text.latex.preamble": r"\AtBeginDocument{\bfseries\boldmath}",
    }
)

# %%
# Models (default parameters, no scatter)
um = gchords.UniverseMachineMStarFit(scatter=0)
occupation = gchords.DornanOccupationModelInSitu()
gcs_mass = gchords.GCSDornanMixture(scatter=0)
gc_rhalf = gchords.GlobularClusterRhalf()
profile = gchords.GC_HALO_MODEL.profile_shape_model
ts = [0, 0.5, 1]
gcmfs = [gchords.SchechterLognormalGCMF(t=t) for t in ts]


def m_halo(m_star, z):
    # um.m_halo mixes SHMR branches at z >~ 3, so invert below the turnover only
    mh = np.logspace(4, 17, 5000)
    ms = um.m_star(mh, z)
    falling = np.flatnonzero(np.diff(ms) <= 0)
    stop = falling[0] + 1 if len(falling) else len(ms)
    return 10 ** np.interp(
        np.log10(m_star),
        np.log10(ms[:stop]),
        np.log10(mh[:stop]),
        left=np.nan,
        right=np.nan,
    )


# %%
zs = [0, 2, 5, 10]
cmap = LinearSegmentedColormap.from_list(
    "redshift", ["#02053d", "#1f4a86", "#5fa39a", "#8fb893", "#cfcfa6"]
)
z_norm = Normalize(0, 10)
log_ms = np.linspace(4, 11, 400)

fig, ax = plt.subplots(2, 2, figsize=(14, 12.5), dpi=200)
fig.subplots_adjust(wspace=0.75, hspace=0.6, right=0.87)

# GC occupation and GC system mass
for z in zs:
    mh = m_halo(10**log_ms, z)
    ok = np.isfinite(mh)
    x, mh = log_ms[ok], mh[ok]
    color = cmap(z_norm(z))
    ax[0, 0].plot(x, occupation.p_gc(mh, z=z), color=color, lw=13)
    ax[0, 1].plot(x, np.log10(gcs_mass.mass(mh, z=z)) - x, color=color, lw=13)

ax[0, 0].set_yticks([0, 0.5, 1])
ax[0, 0].set_ylabel(r"$p(\mathrm{has\ GC})$", fontsize=42)
ax[0, 1].set_yticks([-2, 0])
ax[0, 1].set_ylabel(r"$\log_{10}(M_\mathrm{gcs}/M_\ast)$", fontsize=42)
for a in ax[0]:
    a.set_xlim(4, 11)
    a.set_xticks([4, 7, 10])
    a.set_xlabel(r"$\log_{10}(M_\ast/M_\odot)$", fontsize=42)


def add_colorbar(a, c_norm, c_map, ticks, label):
    pos = a.get_position()
    cax = fig.add_axes([pos.x1, pos.y0, 0.03, pos.height])
    cbar = fig.colorbar(ScalarMappable(c_norm, c_map), cax=cax, ticks=ticks)
    cbar.set_label(label, fontsize=42, rotation=270, labelpad=44)
    cbar.ax.tick_params(labelsize=38, width=3, length=10)
    cbar.outline.set_linewidth(3)


add_colorbar(ax[0, 1], z_norm, cmap, zs, "redshift")

# GC radial distribution, in units of the galaxy half-mass radius
r = np.linspace(0, 6, 1000)
n_enc = profile.m_enc(1.0, gc_rhalf.ratio, r, None)
ax[1, 0].plot(r, np.gradient(n_enc, r), color="#bc8068", lw=15)
ax[1, 0].set_xlim(0, 6)
ax[1, 0].set_ylim(0, None)
ax[1, 0].set_xticks([0, 2, 4, 6])
ax[1, 0].set_yticks([0, 0.3, 0.6])
ax[1, 0].set_xlabel(r"$R/R_\mathrm{eff}$", fontsize=42)
ax[1, 0].set_ylabel(r"$dn/dR$", fontsize=42)

# GC mass function, from Schechter (t=0) to lognormal (t=1)
t_cmap = LinearSegmentedColormap.from_list("shape", ["#4a1236", "#b8487f", "#f0b3cc"])
t_norm = Normalize(0, 1)
log_m = np.linspace(4, 7, 500)
for t, gcmf in zip(ts, gcmfs):
    pdf = np.log(10) * gcmf.pdf_lnm(10**log_m)
    ax[1, 1].plot(log_m, pdf, color=t_cmap(t_norm(t)), lw=13)
ax[1, 1].set_xlim(4, 7)
ax[1, 1].set_yscale("log")
ax[1, 1].set_ylim(1e-3, 5)
ax[1, 1].set_xticks([4, 5, 6, 7])
ax[1, 1].set_yticks([1e-3, 1e-2, 1e-1, 1])
ax[1, 1].minorticks_off()
ax[1, 1].set_xlabel(r"$\log_{10}(M_\mathrm{GC}/M_\odot)$", fontsize=42)
ax[1, 1].set_ylabel(r"$dN/d\log_{10}M$", fontsize=42)
add_colorbar(ax[1, 1], t_norm, t_cmap, ts, r"$t$")

for a in ax.flat:
    a.yaxis.labelpad = 12
    a.tick_params(labelsize=38, width=3, length=10, pad=8)
    a.spines[:].set_linewidth(3)

fig.suptitle("Scaling relations", fontsize=62, y=1.02)

out = Path(__file__).parent / "plot_scaling_relations"
fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
# %%
