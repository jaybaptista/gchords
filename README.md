# Globular Clusters in Halos with Orbital Disruption for Streams

`gchords` is a subhalo infall model for accreted globular cluster (GC) formation and evolution. It used to interface with the Symphony suite of Milky Way mass simulations
[(Nadler et al. 2023)](http://arxiv.org/abs/2209.02675) 

## the `Gchords` object

The `Gchords` object contains all the infall modeling methods to perform globular cluster (GC) formation and evolution.

The (main) classes that generate the GC population are:
- `Interface`: a generic interface to the simulation suite to determine the infall properties of subhalos and their particle tracking data.
- `GCHaloModel`: a class that handles the generation of GC populations based on halo (or stellar) mass. It is largely defined by the following subclasses: 
    - `OccupationModel`: is a subhalo massive enough to host a GC system?
    - `GCSMassModel`: what is the infall mass of a GC system?
    - `GCLuminosityFunction`: what is the luminosity distribution of the GC systems?

There are additional classes that facilitate the evolution of the GC systems:
- `AgeModel`: a class that defines the GC formation-redshift distribution p(z_form). Available models:
    - `ValcinAgeModel` (default): Gaussian in lookback time (μ=11.758 Gyr, intrinsic σ=0.719 Gyr, fitted with the age errors), truncated to formation times between 0 and 13.8 Gyr. Based on [Valcin et al. 2025](https://arxiv.org/abs/2503.19481).
    - `KruijssenAgeModel`: tabulated p(z_form) from [Kruijssen et al. 2019](https://ui.adsabs.harvard.edu/abs/2019MNRAS.486.3180K).
- `GCSizeModel`: a class that draws the projected half-light radius of each GC (`gc_rhalf`, in pc). Its `profile` attribute is a `GCProfile`, which converts a size and a luminosity to a surface brightness profile. Available models:
    - `LognormalGCSizeModel` (default): lognormal fit to 58 accreted Milky Way GCs (μ=0.791, σ=0.338 in log10(r/pc)), with a `PlummerGCProfile`.
    `compute_cluster_masses` uses the profile to add `mean_sb_v`, the present-day mean V-band surface brightness inside the half-light radius, as the last column of the catalog.
- `SelectionFunction`: a class that selects the detectable GCs. Available models:
    - `SimpleGaiaSelectionFunction`: total apparent magnitude brighter than G=21.
    - `VBandSelectionFunction`: V-band light inside the half-light radius brighter than `mag_limit` (default 21), and `mean_sb_v` brighter than `sb_limit` (default 27 mag/arcsec², which keeps all 58 known accreted Milky Way GCs).
- `Potential`: a class that uses the particle tracking data in the `Interface` to produce a time-evolving potential and evaluate tidal fields.
- `MassLossModel`: a class that defines how a cluster loses mass.

See `examples/example_smw.py` for how these components are used to:

(1) generates an accreted GC population based on infall parameters

(2) constructs a time-evolving potential

(3) evaluates the tidal mass loss of the GC population
