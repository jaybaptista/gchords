import abc

import numpy as np

"""
Sizes and light profiles of individual GCs. Not to be confused with
gchords.tag.GlobularClusterRhalf, which is the size of a whole GC system.
"""

# mag/arcsec^2 of 1 Lsun/pc^2 for a zero solar magnitude: 5 * log10(206265 / 10)
SB_CONSTANT = 21.572

# absolute Johnson V magnitude of the Sun (Vega), https://arxiv.org/abs/1804.07788
M_SUN_V = 4.81


class GCProfile(abc.ABC):
    """
    Base class for the projected light profile of a GC.

    Subclasses supply the shape. Radii are in pc, and r_half is the projected
    half-light radius.
    """

    @abc.abstractmethod
    def surface_density(self, r, r_half):
        """Projected light density [pc^-2] at radius r, normalized to a total of 1."""
        pass

    @abc.abstractmethod
    def enclosed_fraction(self, r, r_half):
        """Fraction of the light inside projected radius r."""
        pass

    def surface_brightness(self, r, r_half, luminosity, M_sun=M_SUN_V):
        """
        Surface brightness profile [mag/arcsec^2] at projected radius r.

        luminosity is in Lsun and M_sun is the absolute solar magnitude in the
        same band (default: V). Without extinction, the result does not depend on distance.
        """
        return self._to_magnitude(luminosity * self.surface_density(r, r_half), M_sun)

    def mean_surface_brightness(self, r_half, luminosity, M_sun=M_SUN_V, r=None):
        """
        Surface brightness [mag/arcsec^2] integrated over the aperture r and
        divided by its area. The default aperture is r_half.
        """
        r = r_half if r is None else r
        light = luminosity * self.enclosed_fraction(r, r_half)
        return self._to_magnitude(light / (np.pi * r**2), M_sun)

    @staticmethod
    def _to_magnitude(density, M_sun):
        # fully disrupted clusters have zero luminosity => infinitely faint
        with np.errstate(divide="ignore"):
            return M_sun + SB_CONSTANT - 2.5 * np.log10(density)


class PlummerGCProfile(GCProfile):
    """Plummer profile. Its scale radius is the projected half-light radius."""

    def surface_density(self, r, r_half):
        return r_half**2 / (np.pi * (r**2 + r_half**2) ** 2)

    def enclosed_fraction(self, r, r_half):
        return r**2 / (r**2 + r_half**2)


class GCSizeModel(abc.ABC):
    """
    Base class for the distribution of GC half-light radii.

    profile: GCProfile that converts a size and a luminosity to a surface
        brightness profile (default: PlummerGCProfile)
    """

    def __init__(self, profile=None, seed=None):
        self.profile = profile if profile is not None else PlummerGCProfile()
        if seed is not None:
            np.random.seed(seed)

    @abc.abstractmethod
    def var_names(self):
        pass

    @abc.abstractmethod
    def sample(self, n_draws, **kwargs):
        """Draw n_draws projected half-light radii [pc]."""
        pass


class LognormalGCSizeModel(GCSizeModel):
    """
    Lognormal distribution of present-day projected half-light radii.

    mu and sigma are in log10(r_half / pc): MCMC posterior medians for the 58
    accreted Milky Way GCs, with sizes from the Baumgardt catalog
    (https://people.smp.uq.edu.au/HolgerBaumgardt/globular/parameter.html; see
    gchords_modeling/mwgc-observables/gc_size_empirical/fit_lognormal_sizes.py).
    Sizes are independent of GC mass and do not evolve.
    """

    def __init__(self, mu=0.7908, sigma=0.3383, profile=None, seed=None):
        super().__init__(profile=profile, seed=seed)
        self.mu = mu
        self.sigma = sigma

    def var_names(self):
        return ["mu", "sigma"]

    def sample(self, n_draws, **kwargs):
        return 10 ** np.random.normal(self.mu, self.sigma, size=n_draws)
