import abc
import os
import itertools
import numpy as np
import pandas as pd
from tqdm import tqdm

import symlib
from colossus.cosmology import cosmology
from .um import UniverseMachineMStarFit

import agama
agama.setUnits(length=1, velocity=1, mass=1)
class Interface(abc.ABC):
    """
    interface is an abstract class that reads a simulations parameters
    and return the necessary information to run GChords
    """

    def __init__(self, **kwargs):
        self.cosmology_parameters = None
        self.scale_factors = None
        self.mp = None
        self.infall_properties = {
            "infall_snapshot": [],
            "halo_mass": [],
            "stellar_mass": [],
            "disrupt_snapshot": [],
            "preinfall_host_idx": [],
        }

        self.particles = None


class SymphonyInterface(Interface):
    def __init__(self, sim_dir, read_um=True,  **kwargs):
        super().__init__(**kwargs)
        self.sim_dir = sim_dir
        self.params = symlib.simulation_parameters(sim_dir)
        self.mp = self.params["mp"] / self.params["h100"]
        self.cosmology_parameters = symlib.colossus_parameters(self.params)
        self.cosmology = cosmology.setCosmology(
            "cosmo", params=self.cosmology_parameters
        )
        self.scale_factors = np.array(symlib.scale_factors(sim_dir))
        self.z0_snap = int(np.argmin(np.abs(self.scale_factors - 1.0)))

        self.rs, self.hist = symlib.read_rockstar(sim_dir)
        self.infall_properties["infall_snapshot"] = self.hist["first_infall_snap"]
        self.infall_properties["halo_mass"] = self.rs["m"][
            np.arange(self.rs.shape[0]), self.hist["first_infall_snap"]
        ]

        # If UM outputs are available, read them. If not, compute them using the fit.
        if read_um:
            um = symlib.read_um(sim_dir)
            self.infall_properties["stellar_mass"] = um["m_star"][
                np.arange(um["m_star"].shape[0]), self.hist["first_infall_snap"]
            ]
        else:
            mpeaks = self.hist["mpeak"]
            infall_z = 1 / self.scale_factors[self.hist["first_infall_snap"]] - 1
            fit = UniverseMachineMStarFit()
            self.infall_properties["stellar_mass"] = np.array(
                [fit.m_star(mp_i, z_i) for mp_i, z_i in zip(mpeaks, infall_z)]
            )

        ok = self.rs["ok"]
        # TODO: make this less hacky.
        rev_idx = ok[:, ::-1].argmax(axis=1)
        has_true = ok.any(axis=1)
        last_true_idx = ok.shape[1] - 1 - rev_idx
        disrupt_snap = np.where(has_true, last_true_idx + 1, -1)
        disrupt_snap[disrupt_snap == self.rs.shape[1]] = -1
        self.infall_properties["disrupt_snapshot"] = disrupt_snap

        self.infall_properties["preinfall_host_idx"] = symlib.pre_infall_host(self.hist)

        self.particles = symlib.Particles(self.sim_dir)

    def disrupts(self, max_snap=235):
        '''
        Returns a boolean array of length (N_subhalos) indicating if a subhalo 
        disrupts at some point, and the index of first False after the last True.
        
        Returns:
            res          : list of booleans, length N_subhalos
            disrupt_index: list of int or None, length N_subhalos
        '''

        res = []
        disrupt_index = []

        for subhalo in range(self.rs.shape[0]):
            row = self.rs[subhalo, :max_snap+1]['ok']

            transitions = False
            seen_true = False

            for i, k in enumerate(row):
                if k:
                    seen_true = True
                elif seen_true:
                    transitions = True
                    disrupt_index.append(i)  # first False after last True
                    break
            
            if not transitions:
                disrupt_index.append(None)

            res.append(transitions)

        return res, disrupt_index

    def get_gse_index(self):
        '''
        returns the GSE halo based on the Buch+2024 (https://arxiv.org/abs/2404.08043) criteria

        A GSE analog subhalo that merges with the MW host
        between 0.25 < adisrupt < 0.6 (i.e., 0.67 < zdisrupt < 3
        or between 6 and 11.5 Gyr ago) with Msub/Mhost > 0.2
        when the GSE analog achieves its peak mass (e.g.,
        Helmi 2020; Naidu et al. 2021).
        '''

        candidates = np.zeros(len(self.infall_properties["infall_snapshot"]), dtype=bool)
        candidates[1:] = True # exclude host

        candidates &= (self.infall_properties["infall_snapshot"] >= 0) & (self.infall_properties["infall_snapshot"] < len(self.scale_factors))
        # checks if GSE has disrupted
        disrupts, s_disrupt = self.disrupts()
        candidates &= disrupts

        # check if self.scale_factors[s_disrupt] is between 0.25 < a_disrupt < 0.6 
        s_disrupt_arr = np.array([s if s is not None else -1 for s in s_disrupt])
        a_disrupt = np.where(s_disrupt_arr >= 0, self.scale_factors[s_disrupt_arr], np.nan)
        candidates &= (a_disrupt > 0.25) & (a_disrupt < 0.6)

        # mass ratio condition: Msub/Mhost > 0.2 at the snapshot of peak subhalo mass
        masked_masses = np.where(self.rs["ok"], self.rs["m"], 0.0)
        peak_snaps = np.argmax(masked_masses, axis=1)
        mpeaks = masked_masses[np.arange(len(peak_snaps)), peak_snaps]

        # get host peak mass 
        mhost_at_peak = self.rs["m"][0, peak_snaps]

        # check peak mass ratio
        candidates &= (mpeaks / mhost_at_peak) > 0.2

        if np.any(candidates):
            # choose the most massive candidate if multiple
            gse_index = np.where(candidates)[0][np.argmax(self.infall_properties["halo_mass"][candidates])]
            return gse_index
        else:
            print('no GSE found')
            return None

    def get_lmc_index(self):
        '''
        returns LMC halo inex based on Buch+24 criteria.

        - V_circ,max > 55 km/s (if multiplicity, choose most massive)
        - a_infall > 0.86
        - distance to host at z=0 is 30 kpc < d < 70 kpc
        '''

        candidates = np.zeros(len(self.infall_properties["infall_snapshot"]), dtype=bool)
        candidates[1:] = True # exclude host
        
        # intact at z=0
        candidates &= self.rs[:, self.z0_snap]['ok']
        # infall selection
        candidates &= (self.infall_properties["infall_snapshot"] >= 0) & \
              (self.infall_properties["infall_snapshot"] < len(self.scale_factors))
        candidates &= self.scale_factors[self.infall_properties["infall_snapshot"]] > 0.86
        # distance selection at z=0
        d = np.linalg.norm(self.rs[:, self.z0_snap]['x'], axis=-1)
        candidates &= (d > 30) & (d < 70)
        # mass selection
        candidates &= self.hist['vpeak'] > 55


        if np.any(candidates):
            lmc_index = np.where(candidates)[0][np.argmax(self.hist['vpeak'][candidates])]
            return lmc_index
        else:
            print('no LMC found')
            return None

class EDENInterface(SymphonyInterface):
    '''
    SymphonyInterface for the EDEN Milky Way zoom-ins (symlib suites EDEN_MilkyWay_8K / _16K; arXiv:2408.01487),
    which were run with an analytic, growing disc potential (gchords.disk.EDENDisk) about the host.

    - read_um is always False: EDEN has no um/ folder, so infall stellar masses come from gchords'
      UniverseMachineMStarFit at each halo's first infall and mpeak (as for SymphonyMilkyWayHR). Only the subhalos'
      stellar masses enter the GC model; the host's M*(z) is only used for the disc.
    - self.disk is the EDENDisk read from the EDEN code checkout eden_dir (props/halo_props_<num>_8K.h for HALO_J,
      START_A and FORCE_A; um_sfh/Halo<num>8_{Z,Mstar}.txt for the UniverseMachine M*(z) of the host). Pass it, or
      this interface, to DiskHostPotential; GChords picks it up from the interface.
    - self.host_mstar_um(a): the host M*(a) EDEN used, for comparison with the fit.

    Only the base runs are supported: the '_m' (x2.5 disc) and '_gas' (NeutralUniverseMachine gas disc) variants
    raise ValueError.
    '''

    def __init__(self, sim_dir, eden_dir, resolution='8K', um_scatter=0.2, um_seed=0, **kwargs):
        kwargs.pop('read_um', None)
        super().__init__(sim_dir, read_um=False, **kwargs)
        # SymphonyInterface(read_um=False) draws the fit's log-normal scatter from UniverseMachineMStarFit's default
        # rng, which is created unseeded at import, so the infall M* (and the GC occupation) differ between runs and
        # between pipeline steps. Redraw them here, vectorised, from a seeded generator.
        mpeaks = np.asarray(self.hist["mpeak"], dtype=float)
        infall_z = 1 / self.scale_factors[self.hist["first_infall_snap"]] - 1
        fit = UniverseMachineMStarFit(scatter=um_scatter, rng=np.random.default_rng(um_seed))
        self.infall_properties["stellar_mass"] = fit.m_star(mpeaks, infall_z)
        self.um_scatter, self.um_seed = um_scatter, um_seed
        from .disk import EDENDisk
        halo = os.path.basename(os.path.normpath(sim_dir))
        if not halo[4:].isdigit():
            raise ValueError(f"EDENInterface supports the base EDEN runs only, got {halo} (variants _m, _gas, ...)")
        self.halo_name = halo
        self.disk = EDENDisk.from_eden_dir(eden_dir, halo, resolution=resolution)
        if self.disk.meta.get('tot_snap') not in (None, len(self.scale_factors)):
            print(f"EDENInterface: props TOT_SNAP {self.disk.meta['tot_snap']} != {len(self.scale_factors)} snapshots")

    def host_mstar_um(self, a=None):
        '''EDEN's host M*(a) (Msun; UniverseMachine, um_sfh), at a (default: every snapshot).'''
        return self.disk.mstar(self.scale_factors if a is None else a)
