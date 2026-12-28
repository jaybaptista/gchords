import os
import json
import numpy as np
import pandas as pd
import symlib
from tqdm import tqdm
from scipy.interpolate import UnivariateSpline, PchipInterpolator
from gchords.sampler import ValcinAgeModel
from gchords.size import LognormalGCSizeModel
from gchords import potential

def _profile_fit(sph, halo, snapshot):
    '''(params, profile_type, r_conv) of halo's spherical_profile fit at snapshot, or None if it has none.'''
    if sph is None:
        return None
    k = np.flatnonzero(np.asarray(sph["snapshots"]) == snapshot)
    h = np.flatnonzero(np.asarray(sph["halos"]) == halo)
    if not (len(k) and len(h)):
        return None
    k, h = k[0], h[0]
    ptype = int(sph["profile_type"][h, k])
    params = sph["params"][h, k]
    r_conv = float(sph["r_conv"][k])
    if ptype == potential.PROFILE_UNTRACKED or not np.all(np.isfinite(params[1:])) or not r_conv > 0:
        return None
    return params, ptype, r_conv


def _circular_table(r_tab, Ec_tab, ts_tab, fit=None, n_inner=200, r_inner_min=1e-4, extra=None):
    '''
    (r, E_circ, tidal_strength, r_conv, profile_type) from a particle circular-orbit table, as described in
    GChords.circular_table: r increasing, E_circ sorted separately and matched by rank (monotonic), and, if fit =
    (params, profile_type, r_conv) is given, the fit's E_circ (shifted to the particle table's at r_conv) and tidal
    strength at r <= r_conv. None if fewer than 2 usable table points.

    extra: optional callable r -> (dE_circ, dlambda_r), a further spherical potential (a disc's monopole) added to
    the fit before its E_circ is matched and its tidal strength taken. The particle table must already include it.
    '''
    r_tab, Ec_tab, ts_tab = (np.asarray(a, dtype=float) for a in (r_tab, Ec_tab, ts_tab))
    # ts = 0 (compressive) radii are kept: dropping them would also drop their E_circ from the table
    good = np.isfinite(r_tab) & np.isfinite(Ec_tab) & np.isfinite(ts_tab) & (r_tab > 0) & (ts_tab >= 0)
    if np.sum(good) < 2:
        return None
    order = np.argsort(r_tab[good])
    r = r_tab[good][order]
    ts = ts_tab[good][order]
    Ec = np.sort(Ec_tab[good])

    r_conv, ptype = np.nan, potential.PROFILE_UNTRACKED
    if fit is not None:
        params, ptype, r_conv = fit
        r_in = np.logspace(np.log10(min(r_inner_min, r_conv / 1e3)), np.log10(r_conv), n_inner)
        if extra is None:
            Ec_in, ts_in = potential.profile_circular(r_in, params, ptype)
        else:
            Ec_in, lam_in = potential.profile_circular(r_in, params, ptype, return_lambda=True)
            dE, dlam = extra(r_in)
            Ec_in = Ec_in + dE
            ts_in = potential.spherical_extensive_strength(lam_in + dlam)
        # match the fit's E_circ to the particle table's at r_conv
        Ec_in += np.interp(np.log(r_conv), np.log(r), Ec) - Ec_in[-1]
        out = r > r_conv
        r = np.concatenate([r_in, r[out]])
        Ec = np.concatenate([Ec_in, Ec[out]])
        ts = np.concatenate([ts_in, ts[out]])

    return r, Ec, ts, r_conv, ptype


def circular_radius_samples(tidal_data, circular_tidal_data, write_dir=None):
    '''
    The circular-orbit radius R_c(E, t) and its tidal strength on every orbit sample of compute_cluster_tidal_field
    (100 per snapshot), i.e. what CircularOrbitMassLossModel uses along each orbit. compute_cluster_circular_tidal_field
    (or its subhalo variant) gives R_c only at snapshots; here it is interpolated onto each track's sample times
    the same way CircularOrbitMassLossModel.omega_tilde interpolates the tidal strength: linearly in log (linearly
    in the strength next to a zero; potential.interp_log_or_linear), in
    Agama time, over the track's finite snapshot values, clamped to the first / last one outside them.

    tidal_data: compute_cluster_tidal_field's output (dict or npz; uses time, particle_index).
    circular_tidal_data: compute_cluster_circular_tidal_field's or compute_cluster_subhalo_circular_tidal_field's
        output (dict or npz path). For the subhalo variant R_c is about
        the subhalo centre at snapshots it owns, so the interpolation is across a change of origin between an
        owned and an unowned snapshot (as it is for the tidal strength in the mass-loss model); 'owner' on the
        samples says which applies.

    One entry per particle track, in tidal_data's particle_index order (clusters sharing a star particle share
    a track; map a cluster with index_to_pos[particle_index]). Saves and returns a dict of object arrays
    (n_tracked,), each entry aligned with tidal_data['time'][k] (the sample times, Agama units, which are not
    copied here; empty for an untracked particle):
        r_circ                 R_c on the samples (kpc)
        tidal_strength_circ    tidal strength at R_c on the samples (Gyr^-2)
        snapshot               the snapshot at or before each sample (index into the circular arrays)
        owner                  (subhalo variant only) owner at that snapshot (0 = host)
    plus particle_index, and n_no_circular: tracks with no finite circular value (all NaN on their samples).
    '''
    circ = circular_tidal_data
    if isinstance(circ, (str, os.PathLike)):
        circ = dict(np.load(circ))
    p_tid = np.asarray(tidal_data["particle_index"])
    if not np.array_equal(np.asarray(circ["particle_index"]), p_tid):
        raise ValueError("circular_tidal_data and tidal_data list different particles.")
    t_snap = np.asarray(circ["time"], dtype=float)
    r_c = np.asarray(circ["r_circ"], dtype=float)
    ts_c = np.asarray(circ["tidal_strength_circ"], dtype=float)
    owner = np.asarray(circ["owner"]) if "owner" in circ else None

    n = len(p_tid)
    out_r, out_ts, out_s = ([None] * n for _ in range(3))
    out_o = [None] * n if owner is not None else None
    n_no_circ = 0
    for k in range(n):
        t = tidal_data["time"][k]
        t = np.asarray([] if t is None or (len(t) and t[0] is None) else t, dtype=float)
        snap = np.clip(np.searchsorted(t_snap, t, side='right') - 1, 0, len(t_snap) - 1)
        out_s[k] = snap.astype(np.int16)
        if out_o is not None:
            out_o[k] = owner[snap, k].astype(np.int32)
        ok = np.isfinite(r_c[:, k]) & (r_c[:, k] > 0) & np.isfinite(ts_c[:, k]) & (ts_c[:, k] >= 0)
        if not ok.any():
            n_no_circ += int(len(t) > 0)
            out_r[k] = np.full(len(t), np.nan)
            out_ts[k] = np.full(len(t), np.nan)
            continue
        out_r[k] = np.exp(np.interp(t, t_snap[ok], np.log(r_c[ok, k])))
        out_ts[k] = potential.interp_log_or_linear(t, t_snap[ok], ts_c[ok, k])

    def obj(a):
        arr = np.empty(n, dtype=object)
        arr[:] = a
        return arr

    out = dict(r_circ=obj(out_r), tidal_strength_circ=obj(out_ts), snapshot=obj(out_s),
               particle_index=p_tid, n_no_circular=n_no_circ)
    if out_o is not None:
        out["owner"] = obj(out_o)
    # the tidal-strength convention is that of the circular input (True: 2026-11-15 extensive strength)
    out["tidal_strength_extensive"] = bool("tidal_strength_extensive" in circular_tidal_data
                                           and np.all(circular_tidal_data["tidal_strength_extensive"]))
    if write_dir is not None:
        np.savez_compressed(write_dir, **out)
    return out


class GChords(object):
    def __init__(
        self, interface, gc_halo_model, age_model=None, feh_model=None, size_model=None, **kwargs
    ):
        self.interface = interface
        self.gc_halo_model = gc_halo_model
        self.age_model = age_model if age_model is not None else ValcinAgeModel()
        # None => use [Fe/H] of the tagged star particle
        self.feh_model = feh_model
        self.size_model = size_model if size_model is not None else LognormalGCSizeModel()
        self.particle_tags = None
        # particle tagging with Nimbus
        self.weights, _, _ = symlib.tag_stars(
            self.interface.sim_dir,
            self.gc_halo_model.nimbus_model,
        )

        self.is_manually_tagged = False
        self.pool_files = None
        self.pool_boundaries = None
        self.circEr = None
        self.particle_tracks = None
        self.particle_energies = None
        self.circular_tidal_field = None
        self.spherical_profile = None
        # analytic disc of the host (gchords.disk.DiskModel), e.g. EDENInterface.disk. When set, particle energies
        # and the circular-orbit tables include its spherical average (DiskModel.monopole); the circular energy table
        # must then come from DiskHostPotential.circular_energy_radius.
        self.disk = getattr(interface, 'disk', None)
        self.particle_energies_disk = None

    def _disk_potential(self, x, snapshot):
        '''Spherically averaged disc potential (km^2/s^2) at host-centric positions x at snapshot; 0 without a disc.'''
        if self.disk is None:
            return 0.0
        return self.disk.monopole(np.linalg.norm(x, axis=1), self.interface.scale_factors[snapshot])['phi']

    def set_particle_tags(self, particle_tags):
        self.particle_tags = particle_tags
        self.is_manually_tagged = True
        _ = self.find_unique_particles()

    def set_particle_tracks(self, particle_tracks):
        self.particle_tracks = particle_tracks['xv']
        self.particle_indices = particle_tracks['particle_index']
        self.index_to_pos = particle_tracks['mapping'].item()
        # specific energy in km^2/s^2 (None for particles.npz files written before energies were tracked)
        self.particle_energies = particle_tracks['energy'] if 'energy' in particle_tracks else None
        self.particle_energies_disk = (bool(particle_tracks['energy_disk_included'])
                                       if 'energy_disk_included' in particle_tracks else False)

    def set_circular_energy_radius(self, circ_er):
        '''
        Store the host's circular energy-radius table as self.circEr (a dict of arrays).

        circ_er: path to the npz written by SymphonyPotential.circular_energy_radius(), or the dict it returns.
        '''
        if isinstance(circ_er, (str, os.PathLike)):
            circ_er = np.load(circ_er)
        self.circEr = dict(circ_er)

    def set_particle_pool(self, files):
        '''
        Pool particle tags across a set of realization csv files (e.g. from
        generate_clusters()), concatenating their rows into particle_tags.

        files: array of csv paths. Row order and per-file boundaries are
            recorded so that write_to_pool() can later write results back
            to each original file. A file may be empty (header only), e.g. a
            realization that drew zero GCs; it keeps a zero-length slot in
            the boundaries and is written back header-only.
        '''
        self.pool_files = list(files)
        dfs = [pd.read_csv(f) for f in self.pool_files]
        self.pool_boundaries = np.cumsum([0] + [len(df) for df in dfs])
        # pandas reads a header-only csv with object-dtype columns, and concatenating it upcasts the integer
        # columns (halo_index, nimbus_index, ...) of the other files to object. Empty frames add no rows, so
        # leave them out of the concatenation; pool_boundaries above still records their zero-length slots.
        nonempty = [df for df in dfs if len(df) > 0]
        tags = pd.concat(nonempty, ignore_index=True) if nonempty else dfs[0]
        self.set_particle_tags(tags)

    def write_to_pool(self, xv=True, bound=False):
        '''
        Write particle_tags (e.g. after compute_cluster_masses()) back to
        the original files pooled by set_particle_pool(), splitting rows
        by the same per-file boundaries used to concatenate them.

        xv: if True, also attach each particle's z=0 phase-space
            coordinates (x, y, z, vx, vy, vz) from particle_tracks.
        bound: if True, also attach an `is_bound` flag for each particle,
            indicating whether it is still bound to its progenitor subhalo
            at the last snapshot. False if the subhalo disrupts, is
            untracked (rs['ok'] is False) at the last snapshot, or the
            particle is dynamically unbound from its subhalo's remaining
            particles.
        '''
        if self.pool_files is None:
            raise ValueError("No particle pool found. Run set_particle_pool() first.")

        df = self.particle_tags

        if xv:
            if self.particle_tracks is None:
                raise ValueError("No particle tracks found. Run track_clusters() first.")

            # last snapshot of each particle's track is its z=0 phase-space position
            pos = np.array([
                self.particle_tracks[-1, self.index_to_pos[idx], :]
                for idx in df["particle_index"]
            ])
            df = df.copy()
            df[["x", "y", "z", "vx", "vy", "vz"]] = pos

        if bound:
            last_snapshot = len(self.interface.scale_factors) - 1
            is_bound = pd.Series(True, index=df.index)

            for halo_index, group in tqdm(
                df.groupby("halo_index"), desc="Checking cluster boundedness..."
            ):
                subhalo_lost = (
                    (group["disrupt_snap"].values[0] != -1)
                    or (not self.interface.rs[halo_index, last_snapshot]["ok"])
                )

                if subhalo_lost:
                    is_bound.loc[group.index] = False
                    continue

                p_sub = self.interface.particles.read(last_snapshot, mode="stars", halo=halo_index)
                ok = p_sub["ok"]
                pos_in_filtered = np.cumsum(ok) - 1

                subhalo_pos = self.interface.rs[halo_index, last_snapshot]["x"]
                subhalo_vel = self.interface.rs[halo_index, last_snapshot]["v"]

                bound_ok = potential.is_bound(
                    p_sub["x"][ok], p_sub["v"][ok], subhalo_pos, subhalo_vel, self.interface.params
                )

                for i in group.index:
                    idx = df.at[i, "nimbus_index"]
                    is_bound.loc[i] = bool(ok[idx]) and bool(bound_ok[pos_in_filtered[idx]])

            df = df.copy() if df is self.particle_tags else df
            df["is_bound"] = is_bound

        if "mean_sb_v" in df.columns:
            df = df[[c for c in df.columns if c != "mean_sb_v"] + ["mean_sb_v"]]

        for k, f in enumerate(self.pool_files):
            df.iloc[self.pool_boundaries[k]:self.pool_boundaries[k + 1]].to_csv(f, index=False)

    def generate_clusters(self, write_dir='particles.csv', seed=None, **kwargs):
        infall_snapshots = self.interface.infall_properties["infall_snapshot"]
        n_halos = len(infall_snapshots)

        if seed is not None:
            np.random.seed(seed)

        df = pd.DataFrame(
                columns=[
                    "halo_index",
                    "infall_snap",
                    "disrupt_snap",
                    "gc_mass",
                    "gc_lum",
                    "preinfall_host_idx",
                    "nimbus_index",
                    "feh",
                    "a_form",
                    "infall_host_mstar",
                    "gc_rhalf",
                ]
            )
        
        rows = []

        for k in np.arange(1, n_halos):
            infall_snap_k = infall_snapshots[k]
            if 0 <= infall_snap_k < len(self.interface.scale_factors):
                z_infall = 1.0 / self.interface.scale_factors[infall_snap_k] - 1.0
            else:
                z_infall = None

            _, _, _mgcs, _lgcs = self.gc_halo_model.generate(
                halo_mass=self.interface.infall_properties["halo_mass"][k],
                stellar_mass=self.interface.infall_properties["stellar_mass"][k],
                z=z_infall,
            )

            # skip halos with no GCs or infall onto non-central host
            if (len(_mgcs) == 0) or (self.interface.infall_properties["preinfall_host_idx"][k] != -1):
                continue

            mp = self.weights[k]['mp']

            # TODO: Put this back in, I took this out because it runs too slow?
            # p = self.interface.particles.read(infall_snapshots[k], mode='stars')
            # ok = p[k]['ok']
            # set not 'ok' weights to 0
            # mp[~ok] = 0.0
            
            # e.g., if there aren't enough particles
            if np.sum(mp) <= 0.0:
                # if I can't draw a particle tag, then I can't assign a GC, so skip this halo.
                # NOTE: this may set a resolution floor for GC formation
                continue

            n_available = int(np.sum(mp > 0))

            # resample the GC profile until the drawn count fits within the
            # available non-zero particle slots, up to max_tries attempts
            max_tries = 10
            for _ in range(max_tries):
                if len(_mgcs) <= n_available:
                    break
                _, _, _mgcs, _lgcs = self.gc_halo_model.generate(
                    halo_mass=self.interface.infall_properties["halo_mass"][k],
                    stellar_mass=self.interface.infall_properties["stellar_mass"][k],
                    z=z_infall,
                )
                if len(_mgcs) == 0:
                    break
            else:
                # after max_tries, truncate to however many slots are available
                _mgcs = _mgcs[:n_available]
                _lgcs = _lgcs[:n_available]

            if len(_mgcs) == 0:
                continue

            p_draw = mp / np.sum(mp)
            draws = np.random.choice(len(mp), size=len(_mgcs), replace=False, p=p_draw)
            if self.feh_model is None:
                feh = self.weights[k]["Fe_H"][draws]
            else:
                feh = self.feh_model.sample(len(_mgcs))
            # tracer age is not a GC age prediction; AgeModel only sets the GC-halo normalization
            a_form = self.weights[k]['a_form'][draws]

            rows.append(
                pd.DataFrame(
                    {
                        "halo_index": np.repeat(k, len(_mgcs)),
                        "infall_snap": np.repeat(infall_snapshots[k], len(_mgcs)),
                        "disrupt_snap": np.repeat(
                            self.interface.infall_properties["disrupt_snapshot"][k],
                            len(_mgcs),
                        ),
                        "gc_mass": _mgcs,
                        "gc_lum": _lgcs,
                        "preinfall_host_idx": np.repeat(
                            self.interface.infall_properties["preinfall_host_idx"][k],
                            len(_mgcs),
                        ),
                        "infall_host_mstar": np.repeat(
                            self.interface.infall_properties["stellar_mass"][k],
                            len(_mgcs),
                        ),
                        "nimbus_index": draws,
                        "feh": feh,
                        "a_form": a_form,
                    }
                )
            )

        if not rows:
            self.particle_tags = df
            self.particle_tags.to_csv(write_dir, index=False)
            return

        self.particle_tags = pd.concat(rows, ignore_index=True)
        # drawn last, so that a seeded run gives the same clusters as before sizes were added
        self.particle_tags["gc_rhalf"] = self.size_model.sample(len(self.particle_tags))
        self.particle_tags.to_csv(write_dir, index=False)

    

    def track_clusters(self, comoving=False, write_dir='particles.npz', energy=True):
        '''
        Tracks the tagged particles' host-centric phase-space coordinates (xv, shape (n_snapshots, n_tracked, 6))
        from their infall snapshot on, and writes them to write_dir.

        energy: if True, also saves each tracked particle's specific energy E = |v|^2 / 2 + U in km^2/s^2 (shape
            (n_snapshots, n_tracked), NaN before infall), where U is the host's spherical particle potential from
            potential.host_potential_at -- the same U as in SymphonyPotential.circular_energy_radius, so E can be
            compared directly with its E_circ. Needs comoving=False, and reads all host particles at every snapshot.
        '''
        # TODO: add capability to track from a_form snapshot.
        if self.particle_tags is None:
            raise ValueError("No particle tags found. Run generate_clusters() first.")
        if energy and comoving:
            raise ValueError("Particle energies need physical units: use comoving=False or energy=False.")

        n_tracked_particles = len(self.particle_tags)
        indices = self.find_unique_particles()

        if self.is_manually_tagged:
            print('Manually tag particles--only track unique particles')    
            n_tracked_particles = len(indices)

        # defines mapping from particle index to row in tracking array
        self.index_to_pos = {idx: i for i, idx in enumerate(indices)}
        
        data = np.zeros((len(self.interface.scale_factors), n_tracked_particles, 6)) * np.nan
        unique_particle_tags = self.particle_tags.drop_duplicates(subset="particle_index")
        first_infall_snapshot = int(self.particle_tags["infall_snap"].min())
        E = np.full(data.shape[:2], np.nan) if energy else None

        for snapshot in tqdm(range(first_infall_snapshot, len(self.interface.scale_factors)), desc="Tracking particles across snapshots..."):
            # Load all the subhalos at a given snapshot and their corresponding particles
            particles = self.interface.particles.read(snapshot, mode="stars", comoving=comoving)
            p_flat = np.hstack(particles)
            
            # select unique particles if manually tagged, otherwise select all tagged particles
            ok = self.particle_tags["infall_snap"] <= snapshot
            if self.is_manually_tagged:
                ok = unique_particle_tags["infall_snap"] <= snapshot

            if ok.any():
                if self.is_manually_tagged:
                    i_t = unique_particle_tags["particle_index"][ok]
                    data[snapshot, ok.values, :3] = p_flat[i_t]["x"]
                    data[snapshot, ok.values, 3:] = p_flat[i_t]["v"]
                else:
                    i_t = self.particle_tags["particle_index"][ok]
                    data[snapshot, ok, :3] = p_flat[i_t]["x"]
                    data[snapshot, ok, 3:] = p_flat[i_t]["v"]

                if energy:
                    rows = np.flatnonzero(ok.values)
                    p_host = self.interface.particles.read(snapshot, mode="all", halo=0)
                    U = potential.host_potential_at(
                        self.interface.params, p_host["x"], p_host["ok"], data[snapshot, rows, :3]
                    ) + self._disk_potential(data[snapshot, rows, :3], snapshot)
                    E[snapshot, rows] = np.sum(data[snapshot, rows, 3:]**2, axis=1) / 2 + U

        self.particle_tracks = data
        self.particle_indices = indices
        out = dict(xv=data, particle_index=indices, mapping=self.index_to_pos)
        if energy:
            self.particle_energies = E
            self.particle_energies_disk = self.disk is not None
            out["energy"] = E
            out["energy_disk_included"] = self.disk is not None
        np.savez_compressed(write_dir, **out)

    def compute_particle_energies(self, write_dir=None):
        '''
        Specific energies (km^2/s^2) of already-tracked particles, for tracks loaded with set_particle_tracks from a
        particles.npz written before track_clusters saved energies. Same definition as track_clusters(energy=True):
        E = |v|^2 / 2 + potential.host_potential_at, from the tracks' host-centric physical xv (track_clusters'
        default comoving=False). Reads all host particles at every snapshot with a tracked particle.

        Stores self.particle_energies (n_snapshots, n_tracked; NaN where untracked) and, if write_dir is given, saves
        it with particle_index. Returns the array.
        '''
        if self.particle_tracks is None:
            raise ValueError("No particle tracks found. Run track_clusters() or set_particle_tracks() first.")
        xv = self.particle_tracks
        E = np.full(xv.shape[:2], np.nan)
        snaps = np.flatnonzero(np.any(np.isfinite(xv[:, :, 0]), axis=1))
        for snapshot in tqdm(snaps, desc="Computing particle energies..."):
            rows = np.flatnonzero(np.isfinite(xv[snapshot, :, 0]))
            p_host = self.interface.particles.read(snapshot, mode="all", halo=0)
            U = potential.host_potential_at(self.interface.params, p_host["x"], p_host["ok"], xv[snapshot, rows, :3])
            U = U + self._disk_potential(xv[snapshot, rows, :3], snapshot)
            E[snapshot, rows] = np.sum(xv[snapshot, rows, 3:]**2, axis=1) / 2 + U
        self.particle_energies = E
        self.particle_energies_disk = self.disk is not None
        if write_dir is not None:
            np.savez_compressed(write_dir, energy=E, particle_index=self.particle_indices,
                                energy_disk_included=self.disk is not None)
        return E

    def find_unique_particles(self):
        if self.particle_tags is None:
            raise ValueError("No particle tags found. Run generate_clusters() first.")
        
        _p = self.interface.particles.read(len(self.interface.scale_factors)-1, mode="stars", comoving=False)
        sizes = np.array([len(p) for p in _p])
        edges = np.zeros(len(sizes) + 1, int)
        edges[1:] = np.cumsum(sizes)
        starts = edges[:-1]
        
        # flattened index of particles tagged with GCs; explicit int64 so an empty or object-dtype tag table
        # (e.g. read from a header-only realization csv) still indexes `starts`
        halo_index = self.particle_tags["halo_index"].to_numpy(dtype=np.int64)
        nimbus_index = self.particle_tags["nimbus_index"].to_numpy(dtype=np.int64)
        self.particle_tags["particle_index"] = nimbus_index + starts[halo_index]
        return self.particle_tags["particle_index"].unique()

    def compute_cluster_tidal_field(self, potential, write_dir='tidal_field.npz', batch_size=1):
        '''
        Tidal strength along every tracked particle's orbit (100 samples per snapshot from its first snapshot).

        batch_size: number of orbits whose samples are evaluated in one potential.tidal_strength call. Each point is
        evaluated independently, so the result does not depend on it; larger batches give agama's OpenMP threads
        more points per call (useful for many-component subhalo potentials). 1 = one call per orbit.

        Samples where the potential's tidal tensor is not finite (potential.tidal_strength returns NaN, e.g. an orbit
        passing within ~0.03 of a multipole's centre) are filled by linear interpolation in time between the
        track's finite neighbouring samples; each orbit has 100 samples per snapshot, so a lone bad sample changes
        little. A track with no finite sample raises ValueError. The number of filled samples is printed.
        '''
        if self.particle_tracks is None:
            raise ValueError("No particle tracks found. Run track_clusters() first.")

        n_tracks = self.particle_tracks.shape[1]
        _t = [None] * n_tracks
        _st = [None] * n_tracks
        _int_st = [None] * n_tracks

        age_int = self.interface.cosmology.age(1/self.interface.scale_factors - 1) / 0.97779222
        n_filled, n_filled_tracks, r_bad_min = 0, 0, np.inf

        with tqdm(total=n_tracks) as bar:
            for b0 in range(0, n_tracks, max(1, int(batch_size))):
                batch = []
                for k in range(b0, min(n_tracks, b0 + max(1, int(batch_size)))):
                    xv = self.particle_tracks[:, k, :]
                    start_snapshot = np.where(~np.isnan(xv[:, 0]))[0][0]
                    xv = xv[start_snapshot:]

                    if start_snapshot == len(self.interface.scale_factors) - 1:
                        _t[k] = [None]
                        _st[k] = [None]
                        _int_st[k] = 0.0
                        continue

                    spl = [
                        UnivariateSpline(
                            age_int[start_snapshot:], xv[:, i], s=0, k=min(3, len(age_int[start_snapshot:]) - 1)
                        )
                        for i in range(3)
                    ]

                    N_samples = 100 * len(age_int[start_snapshot:]) # sample 100 points per snapshot

                    t_sample = np.linspace(age_int[start_snapshot], age_int[-1], N_samples)
                    x_sample = np.array([spl_i(t_sample) for spl_i in spl]).T
                    batch.append((k, t_sample, x_sample))

                if batch:
                    x_all = np.concatenate([b[2] for b in batch])
                    t_all = np.concatenate([b[1] for b in batch])
                    # t_all is already in Agama time units (age / 0.97779222), the units of potential.ini's timestamps
                    st_all = np.atleast_1d(potential.tidal_strength(x_all, t=t_all)) * 1.0459401725324529
                    off = 0
                    for k, t_sample, x_sample in batch:
                        st_sample = st_all[off:off + len(t_sample)]
                        off += len(t_sample)
                        bad = ~np.isfinite(st_sample)
                        if bad.any():
                            if bad.all():
                                raise ValueError(
                                    f"Tidal strength is non-finite at every sample of track {k} "
                                    f"(particle_index {self.particle_indices[k]})."
                                )
                            st_sample = st_sample.copy()
                            st_sample[bad] = np.interp(t_sample[bad], t_sample[~bad], st_sample[~bad])
                            n_filled += int(bad.sum())
                            n_filled_tracks += 1
                            r_bad = np.linalg.norm(x_sample[bad], axis=1)
                            r_bad_min = min(r_bad_min, float(r_bad.min()))
                        _t[k] = t_sample
                        _st[k] = st_sample
                        spl_st = PchipInterpolator(t_sample, np.sqrt(st_sample)) # root of tidal frequency is `tidal strength`
                        _int_st[k] = spl_st.integrate(t_sample[0], t_sample[-1])
                bar.update(min(n_tracks, b0 + max(1, int(batch_size))) - b0)

        if n_filled:
            print(f"compute_cluster_tidal_field: filled {n_filled} non-finite tidal-strength samples on "
                  f"{n_filled_tracks} track(s) by interpolation in time (closest bad sample at r = {r_bad_min:.3g}).")

        np.savez_compressed(
            write_dir,
            tidal_field=np.array(_st, dtype=object),
            time=np.array(_t, dtype=object),
            integrated_tidal_field=_int_st,
            particle_index=self.particle_indices,
            # marks files written after the 2026-11-06 fix: the potential is evaluated at the sample times in Agama
            # units. Older files evaluated it at time / 0.97779222 (~2.3% late), which misplaces moving subhalo
            # components relative to their clusters.
            potential_time_fixed=True,
            # marks files written after the 2026-11-15 change: tidal_field is the largest extensive eigenvalue
            # (0 where compressive; AgamaPotential.tidal_strength). Older files hold max|eig|.
            tidal_strength_extensive=True,
            # the potential's tidal-tensor RegularizationScheme (potential.py), as JSON; 'null' = none
            regularization=json.dumps(reg.describe() if (reg := getattr(potential, 'regularization', None)) else None),
        )

    def set_spherical_profile(self, sph):
        '''
        Store the halos' spherical (Einasto / NFW) fits as self.spherical_profile (a dict of arrays); the host
        (halo 0) fit is used inside the convergence radius by compute_cluster_circular_tidal_field.

        sph: path to the npz written by SymphonyPotential.spherical_profile(), or the dict it returns.
        '''
        if isinstance(sph, (str, os.PathLike)):
            sph = np.load(sph)
        self.spherical_profile = dict(sph)

    def circular_table(self, snapshot, use_profile=True, n_inner=200, r_inner_min=1e-4):
        '''
        The host's circular-orbit table at one snapshot, as used by compute_cluster_circular_tidal_field:
        (r, E_circ, tidal_strength, r_conv, profile_type), with r increasing and E_circ non-decreasing, or None if
        the snapshot has no usable table.

        Outside the convergence radius r_conv it is the particle table from circular_energy_radius, with the
        table's particles sorted separately in E_circ and in r and matched by rank (so E_circ(r) is monotonic) and
        the tidal strength ordered by r. If use_profile is True and the host has a spherical_profile fit at this
        snapshot, everything at r <= r_conv is instead the fit's (profile_circular): its tidal strength, and its
        E_circ shifted by a constant so that it equals the particle table's (interpolated in log r) at r_conv. The
        fit is sampled on n_inner log-spaced radii from min(r_inner_min, r_conv / 1e3) to r_conv. If the host has
        no fit here, or use_profile is False, the particle table is used at every radius (r_conv and
        profile_type are then NaN and PROFILE_UNTRACKED).
        '''
        j = np.flatnonzero(np.asarray(self.circEr["snapshots"]) == snapshot)
        if len(j) == 0:
            return None
        j = j[0]
        fit = _profile_fit(self.spherical_profile, 0, snapshot) if use_profile else None
        # the strength is recomputed from lambda_r, so files written before the 2026-11-15 change (which stored
        # max(|lambda_r|, |lambda_t|) as tidal_strength) give the extensive strength too
        ts = potential.spherical_extensive_strength(self.circEr["lambda_r"][j])
        extra = None
        if self.disk is not None:
            a = self.interface.scale_factors[snapshot]

            def extra(r):
                m = self.disk.monopole(r, a)
                return m['phi'] + m['k_circ'], m['lambda_r']
        return _circular_table(self.circEr["r"][j], self.circEr["E_circ"][j], ts, fit, n_inner, r_inner_min, extra)

    def compute_cluster_circular_tidal_field(self, write_dir='circular_tidal_field.npz', use_profile=True,
                                             n_inner=200, r_inner_min=1e-4):
        '''
        For each tracked particle at each snapshot, the radius R_c of the circular orbit with the particle's energy,
        and the tidal strength (Gyr^-2) of the host's spherically-averaged potential there.

        Needs particle energies (track_clusters(energy=True) or set_particle_tracks), the host's circular
        energy-radius table (set_circular_energy_radius; SymphonyPotential.circular_energy_radius), whose E_circ
        uses the same potential as the particle energies, and, if use_profile is True, the halos' spherical fits
        (set_spherical_profile; SymphonyPotential.spherical_profile).

        The particle table cannot be trusted inside the convergence radius, so there both E_circ(r) and the tidal
        strength come from the host's Einasto / NFW fit, with the fit's E_circ matched to the particle table at
        r_conv (see circular_table). R_c is interpolated in log r at the particle's E, and the tidal strength in
        log-log at R_c. Energies outside the table are clamped to its innermost / outermost radius. Snapshots the
        table does not cover are NaN; snapshots without a host fit use the particle table at all radii.

        Saves and returns a dict: r_circ, tidal_strength_circ, inside_r_conv (R_c <= r_conv, so both came from the
        fit) (n_snapshots, n_tracked); r_conv, host_profile_type (n_snapshots; NaN / PROFILE_UNTRACKED where the
        fit was not used); time (n_snapshots; Agama units, as in compute_cluster_tidal_field); particle_index.
        '''
        if self.particle_energies is None:
            raise ValueError("No particle energies found. Run track_clusters(energy=True) first.")
        if self.circEr is None:
            raise ValueError("No circular energy-radius table found. Run set_circular_energy_radius() first.")
        if use_profile and self.spherical_profile is None:
            raise ValueError("No spherical profiles found. Run set_spherical_profile() first, "
                             "or pass use_profile=False to use the particle table at every radius.")
        has_disk = self.disk is not None
        if bool(self.circEr.get("disk_included", False)) != has_disk:
            raise ValueError(f"The circular energy table {'lacks' if has_disk else 'includes'} a disc but GChords "
                             f"{'has' if has_disk else 'has no'} disc: use DiskHostPotential.circular_energy_radius "
                             "for a disc host and SymphonyPotential's otherwise.")
        if self.particle_energies_disk is not None and self.particle_energies_disk != has_disk:
            raise ValueError("The particle energies were computed " + ("without" if has_disk else "with") +
                             " the disc; recompute them (compute_particle_energies) with the same disc.")

        E = self.particle_energies
        n_snap = E.shape[0]
        r_circ = np.full(E.shape, np.nan)
        ts_circ = np.full(E.shape, np.nan)
        inside = np.zeros(E.shape, dtype=bool)
        r_conv_snap = np.full(n_snap, np.nan)
        ptype_snap = np.full(n_snap, potential.PROFILE_UNTRACKED, dtype=np.int8)

        for snapshot in tqdm(self.circEr["snapshots"], desc="Finding circular orbit radii..."):
            rows = np.flatnonzero(np.isfinite(E[snapshot]))
            if len(rows) == 0:
                continue
            table = self.circular_table(snapshot, use_profile=use_profile, n_inner=n_inner, r_inner_min=r_inner_min)
            if table is None:
                continue
            r, Ec, ts, r_conv, ptype = table
            log_rc = np.interp(E[snapshot, rows], Ec, np.log(r))
            r_circ[snapshot, rows] = np.exp(log_rc)
            ts_circ[snapshot, rows] = potential.interp_log_or_linear(log_rc, np.log(r), ts)
            r_conv_snap[snapshot], ptype_snap[snapshot] = r_conv, ptype
            if np.isfinite(r_conv):
                inside[snapshot, rows] = r_circ[snapshot, rows] <= r_conv

        time = self.interface.cosmology.age(1 / self.interface.scale_factors - 1) / 0.97779222
        out = dict(r_circ=r_circ, tidal_strength_circ=ts_circ, inside_r_conv=inside, r_conv=r_conv_snap,
                   host_profile_type=ptype_snap, time=time, particle_index=self.particle_indices,
                   tidal_strength_extensive=True)   # 2026-11-15: potential.spherical_extensive_strength
        np.savez_compressed(write_dir, **out)
        self.circular_tidal_field = out
        return out

    def compute_cluster_subhalo_circular_tidal_field(self, potential_dir, host_circular=None,
                                                     write_dir='circular_tidal_field_subhalo.npz', irreversible=True,
                                                     use_profile=True, n_points=50, k_density=32, n_inner=200,
                                                     r_inner_min=1e-4, min_particles=None, n_workers=1):
        '''
        Circular-orbit tidal strength with each cluster's own subhalo while it is bound to it, for runs whose
        potential has subhalo components (SymphonyPotential.construct_potential_subhalo). At snapshots where the
        cluster is not bound to a subhalo the host value (compute_cluster_circular_tidal_field) is kept.

        Ownership. A cluster's star particle is one of its halo's symlib particles (the first entries of the halo's
        mode='all' list are its star particles), so the subhalo it is bound to at a snapshot is found with
        potential.subhalo_ownership -- the rule construct_potential_subhalo used for the same particle: bound
        (is_bound) to a tracked subhalo inside the host, the subhalo with the fewest bound particles if nested. The
        cluster is owned by that subhalo only if the potential has a component for it at that snapshot
        (potential_dir/subhalos/halo_<i>/snap_<k>.ini); otherwise its particle was in the host's multipole and the
        host value is used. symlib dithers its quantised positions with numpy's global RNG on every read, so
        particles with binding energy within the dither of zero can be assigned differently than in the build.

        irreversible: once a cluster that has been bound to a subhalo is in the host (stripped, or its subhalo lost
            its potential), it stays in the host, so ownership does not flicker for clusters near E = 0. Clusters
            that were bound again after that ('recaptured') are counted in the output.

        Circular orbit about the subhalo. The cluster's energy is its binding energy E_sub from is_bound's last
        pass (velocity relative to the subhalo's Rockstar velocity, symlib.profile_info potential of the subhalo's
        bound particles), so E_sub < 0 for every owned cluster. The subhalo's table uses the same potential:
        potential.circular_table_from_particles on its particles (n_points log-spaced target radii between its
        innermost and outermost bound particle, k_density neighbours for rho), with its spherical_profile fit
        (set_spherical_profile, if use_profile) inside r_conv, as for the host (circular_table). The fit is to the
        subhalo's valid symlib particles, bound or not, as in SymphonyPotential.spherical_profile. R_c is
        interpolated in log r at E_sub and the tidal strength in log-log at R_c; energies outside the table are
        clamped (counted in 'clamped_sub'). The l = 0 (spherical) potential is used for any subhalo model, as the
        host's table is spherical for its multipole.

        host_circular: compute_cluster_circular_tidal_field's output (dict or npz path); defaults to
            self.circular_tidal_field.
        min_particles: subhalo_ownership's n_min; defaults to potential_dir/subhalo_model.json's min_particles.

        Saves and returns a dict with the keys of compute_cluster_circular_tidal_field -- r_circ, tidal_strength_circ,
        inside_r_conv (n_snapshots, n_tracked), in which owned cells hold the subhalo values (r_circ then about the
        subhalo centre), r_conv, host_profile_type, time, particle_index -- so compute_cluster_masses can use it as
        circular_tidal_data unchanged, plus:
            owner          (n_snapshots, n_tracked) int: subhalo used (0 = host, -1 untracked), after irreversible
            owner_rule     the same before irreversible is applied
            E_sub, r_circ_sub, tidal_strength_circ_sub, clamped_sub   subhalo values where owner_rule > 0, else NaN
            r_circ_host, tidal_strength_circ_host                     the host values at every cell
            n_recaptured_particles, n_recaptured_cells, n_bound_no_potential (cells bound by the rule to a subhalo
            without a potential at that snapshot)
        '''
        import json
        if self.particle_tracks is None:
            raise ValueError("No particle tracks found. Run track_clusters() or set_particle_tracks() first.")
        host = host_circular if host_circular is not None else self.circular_tidal_field
        if host is None:
            raise ValueError("No host circular tidal field: run compute_cluster_circular_tidal_field() first.")
        if isinstance(host, (str, os.PathLike)):
            host = dict(np.load(host))
        if not ("tidal_strength_extensive" in host and np.all(host["tidal_strength_extensive"])):
            raise ValueError("host_circular predates the 2026-11-15 extensive tidal strength (it used max(|lambda_r|, "
                             "|lambda_t|)); recompute it with compute_cluster_circular_tidal_field() first.")
        if not np.array_equal(np.asarray(host["particle_index"]), self.particle_indices):
            raise ValueError("host_circular lists different particles than the particle tracks.")
        if use_profile and self.spherical_profile is None:
            raise ValueError("No spherical profiles found. Run set_spherical_profile() first, or use_profile=False.")
        if min_particles is None:
            with open(os.path.join(potential_dir, 'subhalo_model.json')) as f:
                min_particles = int(json.load(f)['subhalo_model']['min_particles'])
        sub_files = potential.SymphonyPotential._subhalo_snapshot_files(os.path.join(potential_dir, 'subhalos'))
        has_pot = {(int(os.path.basename(os.path.dirname(p))[5:]), k) for k, p in sub_files}
        if not has_pot:
            raise ValueError(f"{potential_dir} has no subhalo potential components.")

        xv = self.particle_tracks
        n_snap, n_tr = xv.shape[:2]
        # (halo, position in the halo's particle list) of each tracked particle
        tags = self.particle_tags.drop_duplicates(subset="particle_index").set_index("particle_index")
        tags = tags.loc[self.particle_indices]
        t_halo = tags["halo_index"].to_numpy(dtype=np.int64)
        t_j = tags["nimbus_index"].to_numpy(dtype=np.int64)

        si = self.interface
        rs, params, mp = si.rs, si.params, si.mp
        first_infall = np.asarray(si.hist['first_infall_snap'])
        sph = self.spherical_profile if use_profile else None
        snaps = np.flatnonzero(np.any(np.isfinite(xv[:, :, 0]), axis=1))

        def one_snapshot(s):
            rows = np.flatnonzero(np.isfinite(xv[s, :, 0]))
            p_all = si.particles.read(int(s), mode='all')
            ids = np.array([p_all[h]['id'][j] for h, j in zip(t_halo[rows], t_j[rows])], dtype=np.int64)
            # the tracked positions must be these particles' (up to symlib's position dither)
            x_now = np.array([p_all[h]['x'][j] for h, j in zip(t_halo[rows], t_j[rows])])
            dx = np.nanmax(np.abs(x_now - xv[s, rows, :3])) if len(rows) else 0.0
            if not dx < 1e-2 * max(1.0, float(np.nanmax(np.abs(xv[s, rows, :3])))):
                raise ValueError(f"snapshot {s}: tracked positions differ from the particles' by {dx:.3g} kpc.")
            own = potential.subhalo_ownership(p_all, rs, first_infall, s, params, min_particles, only_ids=ids,
                                              keep_state=True)
            res = dict(s=s, rows=rows, owner=np.zeros(len(rows), dtype=np.int32), E=np.full(len(rows), np.nan),
                       rc=np.full(len(rows), np.nan), ts=np.full(len(rows), np.nan),
                       inside=np.zeros(len(rows), dtype=bool), clamped=np.zeros(len(rows), dtype=bool),
                       n_no_pot=0)
            if not len(own['ids']):
                return res
            pos = np.searchsorted(own['ids'], ids)
            pos = np.clip(pos, 0, len(own['ids']) - 1)
            hit = own['ids'][pos] == ids
            for i in np.unique(own['owner'][pos[hit]]):
                m = hit & (own['owner'][pos] == i)
                if (int(i), int(s)) not in has_pot:
                    res['n_no_pot'] += int(m.sum())
                    continue
                st = own['state'][i]
                rb = st['r'][st['ok'] & (st['r'] > 0)]
                r_target = np.logspace(np.log10(rb.min()), np.log10(rb.max()), n_points)
                tab = potential.circular_table_from_particles(st['r'], st['U'], st['E'], st['ok_used'], mp, r_target,
                                                              spacing='log', k_density=k_density)
                table = None if tab is None else _circular_table(
                    tab['r'], tab['E_circ'], tab['tidal_strength'],
                    _profile_fit(sph, int(i), int(s)) if sph is not None else None, n_inner, r_inner_min)
                if table is None:
                    res['n_no_pot'] += int(m.sum())
                    continue
                r, Ec, ts, r_conv, _ = table
                E = own['E'][pos[m]]
                log_rc = np.interp(E, Ec, np.log(r))
                res['owner'][m] = i
                res['E'][m] = E
                res['rc'][m] = np.exp(log_rc)
                res['ts'][m] = potential.interp_log_or_linear(log_rc, np.log(r), ts)
                res['inside'][m] = np.isfinite(r_conv) & (res['rc'][m] <= r_conv)
                res['clamped'][m] = (E < Ec[0]) | (E > Ec[-1])
            return res

        from gchords.parallel import run_chunked
        chunks = run_chunked(lambda c: [one_snapshot(s) for s in c], snaps, n_workers=n_workers, chunk_size=1,
                             desc=f"Subhalo circular orbits ({n_workers} workers)...")

        owner_rule = np.full((n_snap, n_tr), -1, dtype=np.int32)
        E_sub, rc_sub, ts_sub = (np.full((n_snap, n_tr), np.nan) for _ in range(3))
        inside_sub = np.zeros((n_snap, n_tr), dtype=bool)
        clamped = np.zeros((n_snap, n_tr), dtype=bool)
        n_no_pot = 0
        for res in (r for c in chunks for r in c):
            s, rows = res['s'], res['rows']
            owner_rule[s, rows] = res['owner']
            E_sub[s, rows], rc_sub[s, rows], ts_sub[s, rows] = res['E'], res['rc'], res['ts']
            inside_sub[s, rows], clamped[s, rows] = res['inside'], res['clamped']
            n_no_pot += res['n_no_pot']

        # stripping: the first snapshot in the host after having been bound to a subhalo
        bound = owner_rule > 0
        stripped = (np.cumsum(bound, axis=0) > 0) & (owner_rule == 0)
        first_strip = np.where(stripped.any(axis=0), stripped.argmax(axis=0), n_snap)
        after = np.arange(n_snap)[:, None] >= first_strip[None, :]
        recaptured = after & bound
        owner = np.where(recaptured, 0, owner_rule) if irreversible else owner_rule.copy()

        use = owner > 0
        r_circ = np.where(use, rc_sub, host["r_circ"])
        ts_circ = np.where(use, ts_sub, host["tidal_strength_circ"])
        inside = np.where(use, inside_sub, host["inside_r_conv"])
        out = dict(r_circ=r_circ, tidal_strength_circ=ts_circ, inside_r_conv=inside, r_conv=host["r_conv"],
                   host_profile_type=host["host_profile_type"], time=host["time"],
                   particle_index=self.particle_indices, owner=owner, owner_rule=owner_rule, E_sub=E_sub,
                   r_circ_sub=rc_sub, tidal_strength_circ_sub=ts_sub, clamped_sub=clamped,
                   r_circ_host=host["r_circ"], tidal_strength_circ_host=host["tidal_strength_circ"],
                   n_recaptured_particles=int(recaptured.any(axis=0).sum()), n_recaptured_cells=int(recaptured.sum()),
                   n_bound_no_potential=int(n_no_pot), irreversible=irreversible, min_particles=min_particles)
        n_owned = int(use.sum())
        print(f"compute_cluster_subhalo_circular_tidal_field: {n_owned} of {int((owner >= 0).sum())} tracked cells "
              f"({int(use.any(axis=0).sum())} of {n_tr} particles) use a subhalo circular orbit; "
              f"{int(clamped[use].sum())} clamped to the table; {out['n_recaptured_particles']} particles recaptured "
              f"after stripping ({out['n_recaptured_cells']} cells"
              f"{', kept in the host' if irreversible else ''}); {n_no_pot} cells bound to a subhalo without a "
              f"potential component.")
        out['tidal_strength_extensive'] = True
        np.savez_compressed(write_dir, **out)
        self.circular_tidal_field = out
        return out

    def compute_cluster_circular_radius_samples(self, tidal_data, circular_tidal_data=None,
                                                write_dir='circular_radius_samples.npz'):
        '''circular_radius_samples (module function), with circular_tidal_data defaulting to
        self.circular_tidal_field: R_c(E, t) and its tidal strength on every orbit sample of tidal_data.'''
        circ = circular_tidal_data if circular_tidal_data is not None else self.circular_tidal_field
        if circ is None:
            raise ValueError("No circular tidal field: run compute_cluster_circular_tidal_field() first.")
        return circular_radius_samples(tidal_data, circ, write_dir=write_dir)

    def compute_cluster_masses(self, tidal_data, mass_loss_model, write_dir='particles_evolved.csv', integrated=False,
                               circular_tidal_data=None, n_workers=1):
        '''
        Compute the evolved masses of star clusters over time

        integrated: if True, `st` is time-integrated tidal strength and passes the MassLossModel `integrated` flag.
        circular_tidal_data: output of compute_cluster_circular_tidal_field (dict or npz), needed by mass loss
            models with requires_circular_tidal_field (e.g. CircularOrbitMassLossModel); defaults to the one
            computed in this session.
        n_workers: with integrated=False, evolve the clusters in chunks on this many forked worker processes
            (gchords.parallel.run_chunked). Each cluster is integrated independently, so the masses do not depend
            on it. 1 = the serial loop.
        '''
        needs_circ = getattr(mass_loss_model, "requires_circular_tidal_field", False)
        if needs_circ:
            if integrated:
                raise ValueError("integrated=True is not available for models that need the circular tidal field.")
            circ = circular_tidal_data if circular_tidal_data is not None else getattr(self, "circular_tidal_field", None)
            if circ is None:
                raise ValueError("This mass loss model needs circular_tidal_data "
                                 "(run compute_cluster_circular_tidal_field() first).")
            circ_t = np.asarray(circ["time"])
            circ_ts = np.asarray(circ["tidal_strength_circ"])

        self.particle_tags["evolved_mass"] = np.zeros(len(self.particle_tags))

        if integrated:
            # integrated_tidal_field has one entry per particle track (as tidal_field/time do), while particle_tags
            # has one row per cluster and several clusters can share a tagged particle: map tracks onto clusters.
            # (Before 2026-11-15 the per-track array was passed as is, which raised a shape mismatch or, if the
            # lengths happened to match, silently gave clusters the wrong tidal histories.)
            st_track = np.asarray(tidal_data["integrated_tidal_field"], dtype=float)
            pos_of = np.array([self.index_to_pos[p] for p in self.particle_tags["particle_index"].values], dtype=int)
            if len(st_track) <= (pos_of.max() if len(pos_of) else -1):
                raise ValueError(f"integrated_tidal_field has {len(st_track)} tracks but particle_tags refers to "
                                 f"track {pos_of.max()}; tidal_data does not match these particle tracks.")
            st = st_track[pos_of]
            self.particle_tags["evolved_mass"] = mass_loss_model.evolve_mass(initial_mass=self.particle_tags["gc_mass"].values, time=0.0, tidal_strength=st, integrated=True)
        elif n_workers > 1:
            t = tidal_data["time"]
            st = tidal_data["tidal_field"]
            pos_of = [self.index_to_pos[p] for p in self.particle_tags["particle_index"].values]
            m0 = self.particle_tags["gc_mass"].values

            def evolve_chunk(rows):
                out = []
                for i in rows:
                    t_i, st_i = t[pos_of[i]], st[pos_of[i]]
                    if len(t_i) < 2:
                        # untracked cluster: no mass loss, as in the serial loop below
                        out.append(m0[i])
                        continue
                    extra = {}
                    if needs_circ:
                        extra = dict(circular_time=circ_t, circular_tidal_strength=circ_ts[:, pos_of[i]])
                    out.append(mass_loss_model.evolve_mass(initial_mass=m0[i], time=t_i, tidal_strength=st_i,
                                                           integrated=False, **extra))
                return out

            from gchords.parallel import run_chunked
            chunks = run_chunked(evolve_chunk, range(len(self.particle_tags)), n_workers=n_workers,
                                 desc=f"Numerically evolving cluster masses ({n_workers} workers, chunks)...")
            self.particle_tags["evolved_mass"] = np.array([m for c in chunks for m in c], dtype=float)
        else:
            t = tidal_data["time"]
            st = tidal_data["tidal_field"]
            for i in tqdm(range(len(self.particle_tags)), desc="Numerically evolving cluster masses..."):
                # get the time and tidal strength for this particle's track
                t_i = t[self.index_to_pos[self.particle_tags["particle_index"].values[i]]]
                st_i = st[self.index_to_pos[self.particle_tags["particle_index"].values[i]]]
                if len(t_i) < 2:
                    # untracked cluster (particle track starts only at the final snapshot,
                    # see compute_cluster_tidal_field's skip-branch) -- no tidal history to
                    # interpolate against, so treat as no mass loss, matching the
                    # integrated=True path's `_int_st.append(0.0)` sentinel.
                    self.particle_tags["evolved_mass"].values[i] = self.particle_tags["gc_mass"].values[i]
                    continue
                extra = {}
                if needs_circ:
                    pos = self.index_to_pos[self.particle_tags["particle_index"].values[i]]
                    extra = dict(circular_time=circ_t, circular_tidal_strength=circ_ts[:, pos])
                self.particle_tags["evolved_mass"].values[i] = mass_loss_model.evolve_mass(initial_mass=self.particle_tags["gc_mass"].values[i], time=t_i, tidal_strength=st_i, integrated=False, **extra)

        self.add_surface_brightness()
        self.particle_tags.to_csv(write_dir, index=False)

        if self.pool_files is not None:
            self.write_to_pool(xv=False)

        return self.particle_tags['evolved_mass'].values

    def add_surface_brightness(self):
        '''
        Add mean_sb_v, the present-day mean V-band surface brightness inside the projected half-light radius
        [mag/arcsec^2, no extinction], as the last column of particle_tags. Each cluster keeps its initial M/L.
        Fully disrupted clusters get inf. Tags without gc_rhalf (made before GC sizes were added) are left as is.
        '''
        tags = self.particle_tags
        if "gc_rhalf" not in tags.columns:
            print("No gc_rhalf in particle_tags: mean_sb_v is not computed.")
            return
        luminosity = tags["evolved_mass"].values * tags["gc_lum"].values / tags["gc_mass"].values
        tags["mean_sb_v"] = self.size_model.profile.mean_surface_brightness(tags["gc_rhalf"].values, luminosity)

    def check_consistency(
        self,
        particles_npz='particles.npz',
        tidal_field_npz='tidal_field.npz',
        particle_tags=None,
        evolved_csv=None,
        raise_on_failure=True,
    ):
        '''
        Validate that particle_tags, particles.npz (orbits), tidal_field.npz
        (tidal history), and (optionally) an evolved-mass csv all refer to
        the same set of particles in the same order.

        particle_tags: optional DataFrame (e.g. a fresh concat of the
            per-realization CSVs) to check row-for-row against
            self.particle_tags. Skipped if None.
        evolved_csv: optional path to a compute_cluster_masses() output csv
            to check for traceability back to particles.npz. Skipped if None.
        raise_on_failure: if True (default), raises ValueError listing every
            failed check. If False, returns the list of failure strings
            instead (empty list if everything passed).
        '''
        if self.particle_tags is None:
            raise ValueError("No particle tags found. Run generate_clusters() first.")

        failures = []
        n_checks = [0]

        def _check(name, ok, detail=None):
            n_checks[0] += 1
            print(f"[check_consistency] {name}: {'PASS' if ok else 'FAIL'}")
            if not ok:
                failures.append(detail if detail is not None else name)

        # 1. row count: concatenated CSVs vs particle_tags
        if particle_tags is not None:
            ok = len(particle_tags) == len(self.particle_tags)
            _check(
                "row count (supplied particle_tags vs self.particle_tags)",
                ok,
                f"Row count mismatch: supplied particle_tags has {len(particle_tags)} rows, "
                f"self.particle_tags has {len(self.particle_tags)} rows.",
            )

        particles_data = np.load(particles_npz, allow_pickle=True)
        tidal_data = np.load(tidal_field_npz, allow_pickle=True)

        npz_particle_index = particles_data["particle_index"]
        mapping = particles_data["mapping"].item()

        # 2. orphaned tags: every particle_index in particle_tags must be tracked
        tag_idx = set(self.particle_tags["particle_index"].unique().tolist())
        npz_idx = set(npz_particle_index.tolist())
        orphans = tag_idx - npz_idx
        _check(
            "orphaned particle_index (particle_tags vs particles.npz)",
            not orphans,
            f"{len(orphans)} particle_index value(s) in particle_tags are missing from "
            f"particles.npz's particle_index (e.g. {sorted(orphans)[:10]}).",
        )

        # 3. particles.npz internal self-consistency: mapping vs particle_index array
        mapping_mismatches = [
            (idx, pos) for idx, pos in mapping.items()
            if pos >= len(npz_particle_index) or npz_particle_index[pos] != idx
        ]
        ok = (not mapping_mismatches) and (len(mapping) == len(npz_particle_index))
        _check(
            "particles.npz mapping vs particle_index self-consistency",
            ok,
            f"particles.npz mapping is inconsistent with its particle_index array: "
            f"{len(mapping_mismatches)} mismatched entries (e.g. {mapping_mismatches[:10]}), "
            f"len(mapping)={len(mapping)} vs len(particle_index)={len(npz_particle_index)}.",
        )

        # 4. row-count match: tidal_field.npz arrays vs particles.npz particle_index count
        n_expected = len(npz_particle_index)
        counts = {
            "tidal_field": len(tidal_data["tidal_field"]),
            "time": len(tidal_data["time"]),
            "integrated_tidal_field": len(tidal_data["integrated_tidal_field"]),
        }
        ok = all(c == n_expected for c in counts.values())
        _check(
            "tidal_field.npz row counts vs particles.npz particle_index count",
            ok,
            f"tidal_field.npz array lengths {counts} do not all match "
            f"particles.npz's particle_index count ({n_expected}).",
        )

        # 5. row identity/order between tidal_field.npz and particles.npz
        if "particle_index" in tidal_data.files:
            ok = np.array_equal(tidal_data["particle_index"], npz_particle_index)
            _check(
                "tidal_field.npz particle_index matches particles.npz particle_index (order+identity)",
                ok,
                "tidal_field.npz's particle_index array does not match particles.npz's "
                "particle_index array element-wise -- the two files are misaligned.",
            )
        else:
            print(
                "[check_consistency] WARNING: tidal_field.npz has no 'particle_index' key "
                "(older file format) -- only row counts were verified (check 4); row order/identity "
                "cannot be confirmed. Re-run compute_cluster_tidal_field() to get a self-describing file."
            )

        # 6. per-particle shape sanity inside tidal_field.npz
        shape_mismatches = [
            i for i in range(len(tidal_data["time"]))
            if len(tidal_data["time"][i]) != len(tidal_data["tidal_field"][i])
        ]
        _check(
            "tidal_field.npz per-particle time/tidal_field shape match",
            not shape_mismatches,
            f"{len(shape_mismatches)} particle(s) have mismatched time/tidal_field lengths "
            f"(e.g. indices {shape_mismatches[:10]}).",
        )

        # 7. evolved-output traceability
        if evolved_csv is not None:
            evolved_df = pd.read_csv(evolved_csv)
            ok = len(evolved_df) == len(self.particle_tags)
            _check(
                "evolved csv row count vs self.particle_tags",
                ok,
                f"{evolved_csv} has {len(evolved_df)} rows, self.particle_tags has "
                f"{len(self.particle_tags)} rows.",
            )

            evolved_orphans = set(evolved_df["particle_index"].unique().tolist()) - set(mapping.keys())
            _check(
                "evolved csv particle_index all present in particles.npz mapping",
                not evolved_orphans,
                f"{len(evolved_orphans)} particle_index value(s) in {evolved_csv} are missing "
                f"from particles.npz's mapping (e.g. {sorted(evolved_orphans)[:10]}).",
            )

        print(f"[check_consistency] {n_checks[0] - len(failures)}/{n_checks[0]} checks passed.")

        if failures and raise_on_failure:
            raise ValueError(
                "check_consistency() found the following issue(s):\n- " + "\n- ".join(failures)
            )
        return failures

    def apply_selection_function(self, selection_function, write_dir='particles_selected.csv'):
        if self.particle_tags is None:
            raise ValueError("No particle tags found. Run generate_clusters() first.")
        
        if self.particle_tracks is None:
            raise ValueError("No particle tracks found. Run track_clusters() first.")
        
        x_obs = selection_function.x_obs
        v_obs = selection_function.v_obs
        selected = selection_function.select_particles((x_obs, v_obs))