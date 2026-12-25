'''
Time-dependent analytic disc potentials added to a host's particle (multipole) potential.

A DiskModel is an axisymmetric potential made of agama components (e.g. Miyamoto-Nagai discs and a Hernquist bulge)
whose axis is fixed in the simulation box and whose mass and size change with time as one self-similar family:

    Phi_disk(x, t) = m(t) / l(t) * Phi_ref(R^T x / l(t)),

where Phi_ref is the sum of the reference components (DiskModel.components), R rotates the disc's z axis onto the
unit vector DiskModel.normal, and m(t), l(t) are the mass and length scale factors of DiskModel.scale_factors(a).
This is exactly agama's 'orientation' and time-dependent 'scale' modifiers, so the disc can be written into a
potential.ini (DiskModel.ini_sections) next to the evolving multipole of the dark matter and evaluated with the same
times. Times are in agama units (cosmic age / 0.97779222 Gyr), as in potential.ini.

The circular-orbit mass-loss model works with spherical potentials, so DiskModel.monopole gives the disc's exact
spherical average (angle-averaged potential and its first two radial derivatives) for adding to those tables.

Subclasses implement components() and scale_factors(a). EDENDisk is the analytic disc of the EDEN zoom-ins
(arXiv:2408.01487, code https://github.com/Bulk826R/EDEN).
'''
import json
import os
import re
from abc import ABC, abstractmethod

import numpy as np
import agama

agama.setUnits(length=1.0, mass=1.0, velocity=1.0)

AGAMA_TIME_GYR = 0.97779222


def euler_angles_for_axis(n):
    '''
    agama 'orientation' Euler angles (alpha, beta, gamma) that place a model's intrinsic z axis along the unit vector
    n of the external frame: beta = arccos(n_z), alpha = atan2(n_x, -n_y), gamma = 0 (agama's z-x-z convention; the
    intrinsic z axis maps to (sin b sin a, -sin b cos a, cos b)). gamma only spins the model about its own axis, which
    does not matter for an axisymmetric disc.
    '''
    n = np.asarray(n, dtype=float)
    n = n / np.linalg.norm(n)
    return np.array([np.arctan2(n[0], -n[1]), np.arccos(np.clip(n[2], -1.0, 1.0)), 0.0])


def disk_frame(n):
    '''
    Rotation matrix with rows (e1, e2, n): x_disk = x_box @ R.T. e1 is the box x axis projected onto the disc plane
    (the box y axis if n is along x), e2 = n x e1.
    '''
    n = np.asarray(n, dtype=float)
    n = n / np.linalg.norm(n)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.99 else np.array([0.0, 1.0, 0.0])
    e1 = ref - (ref @ n) * n
    e1 /= np.linalg.norm(e1)
    return np.array([e1, np.cross(n, e1), n])


class DiskModel(ABC):
    '''
    A time-dependent axisymmetric disc potential (see the module docstring).

    normal: the disc axis in the simulation box frame (any length; normalised here). The disc is centred on the
        origin of the coordinates it is evaluated in (for gchords, the host's Rockstar centre).
    '''

    def __init__(self, normal):
        self.normal = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
        self._monopole_table = None

    @abstractmethod
    def components(self):
        '''Reference components: a list of dicts of agama Potential parameters (type, mass, scaleRadius, ...).'''

    @abstractmethod
    def scale_factors(self, a):
        '''(m, l): mass and length scale factors of the reference components at scale factors a (arrays).'''

    def scale_grid(self):
        '''
        Scale factors at which the scale table is tabulated. agama interpolates the table with cubic Hermite splines,
        so it must be dense wherever m(a) or l(a) has a kink. Default: 600 points log-spaced in a from 0.01 to 1.05.
        '''
        return np.geomspace(0.01, 1.05, 600)

    def describe(self):
        return dict(type=type(self).__name__, normal=self.normal.tolist(), components=self.components())

    # -- agama objects ------------------------------------------------------------------------------------------------
    def orientation(self):
        return euler_angles_for_axis(self.normal)

    def reference_potential(self, oriented=False):
        '''The reference components (m = l = 1) as one agama Potential, in the disc frame unless oriented is True.'''
        comps = [agama.Potential(**c) for c in self.components()]
        pot = agama.Potential(*comps) if len(comps) > 1 else comps[0]
        if oriented:
            pot = agama.Potential(potential=pot, orientation=self.orientation())
        return pot

    def scale_table(self, cosmology):
        '''
        (n, 3) array of (t, m, l), with t in agama time units (colossus cosmology.age(z) / 0.97779222) on
        scale_grid(). Rows are in increasing t.
        '''
        a = np.asarray(self.scale_grid(), dtype=float)
        m, l = (np.broadcast_to(np.asarray(q, dtype=float), a.shape) for q in self.scale_factors(a))
        t = cosmology.age(1 / a - 1) / AGAMA_TIME_GYR
        order = np.argsort(t)
        return np.column_stack([t[order], m[order], l[order]])

    def potential(self, cosmology):
        '''The time-dependent disc as an agama Potential (oriented and scaled), for evaluation with t=...'''
        tab = self.scale_table(cosmology)
        comps = [agama.Potential(**c) for c in self.components()]
        return agama.Potential(*[agama.Potential(potential=c, orientation=self.orientation(), scale=tab)
                                 for c in comps])

    def scale_table_text(self, cosmology):
        '''The scale table as the text of a file agama reads with scale=<file>.'''
        rows = ['# t [agama time units]  mass_scale  length_scale']
        rows += [f'{t:.10g} {m:.10g} {l:.10g}' for t, m, l in self.scale_table(cosmology)]
        return '\n'.join(rows) + '\n'

    def ini_sections(self, prefix='disk', table_name='disk_scale.txt'):
        '''
        potential.ini text of one [Potential <prefix>_<i>] section per component, each with the disc orientation and
        scale=table_name (the file of scale_table_text, relative to the ini file, as for subhalo centres).
        '''
        o = ','.join(f'{q:.12g}' for q in self.orientation())
        lines = []
        for i, c in enumerate(self.components()):
            lines.append(f'[Potential {prefix}_{i}]')
            lines += [f'{k}={v}' for k, v in c.items()]
            lines += [f'orientation={o}', f'scale={table_name}', '']
        return '\n'.join(lines)

    # -- spherical average --------------------------------------------------------------------------------------------
    def _reference_monopole(self, n_r=600, s_min=1e-5, s_max=1e5, n_mu=128):
        '''
        Angle average of the reference potential on a log grid of radii s: Phi0(s), dPhi0/ds and d2Phi0/ds2, from
        Gauss-Legendre quadrature in mu = cos(theta) on [0, 1] (the disc is symmetric under z -> -z), whose nodes
        cluster at mu = 0 where a thin disc varies fastest. dPhi0/ds is the average radial derivative, d2Phi0/ds2
        the average of r.H.r (H the Hessian), both from agama.
        '''
        if self._monopole_table is not None:
            return self._monopole_table
        pot = self.reference_potential()
        s = np.geomspace(s_min, s_max, n_r)
        mu, w = np.polynomial.legendre.leggauss(n_mu)
        mu, w = 0.5 * (mu + 1), 0.5 * w       # [0, 1], weights sum to 1
        S, MU = np.meshgrid(s, mu, indexing='ij')
        sin = np.sqrt(1 - MU**2)
        rhat = np.column_stack([sin.ravel(), np.zeros(S.size), MU.ravel()])
        xyz = rhat * S.ravel()[:, None]
        phi, acc, der = pot.eval(xyz, pot=True, acc=True, der=True)
        dphi = -np.sum(acc * rhat, axis=1)                    # dPhi/dr = -a.r_hat
        # agama der = -Hessian as (xx, yy, zz, xy, yz, zx); r_hat has y = 0
        hrr = -(der[:, 0] * rhat[:, 0]**2 + der[:, 2] * rhat[:, 2]**2 + 2 * der[:, 5] * rhat[:, 0] * rhat[:, 2])
        avg = lambda q: (q.reshape(S.shape) * w[None, :]).sum(axis=1)
        from scipy.interpolate import CubicSpline
        ls = np.log(s)
        # cubic splines in ln s of s * Phi0, s^2 dPhi0/ds and s^3 d2Phi0/ds2, which vary slowly (-> constants at
        # large s for a finite mass)
        self._monopole_table = (ls, CubicSpline(ls, s * avg(phi)), CubicSpline(ls, s**2 * avg(dphi)),
                                CubicSpline(ls, s**3 * avg(hrr)))
        return self._monopole_table

    def monopole(self, r, a):
        '''
        Spherical average of the disc at radii r (physical kpc) and scale factor(s) a (scalar or broadcastable to r).
        Returns a dict of arrays: phi (km^2/s^2), dphi = dPhi0/dr, d2phi = d2Phi0/dr2 ((km/s/kpc)^2), and the
        derived spherical quantities m_enc = r^2 dPhi0/dr / G (the disc mass inside r, Msun), k_circ = r dPhi0/dr / 2
        (its contribution to v_c^2 / 2), lambda_r = d2Phi0/dr2 and lambda_t = dPhi0/dr / r (its contributions to the
        radial and tangential Hessian eigenvalues of the spherical potential).
        '''
        r = np.asarray(r, dtype=float)
        m, l = (np.asarray(q, dtype=float) for q in self.scale_factors(np.asarray(a, dtype=float)))
        m, l = np.broadcast_arrays(m, l, r)[:2]
        ls, p0, d1, d2 = self._reference_monopole()
        out = dict(phi=np.zeros(r.shape), dphi=np.zeros(r.shape), d2phi=np.zeros(r.shape))
        on = (m > 0) & (r > 0) & np.isfinite(r)
        if np.any(on):
            s = np.log(r[on] / l[on])
            if np.any((s < ls[0]) | (s > ls[-1])):
                raise ValueError('radius outside the tabulated monopole range')
            sv = np.exp(s)
            out['phi'][on] = m[on] / l[on] * p0(s) / sv
            out['dphi'][on] = m[on] / l[on]**2 * d1(s) / sv**2
            out['d2phi'][on] = m[on] / l[on]**3 * d2(s) / sv**3
        with np.errstate(divide='ignore', invalid='ignore'):
            out['m_enc'] = r**2 * out['dphi'] / agama.G
            out['k_circ'] = r * out['dphi'] / 2
            out['lambda_t'] = np.where(r > 0, out['dphi'] / r, 0.0)
        out['lambda_r'] = out['d2phi']
        return out


class EDENDisk(DiskModel):
    '''
    The analytic disc of the EDEN Milky Way zoom-ins (EDEN gravtree.c AccRz, the default branch):

        stellar disc  Miyamoto-Nagai  M = 4.1 / 6.86 M*(z)   a = 2.5 kpc   b = 0.35 kpc
        gas disc      Miyamoto-Nagai  M = 1.86 / 6.86 M*(z)  a = 7 kpc     b = 0.084 kpc
        bulge         Hernquist       M = 0.9 / 6.86 M*(z)   r_b = 0.5 kpc

    with all sizes scaled by (1 + z)^-0.72 (physical; the code's (1 + z)^0.28 is comoving) and
    M*(z) = halo_norm * 10^interp(z, um_sfh/Halo<id>_Z.txt, um_sfh/Halo<id>_Mstar.txt) (UniverseMachine, linear in
    log M* against z, as EDEN disk_mass.c Ms_UM). The force is ramped on linearly in a from start_a to force_a
    (zero before start_a). The axis is the fixed HALO_J of the props file.

    The EDEN code centres the disc on a sink particle (a star particle placed at the halo centre at start_a), which
    symlib's DM particle tracks do not contain; here it is centred on the coordinate origin (the host centre). The
    paper reports the sink stays within ~0.1 kpc of the halo centre.

    Only the fiducial EDEN runs are supported (halo_norm = 1, the props default); the x2.5-disc ('_m') and
    NeutralUniverseMachine gas-disc ('_gas') variants are not implemented.
    '''
    FRACTIONS = dict(stellar=4.1 / 6.86, gas=1.86 / 6.86, bulge=0.9 / 6.86)
    SIZES = dict(stellar=(2.5, 0.35), gas=(7.0, 0.084), bulge=0.5)
    SIZE_EXPONENT = -0.72

    def __init__(self, normal, z_table, log_mstar_table, start_a, force_a, halo_norm=1.0, meta=None):
        super().__init__(normal)
        z_table = np.asarray(z_table, dtype=float)
        order = np.argsort(z_table)
        self.z_table = z_table[order]
        self.log_mstar_table = np.asarray(log_mstar_table, dtype=float)[order]
        self.start_a, self.force_a, self.halo_norm = float(start_a), float(force_a), float(halo_norm)
        self.mstar0 = self.halo_norm * 10 ** np.interp(0.0, self.z_table, self.log_mstar_table)
        self.meta = meta or {}

    @classmethod
    def from_eden_dir(cls, eden_dir, halo, resolution='8K'):
        '''
        Reads props/halo_props_<num>_<resolution>.h and um_sfh/Halo<HALO_ID>_{Z,Mstar}.txt of an EDEN code checkout
        (https://github.com/Bulk826R/EDEN). halo: 'Halo023', '023' or 23 (base runs only).
        '''
        name = str(halo)
        num = name[4:] if name.startswith('Halo') else name
        if not num.isdigit():
            raise ValueError(f"only the base EDEN runs are supported, got {halo!r} (variants: _m, _gas)")
        num = f'{int(num):03d}' if len(num) < 3 else num
        props_file = os.path.join(eden_dir, 'props', f'halo_props_{num}_{resolution}.h')
        text = open(props_file).read()

        def define(key):
            m = re.search(rf'#define\s+{key}\s+(\S+)', text)
            if m is None:
                raise KeyError(f'{key} not in {props_file}')
            return m.group(1)

        J = np.array([float(define(f'HALO_J{c}')) for c in 'XYZ'])
        halo_id = define('HALO_ID')
        # The um_sfh files are named Halo<num>8 (num = the 3- or 4-digit halo number, '8' for the 8K suite), e.g.
        # Halo0238 for Halo023 and Halo97498 for Halo9749. The props files' HALO_ID is not a reliable key: some
        # already end in the '8' (1888 for Halo188), some do not (23 for Halo023).
        sfh = os.path.join(eden_dir, 'um_sfh', f'Halo{num}8')
        if not os.path.exists(sfh + '_Z.txt'):
            raise FileNotFoundError(f'no {sfh}_Z.txt (HALO_ID {halo_id})')
        z = np.loadtxt(sfh + '_Z.txt')
        lg = np.loadtxt(sfh + '_Mstar.txt')
        norm = float(define('HALO_NORM'))
        if norm != 1.0:
            raise ValueError(f'{props_file} has HALO_NORM {norm}; only fiducial (1.0) runs are supported')
        meta = dict(props_file=props_file, um_sfh=sfh, halo_id=halo_id, halo_j=J.tolist(), sink_id=define('SINK_ID'),
                    tot_snap=int(define('TOT_SNAP')))
        return cls(J, z, lg, float(define('START_A')), float(define('FORCE_A')), halo_norm=norm, meta=meta)

    def mstar(self, a):
        '''EDEN's disc+bulge mass M*(a) (Msun), before the ramp: HALO_NORM x UM M*(z), linear in log M* vs z.'''
        z = 1 / np.asarray(a, dtype=float) - 1
        if np.any(z > self.z_table[-1] + 1e-9):
            # EDEN only evaluates M* for a >= start_a; earlier the disc is off anyway (ramp = 0)
            z = np.minimum(z, self.z_table[-1])
        return self.halo_norm * 10 ** np.interp(z, self.z_table, self.log_mstar_table)

    def ramp(self, a):
        '''EDEN's fadia: 0 for a < start_a, (a - start_a) / (force_a - start_a) up to force_a, then 1.'''
        a = np.asarray(a, dtype=float)
        return np.clip((a - self.start_a) / (self.force_a - self.start_a), 0.0, 1.0)

    def components(self):
        (ad, bd), (ag, bg), rb = self.SIZES['stellar'], self.SIZES['gas'], self.SIZES['bulge']
        M = self.mstar0
        return [dict(type='MiyamotoNagai', mass=self.FRACTIONS['stellar'] * M, scaleRadius=ad, scaleHeight=bd),
                dict(type='MiyamotoNagai', mass=self.FRACTIONS['gas'] * M, scaleRadius=ag, scaleHeight=bg),
                dict(type='Dehnen', mass=self.FRACTIONS['bulge'] * M, scaleRadius=rb, gamma=1.0)]

    def scale_factors(self, a):
        a = np.asarray(a, dtype=float)
        m = self.ramp(a) * self.mstar(a) / self.mstar0
        return np.where(a >= self.start_a, m, 0.0), a**(-self.SIZE_EXPONENT)

    def scale_grid(self):
        # dense on the ramp (agama's cubic Hermite interpolation then follows the linear ramp to < 1e-3 of M*),
        # nodes exactly at start_a and force_a, and the um_sfh redshifts after it
        a_tab = 1 / (1 + self.z_table)
        early = np.geomspace(0.01, self.start_a, 20)
        ramp = np.linspace(self.start_a, self.force_a, 41)
        late = np.concatenate([np.geomspace(self.force_a, 1.05, 400), a_tab[a_tab > self.force_a]])
        return np.unique(np.concatenate([early, ramp, late]))

    def describe(self):
        d = super().describe()
        d.update(start_a=self.start_a, force_a=self.force_a, halo_norm=self.halo_norm, mstar_z0=self.mstar0,
                 size_exponent=self.SIZE_EXPONENT, centre='host centre (origin); EDEN uses a sink particle',
                 **self.meta)
        return d

    def accel_eden(self, x, a):
        '''
        Disc acceleration (km^2/s^2/kpc) at host-centric physical positions x and scale factor a, transcribed from
        EDEN gravtree.c AccRz in physical units -- an independent check of the agama representation.
        '''
        x = np.atleast_2d(np.asarray(x, dtype=float))
        a = float(a)
        if a < self.start_a:
            return np.zeros_like(x)
        z_red = 1 / a - 1
        M = self.mstar(a) * self.ramp(a)
        f = (1 + z_red) ** self.SIZE_EXPONENT
        (ad, bd), (ag, bg), rb = self.SIZES['stellar'], self.SIZES['gas'], self.SIZES['bulge']
        Ms, Mg, Mb = (self.FRACTIONS[k] * M for k in ('stellar', 'gas', 'bulge'))
        ad, bd, ag, bg, rb = ad * f, bd * f, ag * f, bg * f, rb * f
        n = self.normal
        zc = x @ n
        Rvec = x - zc[:, None] * n
        R = np.linalg.norm(Rvec, axis=1)
        rad = np.linalg.norm(x, axis=1)
        def mn(Md, a_, b_):
            q = np.sqrt(b_**2 + zc**2)
            den = (R**2 + (a_ + q)**2) ** -1.5
            return Md * R * den, Md * zc / q * (a_ + q) * den     # -a_R, -a_z (per G)
        sR, sz = mn(Ms, ad, bd)
        gR, gz = mn(Mg, ag, bg)
        bR = Mb * R / rad / (rb + rad)**2
        bz = Mb * zc / rad / (rb + rad)**2
        FR, Fz = sR + gR + bR, sz + gz + bz
        with np.errstate(invalid='ignore', divide='ignore'):
            Rhat = np.where(R[:, None] > 0, Rvec / R[:, None], 0.0)
        return -agama.G * (FR[:, None] * Rhat + Fz[:, None] * n[None, :])


def write_disk_json(disk, path):
    with open(path, 'w') as f:
        json.dump(disk.describe(), f, indent=2, default=str)
