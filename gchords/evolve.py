from abc import ABC, abstractmethod
import numpy as np
import agama
from gchords.potential import interp_log_or_linear
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator

agama.setUnits(mass=1.0, length=1.0, velocity=1.0)

class MassLossModel(ABC):
    def __init__(self, relaxation_model, stellar_evolution_model):
        self.relaxation_model = relaxation_model
        self.stellar_evolution_model = stellar_evolution_model
        self.has_closed_form = False

    @abstractmethod    
    def evolve_mass(self, initial_mass, time, tidal_strength, integrated=False):
        if integrated and not self.has_closed_form:
            raise ValueError("This mass loss model does not have a closed-form solution for the integrated mass loss. Set `integrated=False`.")

class MassLossComponent(ABC):
    @abstractmethod
    def mass_loss_rate(self, cluster_mass, tidal_strength):
        pass


class StellarEvolutionMassLossModel(MassLossComponent):
    def __init__(self):
        pass


class RelaxationMassLossModel(MassLossComponent):
    def __init__(self):
        pass

    def mass_loss_rate(self, cluster_mass, tidal_strength, *args, **kwargs):
        # compressive (extensive=False) tidal fields do not drive mass loss
        if tidal_strength <= 0:
            return 0.0
        return self._mass_loss_rate(cluster_mass, tidal_strength, *args, **kwargs)

    @abstractmethod
    def _mass_loss_rate(self, cluster_mass, tidal_strength, *args, **kwargs):
        pass


class NoStellarEvolutionModel(StellarEvolutionMassLossModel):
    '''
    A mass loss model that does not include stellar evolution effects.
    Valid if you assume that all cluster masses in your simulation have "accounted" for
    the mass loss from stellar evolution (i.e., using some prescription for the 'evolved' GCLF after instantaneous stellar evolution).
    '''
    def mass_loss_rate(self, cluster_mass, tidal_strength):
        return 0.0


class FiducialRelaxationMassLossModel(RelaxationMassLossModel):
    r"""
    Original equation:
    M(t) = \left(M_0^{2/3} - \frac{2A}{3} \int_{t_0}^{t} \sqrt{\frac{\kappa}{3} \lambda (\tau)} d\tau\right)^{3/2}

    I absorb sqrt(kappa / 3) into the A term:
    M(t) = \left(M_0^{2/3} - \frac{2A}{3} \int_{t_0}^{t} \sqrt{\lambda (\tau)} d\tau\right)^{3/2}

    And I save the spline integral of sqrt(lambda(tau)) dtau as:
    X(t)=\int_{t_0}^{t} \sqrt{\lambda (\tau)} d\tau

    M(t) = \left(M_0^{2/3} - \frac{2AX(t)}{3} \right)^{3/2}
    """

    def __init__(self, kappa=1.0):
        self.kappa = kappa

    def _mass_loss_rate(self, m_cl, tidal_strength):
        return -m_cl / (10 * (m_cl / 2e5) ** (2.0 / 3.0) / (np.sqrt(self.kappa * tidal_strength / 3) / 100.0))


class MamikonyanRelaxationMassLossModel(RelaxationMassLossModel):
    """
    Based on Mamikonyan+2017 (ApJ 837, 70), continuous form of Eq. 41/44:

        dM/dt = -A*sqrt(alpha) - B*(dalpha/dt)/sqrt(alpha)*M

    active only while alpha > 0; the B term only engages while alpha is increasing.

    Units. Mamikonyan+2017 calibrate on N-body models in Henon units with the tidal eigenvalue alpha_1 in units of
    t_dv^-2, scaled to t_dv = 1 Myr, and quote A ~ 3.4 Msun and B ~ 0.135 (no unit given). In the B term,
    B * dalpha / sqrt(alpha) = 2 B d sqrt(alpha) is dimensionless, so B carries the calibration's time unit:
    B = 0.135 t_dv = 0.135 Myr. A * sqrt(alpha) is a mass per time in any time unit, so A = 3.4 Msun as quoted.

    Here alpha is in Gyr^-2 (as written by GChords.compute_cluster_tidal_field) and t is in units of time_unit_gyr
    (Agama's 0.97779222 Gyr), so the rate returned is in Msun per that time unit:
        dM/dt = -A sqrt(alpha) * time_unit_gyr - (B * B_time_unit_gyr) * (dalpha/dt) / sqrt(alpha) * M.
    Before 2026-11-04 B was applied with sqrt(alpha) in Gyr^-1, i.e. as 0.135 Gyr, making the B term 1000x too
    strong; MamikonyanMassLossModel(B_time_unit_gyr=1.0, time_unit_gyr=1.0) reproduces that old behaviour.
    """
    def __init__(self, A=3.4, B=0.135, B_time_unit_gyr=1e-3, time_unit_gyr=0.97779222):
        self.A = A                                  # Msun
        self.B = B                                  # in units of B_time_unit_gyr (Mamikonyan+2017: t_dv = 1 Myr)
        self.B_time_unit_gyr = B_time_unit_gyr
        self.time_unit_gyr = time_unit_gyr          # Gyr per unit of the integration time t
        self.B_gyr = B * B_time_unit_gyr            # B in Gyr, matching sqrt(alpha) in Gyr^-1

    def _mass_loss_rate(self, m_cl, alpha, dalpha_dt):
        # alpha in Gyr^-2; dalpha_dt in Gyr^-2 per unit of t; returns dM/dt in Msun per unit of t
        if m_cl <= 0:
            return 0.0
        rate = self.A * np.sqrt(alpha) * self.time_unit_gyr
        if dalpha_dt > 0:
            rate += self.B_gyr * dalpha_dt / np.sqrt(alpha) * m_cl
        return -rate

class FiducialMassLossModel(MassLossModel):
    r'''
    Mass loss from FiducialRelaxationMassLossModel (no stellar evolution).

    evolve_mass takes time in units of time_unit_gyr (Agama units, as written by compute_cluster_tidal_field) and
    tidal_strength in Gyr^-2; with integrated=True, tidal_strength is X = \int sqrt(lambda) dt with dt in those same
    time units. The relaxation model's rate is in Msun / Gyr, so the rate and A are multiplied by time_unit_gyr.
    Before 2026-12-13 no conversion was applied, i.e. Agama time was treated as Gyr and the mass loss was ~2.3% too
    strong; FiducialMassLossModel(time_unit_gyr=1.0) reproduces that old behaviour.
    '''
    def __init__(self, kappa=1.0, time_unit_gyr=0.97779222):
        super().__init__(relaxation_model=FiducialRelaxationMassLossModel(kappa=kappa), stellar_evolution_model=NoStellarEvolutionModel())
        self.has_closed_form = True
        self.time_unit_gyr = time_unit_gyr          # Gyr per unit of the integration time t

    def evolve_mass(self, initial_mass, time, tidal_strength, integrated=False):

        # A per unit of the integration time (A in Gyr-based units times time_unit_gyr)
        A = np.sqrt(self.relaxation_model.kappa / 3.0) * (2e5)**(2/3) / 1000 * self.time_unit_gyr

        if integrated:
            # `tidal_strength` is the time-integrated tidal strength
            x = np.maximum(0.0, initial_mass**(2/3) - (2 * A / 3) * tidal_strength)
            return x**(3/2)
        else:
            # time is the time when the tidal field is evaluated, and `tidal_strength` is the instantaneous tidal strength at that time
            # numerically integrate the mass loss rate over time to get the evolved mass at the given time

            interpolated_strength = PchipInterpolator(time, tidal_strength)

            def dMdt(t, m_cl):
                # Msun / Gyr -> Msun per unit of t
                return self.relaxation_model.mass_loss_rate(m_cl, interpolated_strength(t)) * self.time_unit_gyr

            sol = solve_ivp(dMdt, (time[0], time[-1]), [initial_mass], t_eval=[time[-1]])
            return float(sol.y[0][0])


class MamikonyanMassLossModel(MassLossModel):
    r'''
    Mass loss from MamikonyanRelaxationMassLossModel (see its docstring for the units of A, B and alpha).
    evolve_mass takes time in units of time_unit_gyr (Agama units, as written by compute_cluster_tidal_field) and
    tidal_strength in Gyr^-2.

    method='closed_form' (default since 2026-12-13). The rate dM/dt = -a(t) - b(t) M is linear in M, with
    a = A omega time_unit_gyr and b = B_gyr (d alpha/dt)_+ / omega (omega = sqrt(alpha); both 0 where alpha <= 0), so
        M(t) = exp(-Phi(t)) [M_0 - A J(t)],
        Phi(t) = \int b dt = 2 B_gyr V_+(t),    V_+(t) = cumulative rise of omega (only while alpha > 0),
        J(t)   = time_unit_gyr \int omega exp(Phi) dt,
    and the cluster has dissolved once A J >= M_0 (J never decreases, so the first crossing is final, as the ODE's
    terminal event). Phi and J do not depend on M_0, so one (Phi, J) pair per orbit serves every cluster on it (see
    integrals()). On the PCHIP interpolant of alpha that the ODE used, omega is monotonic between samples, so V_+ is
    exact from the samples; J is integrated with the trapezoidal rule on the samples. Against a tight ODE solve
    (DOP853, rtol 1e-10) on Halo023 the closed form agrees to <= 0.1%; the old method='ode' (RK45 at scipy's default
    rtol 1e-3, max_step = sample spacing) is off by up to ~8% and ~2000x slower.

    method='ode': the RK45 integration used before 2026-12-13, kept for comparison.
    '''
    def __init__(self, A=3.4, B=0.135, B_time_unit_gyr=1e-3, time_unit_gyr=0.97779222, method='closed_form'):
        super().__init__(
            relaxation_model=MamikonyanRelaxationMassLossModel(A=A, B=B, B_time_unit_gyr=B_time_unit_gyr,
                                                               time_unit_gyr=time_unit_gyr),
            stellar_evolution_model=NoStellarEvolutionModel(),
        )
        if method not in ('closed_form', 'ode'):
            raise ValueError(f"method must be 'closed_form' or 'ode', not {method!r}.")
        self.method = method

    def integrals(self, time, tidal_strength, cumulative=False):
        '''
        (Phi, J) of the closed form along one orbit: time in units of time_unit_gyr, tidal_strength (alpha) in
        Gyr^-2. Phi is dimensionless and J in units of Gyr^-1 * Gyr = 1 (A J is a mass in Msun). With cumulative=True
        both are arrays at each sample (Phi[0] = J[0] = 0), otherwise their values at time[-1].
        '''
        r = self.relaxation_model
        time = np.asarray(time, dtype=float)
        omega = np.sqrt(np.clip(np.asarray(tidal_strength, dtype=float), 0.0, None))
        # rise of omega over each interval; counted only while alpha > 0 at the interval's end (the B term is off
        # where alpha <= 0, and a rise from alpha = 0 contributes its full 2 * sqrt(alpha_end))
        d_omega = np.diff(omega)
        rise = np.where((d_omega > 0) & (omega[1:] > 0), d_omega, 0.0)
        Phi = 2.0 * r.B_gyr * np.concatenate(([0.0], np.cumsum(rise)))
        integrand = omega * np.exp(Phi) * r.time_unit_gyr
        J_steps = 0.5 * (integrand[1:] + integrand[:-1]) * np.diff(time)
        if cumulative:
            return Phi, np.concatenate(([0.0], np.cumsum(J_steps)))
        return Phi[-1], J_steps.sum()

    def mass_from_integrals(self, initial_mass, Phi, J):
        '''M = exp(-Phi) (M_0 - A J), or 0 once A J >= M_0. Broadcasts over arrays.'''
        m0 = np.asarray(initial_mass, dtype=float)
        left = m0 - self.relaxation_model.A * np.asarray(J, dtype=float)
        m = np.where(left > 0, np.exp(-np.asarray(Phi, dtype=float)) * left, 0.0)
        return float(m) if m.ndim == 0 else m

    def evolve_mass(self, initial_mass, time, tidal_strength, integrated=False):
        super().evolve_mass(initial_mass, time, tidal_strength, integrated)

        if self.method == 'closed_form':
            Phi, J = self.integrals(time, tidal_strength)
            return self.mass_from_integrals(initial_mass, Phi, J)

        alpha_spline = PchipInterpolator(time, tidal_strength)
        dalpha_spline = alpha_spline.derivative()

        def dMdt(t, M):
            if M[0] <= 0:
                return [0.0]
            alpha = float(alpha_spline(t))
            if alpha <= 0:
                return [0.0]
            dalpha_dt = float(dalpha_spline(t))
            return [self.relaxation_model.mass_loss_rate(M[0], alpha, dalpha_dt)]

        def dissolved(t, M):
            return M[0]
        dissolved.terminal = True
        dissolved.direction = -1

        dt = time[1] - time[0]
        sol = solve_ivp(
            dMdt,
            (time[0], time[-1]),
            [initial_mass],
            method='RK45',
            events=dissolved,
            max_step=dt,
        )

        return float(np.clip(sol.y[0][-1], 0.0, None))


class CircularOrbitRelaxationMassLossModel(RelaxationMassLossModel):
    r"""
    Relaxation-driven mass loss in the Gieles & Baumgardt (2008) form, with the tidal frequency replaced by an
    effective one that interpolates between the cluster's own tidal field and that of the circular orbit with the
    same energy:

        \dot{M}/M = - \tilde{\omega}(t) / (\sqrt{2} A_GB) * (\ln(\gamma M / \bar{m}) / (M / M_sun))^{3/4}
        \tilde{\omega}(t) = \omega_circ(t, E) * (\omega(t) / \omega_circ(t, E))^k

    with omega = sqrt(tidal strength) in Gyr^-1 along the cluster's orbit, and omega_circ = sqrt(tidal strength) of
    the circular orbit at the radius R_c(E, t) whose circular energy equals the cluster's energy E (see
    GChords.compute_cluster_circular_tidal_field). k = 1 recovers the instantaneous tidal field, k = 0 the circular
    orbit's. A_GB ~ 10^-0.55 and k ~ 2 are fit from N-body simulations.
    """
    def __init__(self, A_GB=10**-0.55, k=2.0, gamma=0.02, m_bar=0.5):
        self.A_GB = A_GB
        self.k = k
        self.gamma = gamma
        self.m_bar = m_bar

    def omega_tilde(self, omega, omega_circ):
        return omega_circ**(1 - self.k) * omega**self.k

    def mass_loss_rate(self, cluster_mass, omega, omega_circ):
        # dM/dt in Msun / Gyr for omega, omega_circ in Gyr^-1
        if omega <= 0 or omega_circ <= 0:
            return 0.0
        return self._mass_loss_rate(cluster_mass, omega, omega_circ)

    def _mass_loss_rate(self, m_cl, omega, omega_circ):
        log_n = np.log(self.gamma * m_cl / self.m_bar)
        if m_cl <= 0 or log_n <= 0:
            return 0.0
        return -m_cl * self.omega_tilde(omega, omega_circ) / (np.sqrt(2) * self.A_GB) * (log_n / m_cl)**0.75


class CircularOrbitMassLossModel(MassLossModel):
    r"""
    Mass loss from CircularOrbitRelaxationMassLossModel (no stellar evolution).

    The equation is separable, dM / (M^{1/4} \ln(\gamma M/\bar{m})^{3/4}) = -\tilde{\omega}(t) dt / (\sqrt{2} A_GB),
    so M(t) is found exactly by inverting
        F(M) = \int_{\bar{m}/\gamma}^{M} dm / (m^{1/4} \ln(\gamma m/\bar{m})^{3/4})
             = 4 (\bar{m}/\gamma)^{3/4} \int_0^{w} e^{3 w'^4 / 4} dw',   w = \ln(\gamma M/\bar{m})^{1/4},
    i.e. F(M(t)) = F(M_0) - X(t) / (\sqrt{2} A_GB) with X(t) = \int \tilde{\omega} dt (dimensionless). The cluster
    has dissolved (mass 0) once F reaches 0, i.e. at M = \bar{m}/\gamma where the Coulomb logarithm vanishes.

    evolve_mass needs the circular-orbit tidal strength at the cluster's tracked snapshots (circular_time,
    circular_tidal_strength; from GChords.compute_cluster_circular_tidal_field), which is interpolated linearly in
    log(tidal strength) onto the orbit's time samples. Times are in Agama units (as written by
    compute_cluster_tidal_field) and converted with time_unit_gyr; tidal strengths are in Gyr^-2.
    """
    requires_circular_tidal_field = True

    def __init__(self, A_GB=10**-0.55, k=2.0, gamma=0.02, m_bar=0.5, time_unit_gyr=0.97779222, m_max=1e10,
                 n_table=20001):
        super().__init__(
            relaxation_model=CircularOrbitRelaxationMassLossModel(A_GB=A_GB, k=k, gamma=gamma, m_bar=m_bar),
            stellar_evolution_model=NoStellarEvolutionModel(),
        )
        self.time_unit_gyr = time_unit_gyr
        self.m_dissolve = m_bar / gamma
        # F tabulated on w = ln(gamma M / m_bar)^(1/4), where the integrand 4 e^{3 w^4 / 4} is smooth
        from scipy.integrate import cumulative_simpson
        self._w = np.linspace(0.0, np.log(m_max / self.m_dissolve)**0.25, n_table)
        self._F = self.m_dissolve**0.75 * cumulative_simpson(4 * np.exp(0.75 * self._w**4), x=self._w, initial=0.0)

    def F(self, m):
        m = np.asarray(m, dtype=float)
        w = np.log(np.maximum(m, self.m_dissolve) / self.m_dissolve)**0.25
        return np.interp(w, self._w, self._F)

    def F_inverse(self, F):
        w = np.interp(F, self._F, self._w)
        return self.m_dissolve * np.exp(w**4)

    def omega_tilde(self, time, tidal_strength, circular_time, circular_tidal_strength):
        '''omega_tilde (Gyr^-1) at the orbit's time samples.'''
        lam = np.clip(np.asarray(tidal_strength, dtype=float), 0.0, None)
        t_c = np.asarray(circular_time, dtype=float)
        lam_c = np.asarray(circular_tidal_strength, dtype=float)
        ok = np.isfinite(t_c) & np.isfinite(lam_c) & (lam_c >= 0)
        if not np.any(ok):
            # no circular-orbit information (e.g. no circular table at these snapshots): fall back to omega
            return np.sqrt(lam)
        lam_c = interp_log_or_linear(time, t_c[ok], lam_c[ok])
        # omega_tilde = omega_circ^(1-k) omega^k diverges for k > 1 as omega_circ -> 0; where either field is
        # compressive (strength 0) there is no mass loss, as in CircularOrbitRelaxationMassLossModel.mass_loss_rate
        g = np.zeros_like(lam)
        act = (lam > 0) & (lam_c > 0)
        g[act] = self.relaxation_model.omega_tilde(np.sqrt(lam[act]), np.sqrt(lam_c[act]))
        return g

    def evolve_mass(self, initial_mass, time, tidal_strength, integrated=False, circular_time=None,
                    circular_tidal_strength=None):
        r'''
        Mass at time[-1] of a cluster of initial_mass at time[0].

        integrated=True: tidal_strength is X = \int omega_tilde dt (dimensionless, with dt in Gyr, i.e. Agama time
        times time_unit_gyr, as the integrated=False path computes it), and initial_mass and X may be arrays.
        Otherwise time / tidal_strength are the orbit's samples (Agama time units, Gyr^-2) and circular_time /
        circular_tidal_strength the circular-orbit tidal strength at its snapshots.
        '''
        if integrated:
            X = np.asarray(tidal_strength, dtype=float)
        else:
            if circular_time is None or circular_tidal_strength is None:
                raise ValueError("CircularOrbitMassLossModel needs circular_time and circular_tidal_strength "
                                 "(see GChords.compute_cluster_circular_tidal_field).")
            time = np.asarray(time, dtype=float)
            g = self.omega_tilde(time, tidal_strength, circular_time, circular_tidal_strength)
            X = np.trapz(g, time) * self.time_unit_gyr

        m0 = np.asarray(initial_mass, dtype=float)
        F_t = self.F(m0) - X / (np.sqrt(2) * self.relaxation_model.A_GB)
        m = np.where((F_t > 0) & (m0 > self.m_dissolve), self.F_inverse(np.maximum(F_t, 0.0)), 0.0)
        return float(m) if m.ndim == 0 else m
