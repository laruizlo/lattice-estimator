# -*- coding: utf-8 -*-
"""
Estimate cost of solving LWE using dual attacks.

See :ref:`LWE Dual Attacks` for an introduction what is available.

"""

from functools import partial

from sage.all import oo, ceil, sqrt, log, cached_function, RR, exp, pi, e, coth, tanh

from .reduction import delta as deltaf
from .util import local_minimum, early_abort_range
from .cost import Cost
from .lwe_parameters import LWEParameters
from .prob import drop as prob_drop, amplify as prob_amplify
from .io import Logging
from .conf import red_cost_model as red_cost_model_default, mitm_opt as mitm_opt_default, max_beta as max_beta_global
from .errors import OutOfBoundsError, InsufficientSamplesError
from .nd import DiscreteGaussian, SparseTernary
from .lwe_guess import exhaustive_search, mitm, distinguish, required_samples


class DualHybrid:
    """
    Estimate cost of solving LWE using dual attacks.
    """

    @staticmethod
    @cached_function
    def dual_reduce(
        delta: float,
        params: LWEParameters,
        zeta: int = 0,
        h1: int = 0,
        rho: float = 1.0,
        t: int = 0,
        log_level=None,
    ):
        """
        Produce new LWE sample using a dual vector on first `n-ζ` coordinates of the secret. The
        length of the dual vector is given by `δ` in root Hermite form and using a possible
        scaling factor, i.e. `|v| = ρ ⋅ δ^d * q^((n-ζ)/d)`.

        :param delta: Length of the vector in root Hermite form
        :param params: LWE parameters
        :param zeta: Dimension ζ ≥ 0 of new LWE instance
        :param h1: Number of non-zero components of the secret of the new LWE instance
        :param rho: Factor introduced by obtaining multiple dual vectors
        :returns: new ``LWEParameters`` and ``m``

        .. note :: This function assumes that the instance is normalized.

        """
        if not 0 <= zeta <= params.n:
            raise OutOfBoundsError(
                f"Splitting dimension {zeta} must be between 0 and n={params.n}."
            )

        # Compute new secret distribution
        if params.Xs.is_sparse:
            h = params.Xs.hamming_weight
            if not 0 <= h1 <= h:
                raise OutOfBoundsError(f"Splitting weight {h1} must be between 0 and h={h}.")

            if type(params.Xs) is SparseTernary:
                # split the +1 and -1 entries in a balanced way.
                slv_Xs, red_Xs = params.Xs.split_balanced(zeta, h1)
            else:
                # TODO: Implement this for sparse secret that are not SparseTernary,
                # i.e. DiscreteGaussian with extremely small stddev.
                raise NotImplementedError(f"Unknown how to exploit sparsity of {params.Xs}")

            if h1 == h:
                # no reason to do lattice reduction if we assume
                # that the hw on the reduction part is 0
                return params.updated(Xs=slv_Xs, m=oo), 1
        else:
            # distribution is i.i.d. for each coordinate
            red_Xs = params.Xs.resize(params.n - zeta)
            slv_Xs = params.Xs.resize(zeta)

        c = red_Xs.stddev * params.q / params.Xe.stddev

        # see if we have optimally many samples (as in [INDOCRYPT:EspJouKha20]) available
        m_ = max(1, ceil(sqrt(red_Xs.n * log(c) / log(delta))) - red_Xs.n)
        m_ = min(params.m, m_)

        # apply the [AC:GuoJoh21] technique, m_ not optimal anymore?
        d = m_ + red_Xs.n
        rho /= 2 ** (t / d)

        # Compute new noise as in [INDOCRYPT:EspJouKha20]
        # ~ sigma_ = rho * red_Xs.stddev * delta ** (m_ + red_Xs.n) / c ** (m_ / (m_ + red_Xs.n))
        sigma_ = rho * red_Xs.stddev * delta**d / c ** (m_ / d)
        slv_Xe = DiscreteGaussian(params.q * sigma_)

        slv_params = LWEParameters(
            n=zeta,
            q=params.q,
            Xs=slv_Xs,
            Xe=slv_Xe,
        )

        # The m_ we compute there is the optimal number of samples that we pick from the input LWE
        # instance. We then need to return it because it determines the lattice dimension for the
        # reduction.

        return slv_params, m_

    @staticmethod
    @cached_function
    def cost(
        solver,
        params: LWEParameters,
        beta: int,
        zeta: int = 0,
        h1: int = 0,
        t: int = 0,
        success_probability: float = 0.99,
        red_cost_model=red_cost_model_default,
        log_level=None,
    ):
        """
        Computes the cost of the dual hybrid attack that dual reduces the LWE instance and then
        uses the given solver to solve the reduced instance.

        :param solver: Algorithm for solving the reduced instance
        :param params: LWE parameters
        :param beta: Block size used to produce short dual vectors for dual reduction
        :param zeta: Dimension ζ ≥ 0 of new LWE instance
        :param h1: Number of non-zero components of the secret of the new LWE instance
        :param success_probability: The success probability to target
        :param red_cost_model: How to cost lattice reduction

        .. note :: This function assumes that the instance is normalized. It runs no optimization,
            it merely reports costs.

        """
        if Logging.enabled("dual", log_level):
            Logging.log("dual", log_level, f"β={beta}, ζ={zeta}, h1={h1}")

        delta = deltaf(beta)

        # The number of samples m_ picked by the dual reduction does not depend on the scaling
        # factor ρ, so we first read off m_ and then compute ρ for the lattice dimension d.
        _, m_ = DualHybrid.dual_reduce(delta, params, zeta, h1, t=t, log_level=log_level + 1)
        d = m_ + params.n - zeta
        rho = red_cost_model.short_vectors(beta=beta, d=d)[0]

        params_slv, m_ = DualHybrid.dual_reduce(
            delta, params, zeta, h1, rho, t, log_level=log_level + 1
        )
        if Logging.enabled("dual", log_level + 1):
            Logging.log("dual", log_level + 1, f"red LWE instance: {repr(params_slv)}")

        if t:
            cost = DualHybrid.fft_solver(params_slv, success_probability, t)
        else:
            cost = solver(params_slv, success_probability)
        cost["beta"] = beta

        if cost["rop"] == oo or cost["m"] == oo:
            return cost

        _, cost_red, N, sieve_dim = red_cost_model.short_vectors(beta, d, cost["m"])
        if Logging.enabled("dual", log_level + 2):
            Logging.log("dual", log_level + 2, f"red: {Cost(rop=cost_red)!r}")

        # Add the runtime cost of sieving in dimension `sieve_dim` possibly multiple times.
        cost["rop"] += cost_red

        # Add the memory cost of storing the `N` dual vectors, using `sieve_dim` many coefficients
        # (mod q) to represent them. Note that short dual vectors may actually be described by less
        # bits because its coefficients are generally small, so this is really an upper bound here.
        cost["mem"] += sieve_dim * N
        cost["m"] = m_

        if d < params.n - zeta:
            raise RuntimeError(f"{d} < {params.n - zeta}, {params.n}, {zeta}, {m_}")
        cost["d"] = d

        if Logging.enabled("dual", log_level):
            Logging.log("dual", log_level, f"{repr(cost)}")

        rep = 1
        if params.Xs.is_sparse:
            h = params.Xs.hamming_weight
            probability = RR(prob_drop(params.n, h, zeta, h1))
            rep = prob_amplify(success_probability, probability)
        # don't need more samples to re-run attack, since we may
        # just guess different components of the secret
        return cost.repeat(times=rep, select={"m": False})

    @staticmethod
    def fft_solver(params, success_probability, t=0):
        """
        Estimate cost of solving LWE via the FFT distinguisher from [AC:GuoJoh21]_.

        :param params: LWE parameters
        :param success_probability: the targeted success probability
        :param t: the number of secret coordinates to guess mod 2.
            For t=0 this is similar to lwe_guess.ExhaustiveSearch.
        :return: A cost dictionary

        The returned cost dictionary has the following entries:

        - ``rop``: Total number of word operations (≈ CPU cycles).
        - ``mem``: memory requirement in integers mod q.
        - ``m``: Required number of samples to distinguish the correct solution with high probability.
        - ``t``: the number of secret coordinates to guess mod 2.

        .. note :: The parameter t only makes sense in the context of the dual attack,
            which is why this function is here and not in the lwe_guess module.
        """

        # there are two stages: enumeration and distinguishing, so we split up the success_probability
        probability = sqrt(success_probability)

        try:
            size = params.Xs.support_size(probability)
            size_fft = 2**t
        except NotImplementedError:
            # not achieving required probability with search space
            # given our settings that means the search space is huge
            # so we approximate the cost with oo
            return Cost(rop=oo, mem=oo, m=1)

        sigma = params.Xe.stddev / params.q

        # Here, assume the Independence Heuristic, cf. [ia.cr/2023/302].
        # The minimal number of short dual vectors that is required to distinguish the correct
        # guess with probability at least `probability`. The constant 4 corresponds to scoring a
        # guess by the real part of the FFT output, which has variance ≈ 1/2 per dual vector
        # (D_arg in [MATZOV22, §5.2, Theorem 5.9]). The constant 8 of [ia.cr/2020/515, Eq. (19)]
        # bounds the failure probability by Hoeffding's inequality instead, cf. `required_samples`.
        m_required = required_samples(sigma, log(size_fft * size), probability, c=4)

        if params.m < m_required:
            raise InsufficientSamplesError(
                f"Exhaustive search: Need {m_required} samples but only {params.m} available."
            )

        # Running a fast Walsh--Hadamard transform takes time proportional to t 2^t.
        runtime_cost = size * (t * size_fft)
        # Add the cost of updating the FFT tables for all of the enumeration targets.
        # Use "Efficient Updating of the FFT Input", [MATZOV, §5.4]:
        runtime_cost += size * (4 * m_required)

        # This is the number of entries the table should have. Note that it should support
        # (floating point) numbers in the range [-N, N], if ``N`` is the number of dual vectors.
        # However 32-bit floats are good enough in practice.
        memory_cost = size_fft

        return Cost(rop=runtime_cost, mem=memory_cost, m=m_required, t=t)

    @staticmethod
    def optimize_blocksize(
        solver,
        params: LWEParameters,
        zeta: int = 0,
        h1: int = 0,
        success_probability: float = 0.99,
        red_cost_model=red_cost_model_default,
        log_level=5,
        opt_step=8,
        fft=False,
    ):
        """
        Optimizes the cost of the dual hybrid attack over the block size β.

        :param solver: Algorithm for solving the reduced instance
        :param params: LWE parameters
        :param zeta: Dimension ζ ≥ 0 of new LWE instance
        :param h1: Number of non-zero components of the secret of the new LWE instance
        :param success_probability: The success probability to target
        :param red_cost_model: How to cost lattice reduction
        :param opt_step: control robustness of optimizer
        :param fft: use the FFT distinguisher from [AC:GuoJoh21]_

        .. note :: This function assumes that the instance is normalized. ζ and h1 are fixed.

        """

        f_t = partial(
            DualHybrid.cost,
            solver=solver,
            params=params,
            zeta=zeta,
            h1=h1,
            success_probability=success_probability,
            red_cost_model=red_cost_model,
            log_level=log_level,
        )

        if fft is True:

            def f(beta):
                with local_minimum(0, params.n - zeta) as it:
                    for t in it:
                        it.update(f_t(beta=beta, t=t))
                    return it.y

        else:
            f = f_t

        max_beta = max(min(params.m - zeta, max_beta_global), 40 + opt_step)
        with local_minimum(40, max_beta, opt_step) as it:
            for beta in it:
                cost = f(beta=beta)
                it.update(cost)
            for beta in it.neighborhood:
                it.update(f(beta=beta))
            cost = it.y
        beta = cost["beta"]

        cost["zeta"] = zeta
        if params.Xs.is_sparse:
            cost["h1"] = h1
        return cost

    def __call__(
        self,
        solver,
        params: LWEParameters,
        success_probability: float = 0.99,
        red_cost_model=red_cost_model_default,
        opt_step=8,
        log_level=1,
        fft=False,
    ):
        """
        Optimizes the cost of the dual hybrid attack (using the given solver) over
        all attack parameters: block size β, splitting dimension ζ, and
        splitting weight h1 (in case the secret distribution is sparse). Since
        the cost function for the dual hybrid might only be convex in an approximate
        sense, the parameter ``opt_step`` allows to make the optimization procedure more
        robust against local irregularities (higher value) at the cost of a longer
        running time. In a nutshell, if the cost of the dual hybrid seems suspiciously
        high, try a larger ``opt_step`` (e.g. 4 or 8).

        :param solver: Algorithm for solving the reduced instance
        :param params: LWE parameters
        :param success_probability: The success probability to target
        :param red_cost_model: How to cost lattice reduction
        :param opt_step: control robustness of optimizer
        :param fft: use the FFT distinguisher from [AC:GuoJoh21]_. (ignored for sparse secrets)

        The returned cost dictionary has the following entries:

        - ``rop``: Total number of word operations (≈ CPU cycles).
        - ``mem``: Total amount of memory used by solver (in elements mod q).
        - ``red``: Number of word operations in lattice reduction.
        - ``β``: BKZ block size.
        - ``ζ``: Number of guessed coordinates.
        - ``h1``: Number of non-zero components among guessed coordinates (if secret distribution is sparse)
        - ``prob``: Probability of success in guessing.
        - ``repetitions``: How often we are required to repeat the attack.
        - ``d``: Lattice dimension.
        - ``t``: Number of secrets to guess mod 2 (only if ``fft`` is ``True``)

        - When ζ = 1 this function essentially estimates the dual attack.
        - When ζ > 1 and ``solver`` is ``exhaustive_search`` this function estimates
            the hybrid attack as given in [INDOCRYPT:EspJouKha20]_
        - When ζ > 1 and ``solver`` is ``mitm`` this function estimates the dual MITM
            hybrid attack roughly following [IEEE:CHHS19]_

        EXAMPLES::

            >>> from estimator import *
            >>> from estimator.lwe_dual import dual_hybrid
            >>> params = LWE.Parameters(n=1024, q = 2**32, Xs=ND.Binary, Xe=ND.DiscreteGaussian(3.0))
            >>> LWE.dual(params)
            rop: ≈2^106.7, mem: ≈2^66.2, m: 968, β: 263, d: 1992, ↻: 1, tag: dual
            >>> dual_hybrid(params)
            rop: ≈2^102.9, mem: ≈2^99.5, m: 932, β: 248, d: 1911, ↻: 1, ζ: 45, tag: dual_hybrid
            >>> dual_hybrid(params, mitm_optimization=True)
            rop: ≈2^120.9, mem: ≈2^117.9, m: 1078, k: 111, ↻: 1, β: 314, d: 1964, ζ: 138, tag: dual_mitm_hybrid
            >>> dual_hybrid(params, mitm_optimization="numerical")
            rop: ≈2^120.9, m: 1079, k: 107, mem: ≈2^114.8, ↻: 1, β: 314, d: 1978, ζ: 125, tag: dual_mitm_hybrid

            >>> params = params.updated(Xs=ND.SparseTernary(32))
            >>> LWE.dual(params)
            rop: ≈2^103.1, mem: ≈2^63.7, m: 902, β: 250, d: 1926, ↻: 1, tag: dual
            >>> dual_hybrid(params)
            rop: ≈2^91.3, mem: ≈2^77.0, m: 709, β: 167, d: 1454, ↻: ≈2^11.2, ζ: 279, h1: 8, tag: dual_hybrid
            >>> dual_hybrid(params, mitm_optimization=True)
            rop: ≈2^94.3, mem: ≈2^74.6, m: 713, k: 274, ↻: ≈2^18.8, β: 171, d: 1285, ζ: 452, h1: 16, tag: dual_mitm_...

            >>> params = params.updated(Xs=ND.CenteredBinomial(8))
            >>> LWE.dual(params)
            rop: ≈2^113.9, mem: ≈2^71.3, m: 1099, β: 289, d: 2123, ↻: 1, tag: dual
            >>> dual_hybrid(params)
            rop: ≈2^113.3, mem: ≈2^102.8, m: 1093, β: 287, d: 2107, ↻: 1, ζ: 10, tag: dual_hybrid
            >>> dual_hybrid(params, mitm_optimization=True)
            rop: ≈2^142.8, mem: ≈2^137.9, m: 1324, k: 32, ↻: 1, β: 392, d: 2316, ζ: 32, tag: dual_mitm_hybrid

            >>> params = params.updated(Xs=ND.DiscreteGaussian(3.0))
            >>> LWE.dual(params)
            rop: ≈2^116.2, mem: ≈2^73.0, m: 1138, β: 297, d: 2162, ↻: 1, tag: dual
            >>> dual_hybrid(params)
            rop: ≈2^115.6, mem: ≈2^108.2, m: 1132, β: 295, d: 2147, ↻: 1, ζ: 9, tag: dual_hybrid
            >>> dual_hybrid(params, mitm_optimization=True)
            rop: ≈2^146.6, mem: ≈2^141.0, m: 1375, k: 27, ↻: 1, β: 406, d: 2372, ζ: 27, tag: dual_mitm_hybrid

            >>> dual_hybrid(schemes.NTRUHPS2048509Enc)
            rop: ≈2^136.0, mem: ≈2^127.1, m: 434, β: 356, d: 903, ↻: 33, ζ: 39, h1: 19, tag: dual_hybrid

            >>> LWE.dual(schemes.CHHS_4096_67)
            rop: ≈2^206.5, mem: ≈2^137.3, m: ≈2^11.8, β: 615, d: 7774, ↻: 1, tag: dual

            >>> dual_hybrid(schemes.Kyber512, red_cost_model=RC.GJ21)
            rop: ≈2^151.4, mem: ≈2^148.1, m: 512, β: 405, d: 1001, ↻: 1, ζ: 23, tag: dual_hybrid

            # small n examples (Issue #178)
            >>> params = LWE.Parameters(n=8, q=2**128, Xs=ND.UniformMod(2**128), Xe=ND.UniformMod(2**124))
            >>> LWE.dual(params)
            rop: ≈2^106.7, mem: ≈2^66.2, m: 372, β: 278, d: 380, ↻: 1, tag: dual
            >>> dual_hybrid(params)
            rop: ≈2^105.0, mem: ≈2^65.0, m: 364, β: 272, d: 372, ↻: 1, ζ: 0, tag: dual_hybrid
            >>> dual_hybrid(params, fft=True)
            rop: ≈2^104.5, mem: ≈2^64.5, m: 363, t: 7, β: 270, d: 371, ↻: 1, ζ: 0, tag: dual_hybrid
        """

        Cost.register_impermanent(
            rop=True,
            mem=False,
            red=True,
            beta=False,
            delta=False,
            m=True,
            d=False,
            zeta=False,
            t=False,
        )

        if Logging.enabled("dual", log_level):
            Logging.log("dual", log_level, f"costing LWE instance: {repr(params)}")

        params = params.normalize()

        if params.Xs.is_sparse:
            Cost.register_impermanent(h1=False)

            def _optimize_blocksize(
                solver,
                params: LWEParameters,
                zeta: int = 0,
                success_probability: float = 0.99,
                red_cost_model=red_cost_model_default,
                log_level=None,
                fft=False,
            ):
                h = params.Xs.hamming_weight
                h1_min = max(0, h - (params.n - zeta))
                h1_max = min(zeta, h)
                if h1_min == h1_max:
                    h1_max = h1_min + 1
                if Logging.enabled("dual", log_level):
                    Logging.log("dual", log_level, f"h1 ∈ [{h1_min},{h1_max}] (zeta={zeta})")
                with local_minimum(h1_min, h1_max, log_level=log_level + 1) as it:
                    for h1 in it:
                        # ignoring fft on purpose for sparse secrets
                        cost = self.optimize_blocksize(
                            h1=h1,
                            solver=solver,
                            params=params,
                            zeta=zeta,
                            success_probability=success_probability,
                            red_cost_model=red_cost_model,
                            log_level=log_level + 2,
                        )
                        it.update(cost)
                    return it.y

        else:
            _optimize_blocksize = self.optimize_blocksize

        f = partial(
            _optimize_blocksize,
            solver=solver,
            params=params,
            success_probability=success_probability,
            red_cost_model=red_cost_model,
            log_level=log_level + 1,
            fft=fft,
        )
        with local_minimum(0, params.n, opt_step) as it:
            for zeta in it:
                it.update(f(zeta=zeta))
            for zeta in it.neighborhood:
                it.update(f(zeta=zeta))
            cost = it.y

        cost["problem"] = params
        return cost.sanity_check()


DH = DualHybrid()


class MATZOV:
    """
    See [AC:GuoJoh21]_ and [MATZOV22]_.
    """

    C_mul = 32**2  # p.37
    C_add = 5 * 32  # guessing based on C_mul

    @classmethod
    def T_fftf(cls, k, p):
        """
        The time complexity of the FFT in dimension `k` with modulus `p`.

        :param k: Dimension
        :param p: Modulus ≥ 2

        """
        return cls.C_mul * k * p ** (k + 1)  # Theorem 7.6, p.38

    @classmethod
    def T_tablef(cls, D):
        """
        Time complexity of updating the table in each iteration.

        :param D: Number of nonzero entries

        """
        return 4 * cls.C_add * D  # Theorem 7.6, p.39

    @classmethod
    def Nf(cls, params, m, beta_bkz, beta_sieve, k_enum, k_fft, p):
        """
        Required number of samples to distinguish with advantage.

        :param params: LWE parameters
        :param m:
        :param beta_bkz: Block size used for BKZ reduction
        :param beta_sieve: Block size used for sampling
        :param k_enum: Guessing dimension
        :param k_fft: FFT dimension
        :param p: FFT modulus

        """
        mu = 0.5
        k_lat = params.n - k_fft - k_enum  # p.15

        # p.39
        lsigma_s = (
            params.Xe.stddev ** (m / (m + k_lat))
            * (params.Xs.stddev * params.q) ** (k_lat / (m + k_lat))
            * sqrt(4 / 3.0)
            * sqrt(beta_sieve / 2 / pi / e)
            * deltaf(beta_bkz) ** (m + k_lat - beta_sieve)
        )

        # p.29, we're ignoring O()
        N = (
            exp(4 * (lsigma_s * pi / params.q) ** 2)
            * exp(k_fft / 3.0 * (params.Xs.stddev * pi / p) ** 2)
            * (k_enum * cls.Hf(params.Xs) + k_fft * log(p) + log(1 / mu))
        )

        return RR(N)

    @staticmethod
    def Hf(Xs):
        return RR(
            1 / 2 + log(sqrt(2 * pi) * Xs.stddev) + log(coth(pi**2 * Xs.stddev**2))
        ) / log(2.0)

    @classmethod
    def cost(
        cls,
        beta,
        params,
        m=None,
        p=2,
        k_enum=0,
        k_fft=0,
        beta_sieve=None,
        red_cost_model=red_cost_model_default,
    ):
        """
        Theorem 7.6

        The number of dual vectors ``N`` is computed for the sieve dimension ``β'`` reported by the
        cost model::

            >>> from estimator import *
            >>> from estimator.lwe_dual import MATZOV
            >>> params = schemes.Kyber512.normalize()
            >>> cost = MATZOV.cost(386, params, p=5, k_fft=50)
            >>> cost
            rop: ≈2^139.4, red: ≈2^139.3, guess: ≈2^135.9, β: 386, p: 5, ζ: 0, t: 50, β': 390, N: ≈2^80.6, m: 512
            >>> cost["N"] == MATZOV.Nf(params, 512, 386, cost["beta_"], 0, 50, 5)
            True

        If ``m`` is not given, the smaller of `n` and the number of samples available is used::

            >>> MATZOV.cost(386, params.updated(m=384), p=5, k_fft=50)
            rop: ≈2^146.9, red: ≈2^146.9, guess: ≈2^135.9, β: 386, p: 5, ζ: 0, t: 50, β': 389, N: ≈2^88.7, m: 384

        """

        if m is None:
            m = min(params.n, params.m)

        k_lat = params.n - k_fft - k_enum  # p.15
        d = k_lat + m

        # The cost model picks the dimension β' of the sieve that outputs the dual vectors and the
        # number N of dual vectors required depends on β', so we iterate until both agree. Cost
        # models that do not sieve report β' = 2, cf. ``ReductionCost.short_vectors``. For those
        # we assume β_sieve ≈ β in N.
        beta_ = red_cost_model.short_vectors(beta, d=d, sieve_dim=beta_sieve)[3]
        for _ in range(5):
            sieve_dim = beta_ if beta_ > 2 else (beta_sieve if beta_sieve else beta)
            N = cls.Nf(params, m, beta, sieve_dim, k_enum, k_fft, p)
            rho, T_sample, _, beta_ = red_cost_model.short_vectors(beta, N=N, d=d, sieve_dim=beta_sieve)
            if beta_ == sieve_dim or beta_ <= 2:
                break
        beta_sieve = beta_

        H = cls.Hf(params.Xs)

        coeff = 1 / (1 - exp(-1 / 2 / params.Xs.stddev**2))
        tmp_alpha = pi**2 * params.Xs.stddev**2
        tmp_a = exp(8 * tmp_alpha * exp(-2 * tmp_alpha) * tanh(tmp_alpha)).n(30)
        T_guess = coeff * (
            ((2 * tmp_a / sqrt(e)) ** k_enum)
            * (2 ** (k_enum * H))
            * (cls.T_fftf(k_fft, p) + cls.T_tablef(N))
        )

        cost = Cost(rop=T_sample + T_guess, problem=params)
        cost["red"] = T_sample
        cost["guess"] = T_guess
        cost["beta"] = beta
        cost["p"] = p
        cost["zeta"] = k_enum
        cost["t"] = k_fft
        cost["beta_"] = beta_sieve
        cost["N"] = N
        cost["m"] = m

        cost.register_impermanent({"β'": False, "ζ": False, "t": False}, rop=True, p=False, N=False)
        return cost

    @staticmethod
    def mf(params, beta, k_lat):
        """
        Number of samples for which the dual vectors found with block size `β` are shortest, as in
        [INDOCRYPT:EspJouKha20]_. The result ignores the number of samples available and may be
        smaller than one.

        :param params: LWE parameters
        :param beta: Block size used for BKZ reduction
        :param k_lat: Dimension of the part of the secret that is handled by lattice reduction

        EXAMPLE::

            >>> from estimator import *
            >>> from estimator.lwe_dual import MATZOV
            >>> MATZOV.mf(schemes.Kyber512.normalize(), 386, 462)
            498

        """
        c = RR(params.Xs.stddev * params.q / params.Xe.stddev)
        return ceil(sqrt(k_lat * max(log(c), 0) / log(deltaf(beta)))) - k_lat

    @classmethod
    def optimize_blocksize(
        cls,
        params,
        p=2,
        k_enum=0,
        k_fft=0,
        red_cost_model=red_cost_model_default,
        log_level=5,
    ):
        """
        Optimizes the cost of the attack over the block size β and the number of samples m.

        The block size is optimized with m set to the output of ``mf``, restricted to the samples
        available. For `n < 2^{15}`, this is followed by a search over all m up to the number of
        samples available, and at most `2n`, for the block size found. In both steps m is at least
        `β - k_{lat}`, so that β does not exceed the lattice dimension `m + k_{lat}`.

        :param params: LWE parameters
        :param p: FFT modulus
        :param k_enum: Guessing dimension
        :param k_fft: FFT dimension
        :param red_cost_model: How to cost lattice reduction

        .. note :: This function assumes that the instance is normalized. p, k_enum and k_fft are
            fixed.

        EXAMPLES::

            >>> from estimator import *
            >>> from estimator.lwe_dual import MATZOV
            >>> params = schemes.Kyber512.normalize()
            >>> MATZOV.optimize_blocksize(params, p=5, k_fft=50)
            rop: ≈2^139.4, red: ≈2^139.2, guess: ≈2^135.9, β: 386, p: 5, ζ: 0, t: 50, β': 390, N: ≈2^80.6, m: 481
            >>> MATZOV.optimize_blocksize(params.updated(m=384), p=5, k_fft=50)
            rop: ≈2^141.5, red: ≈2^141.5, guess: ≈2^135.9, β: 396, p: 5, ζ: 0, t: 50, β': 397, N: ≈2^82.3, m: 380
            >>> MATZOV.optimize_blocksize(params.updated(m=256), p=5, k_fft=50)
            rop: ≈2^154.2, red: ≈2^154.2, guess: ≈2^135.9, β: 444, p: 5, ζ: 0, t: 50, β': 440, N: ≈2^91.1, m: 256

        """
        k_lat = params.n - k_fft - k_enum  # p.15
        f = partial(cls.cost, params=params, p=p, k_enum=k_enum, k_fft=k_fft, red_cost_model=red_cost_model)

        # we search over at most 2n samples, for large n we rely on ``mf`` alone
        search_m = params.n < 2**15
        m_max = min(params.m, 2 * params.n) if search_m else params.m

        precision = 1
        max_beta = max(min(m_max + k_lat, max_beta_global), 40 + precision)
        with local_minimum(40, max_beta, precision=precision, log_level=log_level) as it:
            for beta in it:
                m_min = min(max(1, beta - k_lat), m_max)
                m = max(m_min, min(m_max, cls.mf(params, beta, k_lat)))
                it.update(f(beta, m=m))
            cost = it.y

        if search_m:
            # ``mf`` minimizes the length of the dual vectors only, the cost of producing them
            # also depends on m
            beta = cost["beta"]
            m_min = min(max(1, beta - k_lat), m_max)
            with local_minimum(m_min, m_max + 1, suppress_bounds_warning=True, log_level=log_level) as it:
                for m in it:
                    it.update(f(beta, m=m))
                cost = min(cost, it.y)

        return cost

    def __call__(
        self,
        params: LWEParameters,
        red_cost_model=red_cost_model_default,
        log_level=1,
    ):
        """
        Optimizes cost of dual attack as presented in [MATZOV22]_.

        See also [AC:GuoJoh21]_.

        :param params: LWE parameters
        :param red_cost_model: How to cost lattice reduction

        The returned cost dictionary has the following entries:

        - ``rop``: Total number of word operations (≈ CPU cycles).
        - ``red``: Number of word operations in lattice reduction and
                   short vector sampling.
        - ``guess``: Number of word operations in guessing and FFT.
        - ``β``: BKZ block size.
        - ``ζ``: Number of guessed coordinates.
        - ``t``: Number of coordinates in FFT part mod `p`.
        - ``d``: Lattice dimension.
        - ``m``: Number of LWE samples used, at most the number of samples available.

        EXAMPLES::

            >>> from estimator import *
            >>> from estimator.lwe_dual import matzov
            >>> params = LWE.Parameters(n=64, q=2**16, Xs=ND.Binary, Xe=ND.DiscreteGaussian(3.2))
            >>> matzov(params)
            rop: ≈2^38.8, red: ≈2^38.6, guess: ≈2^35.5, β: 41, p: 2, ζ: 0, t: 20, β': 50, N: 1273.014, m: 16

        The number of samples used does not exceed the number of samples available::

            >>> matzov(params.updated(m=8))
            rop: ≈2^40.1, red: ≈2^40.1, guess: ≈2^20.9, β: 44, p: 2, ζ: 0, t: 0, β': 55, N: ≈2^11.4, m: 8

        """
        params = params.normalize()

        for p in early_abort_range(
            2,
            params.q,
            step=lambda x: max(1, x // 10),
            smallerf=lambda x, best: x < best,
            patience=3,
            abort_from=8 * params.Xs.stddev,
        ):
            for k_enum in early_abort_range(0, params.n, 10, patience=3):
                for k_fft in early_abort_range(0, params.n - k_enum[0], 10, patience=3):
                    cost = self.optimize_blocksize(
                        params,
                        p=p[0],
                        k_enum=k_enum[0],
                        k_fft=k_fft[0],
                        red_cost_model=red_cost_model,
                        log_level=log_level + 4,
                    )
                    if Logging.enabled("dual", log_level + 3):
                        Logging.log(
                            "dual",
                            log_level + 3,
                            f"t: {k_fft[0]}, {repr(cost)}",
                        )
                    k_fft[1].update(cost)
                if Logging.enabled("dual", log_level + 2):
                    Logging.log("dual", log_level + 2, f"ζ: {k_enum[0]}, {repr(k_fft[1].y)}")
                k_enum[1].update(k_fft[1].y)
            if Logging.enabled("dual", log_level + 1):
                Logging.log("dual", log_level + 1, f"p:{p[0]}, {repr(k_enum[1].y)}")
            p[1].update(k_enum[1].y)
        if Logging.enabled("dual", log_level):
            Logging.log("dual", log_level, f"{repr(p[1].y)}")
        return p[1].y


matzov = MATZOV()


def dual(
    params: LWEParameters,
    success_probability: float = 0.99,
    red_cost_model=red_cost_model_default,
):
    """
    Dual attack as in [PQCBook:MicReg09]_.

    :param params: LWE parameters.
    :param success_probability: The success probability to target.
    :param red_cost_model: How to cost lattice reduction.

    The returned cost dictionary has the following entries:

    - ``rop``: Total number of word operations (≈ CPU cycles).
    - ``mem``: Total amount of memory used by solver (in elements mod q).
    - ``red``: Number of word operations in lattice reduction.
    - ``δ``: Root-Hermite factor targeted by lattice reduction.
    - ``β``: BKZ block size.
    - ``prob``: Probability of success in guessing.
    - ``repetitions``: How often we are required to repeat the attack.
    - ``d``: Lattice dimension.

    """
    Cost.register_impermanent(
        rop=True,
        mem=False,
        red=True,
        beta=False,
        delta=False,
        m=True,
        d=False,
    )

    ret = DH.optimize_blocksize(
        solver=distinguish,
        params=params,
        zeta=0,
        h1=0,
        success_probability=success_probability,
        red_cost_model=red_cost_model,
        log_level=1,
    )
    del ret["zeta"]
    if "h1" in ret:
        del ret["h1"]
    ret["tag"] = "dual"
    return ret


def dual_hybrid(
    params: LWEParameters,
    success_probability: float = 0.99,
    red_cost_model=red_cost_model_default,
    mitm_optimization=False,
    opt_step=8,
    fft=False,
):
    """
    Dual hybrid attack from [INDOCRYPT:EspJouKha20]_.

    :param params: LWE parameters.
    :param success_probability: The success probability to target.
    :param red_cost_model: How to cost lattice reduction.
    :param mitm_optimization: One of "analytical" or "numerical". If ``True`` a default from the
           ``conf`` module is picked, ``False`` disables MITM.
    :param opt_step: Control robustness of optimizer.
    :param fft: use the FFT distinguisher from [AC:GuoJoh21]_. (ignored for sparse secrets)

    The returned cost dictionary has the following entries:

    - ``rop``: Total number of word operations (≈ CPU cycles).
    - ``mem``: Total amount of memory used by solver (in elements mod q).
    - ``red``: Number of word operations in lattice reduction.
    - ``δ``: Root-Hermite factor targeted by lattice reduction.
    - ``β``: BKZ block size.
    - ``ζ``: Number of guessed coordinates.
    - ``h1``: Number of non-zero components among guessed coordinates (if secret distribution is sparse)
    - ``prob``: Probability of success in guessing.
    - ``repetitions``: How often we are required to repeat the attack.
    - ``d``: Lattice dimension.
    - ``t``: Number of secrets to guess mod 2 (only if ``fft`` is ``True``)
    """

    if mitm_optimization is True:
        mitm_optimization = mitm_opt_default

    if mitm_optimization:
        solver = partial(mitm, optimization=mitm_optimization)
    else:
        solver = exhaustive_search

    ret = DH(
        solver=solver,
        params=params,
        success_probability=success_probability,
        red_cost_model=red_cost_model,
        opt_step=opt_step,
        fft=fft,
    )
    if mitm_optimization:
        ret["tag"] = "dual_mitm_hybrid"
    else:
        ret["tag"] = "dual_hybrid"
    return ret
