"""CMA-ES, following Hansen's tutorial (arXiv:1604.00772), with genes clipped to [-1, 1].

Each generation the population is the mean followed by samples from N(mean, sigma^2 cov). Only the samples
update the distribution; the mean is there so its score is recorded and it can be saved as the result.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from bots.config import Config


class State(NamedTuple):
    mean: jax.Array  # (n,) centre of the search
    sigma: jax.Array  # overall step size
    cov: jax.Array  # (n, n) shape of the search: which gene combinations to try
    path_sigma: jax.Array  # (n,) recent steps, whitened: long means take bigger steps, short means smaller
    path_cov: jax.Array  # (n,) recent steps: cov is stretched along it
    gen: jax.Array


class Settings(NamedTuple):
    weights: np.ndarray
    mu_eff: float
    c_sigma: float
    d_sigma: float
    c_c: float
    c_1: float
    c_mu: float
    chi_n: float


def settings(cfg: Config) -> Settings:
    """The tutorial's default learning rates for n genes and pop_size - 1 samples."""
    n, n_samples = cfg.genome_size, cfg.pop_size - 1
    mu = n_samples // 2
    weights = np.log((n_samples + 1) / 2) - np.log(np.arange(1, mu + 1))
    weights /= weights.sum()
    mu_eff = 1 / (weights**2).sum()
    c_sigma = (mu_eff + 2) / (n + mu_eff + 5)
    c_1 = 2 / ((n + 1.3) ** 2 + mu_eff)
    return Settings(
        weights=weights,
        mu_eff=mu_eff,
        c_sigma=c_sigma,
        d_sigma=1 + 2 * max(0, np.sqrt((mu_eff - 1) / (n + 1)) - 1) + c_sigma,
        c_c=(4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n),
        c_1=c_1,
        c_mu=min(1 - c_1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((n + 2) ** 2 + mu_eff)),
        chi_n=np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2)),
    )


def eig(cov: jax.Array) -> tuple[jax.Array, jax.Array]:
    """cov = vecs @ diag(d**2) @ vecs.T"""
    vals, vecs = jnp.linalg.eigh(cov)
    return vecs, jnp.sqrt(jnp.maximum(vals, 1e-20))


def init(key: jax.Array, cfg: Config) -> State:
    n = cfg.genome_size
    zeros = jnp.zeros(n)
    return State(zeros, jnp.asarray(cfg.cma_sigma), jnp.eye(n), zeros, zeros, jnp.asarray(0))


def around(key: jax.Array, genome: jax.Array, cfg: Config) -> State:
    """A starting search centred on the genome, with the GA's mutation size as the step size."""
    return init(key, cfg)._replace(mean=genome, sigma=jnp.asarray(cfg.mutation_std))


def ask(key: jax.Array, state: State, cfg: Config) -> jax.Array:
    vecs, d = eig(state.cov)
    z = jax.random.normal(key, (cfg.pop_size - 1, cfg.genome_size))
    samples = state.mean + state.sigma * (z * d) @ vecs.T
    return jnp.clip(jnp.vstack([state.mean, samples]), -1.0, 1.0)


def tell(key: jax.Array, state: State, pop: jax.Array, scores: jax.Array, cfg: Config, cases=None) -> State:
    s = settings(cfg)
    n = cfg.genome_size
    best = jnp.argsort(-scores[1:])[: len(s.weights)]
    y = (pop[1:][best] - state.mean) / state.sigma  # the best samples' steps, before sigma
    step = s.weights @ y

    vecs, d = eig(state.cov)
    whiten = (vecs / d) @ vecs.T
    path_sigma = (1 - s.c_sigma) * state.path_sigma + np.sqrt(s.c_sigma * (2 - s.c_sigma) * s.mu_eff) * whiten @ step
    length = jnp.linalg.norm(path_sigma)
    gen = state.gen + 1
    stalled = length / jnp.sqrt(1 - (1 - s.c_sigma) ** (2 * gen)) >= (1.4 + 2 / (n + 1)) * s.chi_n
    h = 1.0 - stalled  # pauses the path_cov update while the step size is growing fast

    path_cov = (1 - s.c_c) * state.path_cov + h * np.sqrt(s.c_c * (2 - s.c_c) * s.mu_eff) * step
    rank_one = jnp.outer(path_cov, path_cov) + (1 - h) * s.c_c * (2 - s.c_c) * state.cov
    rank_mu = (y.T * s.weights) @ y
    cov = (1 - s.c_1 - s.c_mu) * state.cov + s.c_1 * rank_one + s.c_mu * rank_mu

    return State(
        mean=state.mean + state.sigma * step,
        sigma=state.sigma * jnp.exp(s.c_sigma / s.d_sigma * (length / s.chi_n - 1)),
        cov=(cov + cov.T) / 2,
        path_sigma=path_sigma,
        path_cov=path_cov,
        gen=gen,
    )


def best(state: State) -> jax.Array:
    return jnp.clip(state.mean, -1.0, 1.0)
