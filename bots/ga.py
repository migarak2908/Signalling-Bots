"""The genetic algorithm: truncation selection with elitism, Gaussian mutation, no crossover. The state is the population."""

import jax
import jax.numpy as jnp

from bots.config import Config
from bots.ctrnn import scale, unscale


def initial_population(key: jax.Array, cfg: Config) -> jax.Array:
    n = cfg.n_neurons
    w = slice(0, n * n)
    theta = slice(n * n, n * n + n)
    tau = slice(n * n + n, n * n + 2 * n)
    rule = slice(n * n + 2 * n + cfg.n_input_weights, None)

    genes = jax.random.uniform(key, (cfg.pop_size, 2, cfg.params_per_agent), minval=-1.0, maxval=1.0)
    spread = jnp.full(cfg.params_per_agent, cfg.init_range).at[tau].set(1.0).at[rule].set(1.0)
    genes = genes * spread
    if cfg.centre:
        weights = scale(genes[..., w], cfg.param_range).reshape(cfg.pop_size, 2, n, n)
        biases = -weights.sum(axis=2) / 2
        genes = genes.at[..., theta].set(jnp.clip(unscale(biases, cfg.param_range), -1.0, 1.0))
    return genes.reshape(cfg.pop_size, cfg.genome_size)


def next_generation(key: jax.Array, pop: jax.Array, scores: jax.Array, cfg: Config) -> jax.Array:
    """The elites are kept unchanged, best first. The rest are mutated copies of them."""
    n_elite = round(cfg.pop_size * cfg.elite_fraction)
    elites = pop[jnp.argsort(-scores)[:n_elite]]
    parents = elites[jnp.arange(cfg.pop_size - n_elite) % n_elite]
    children = parents + cfg.mutation_std * jax.random.normal(key, parents.shape)
    return jnp.concatenate([elites, jnp.clip(children, -1.0, 1.0)])


init = initial_population


def around(key: jax.Array, genome: jax.Array, cfg: Config) -> jax.Array:
    """A starting population of the genome and pop_size - 1 mutated copies of it."""
    children = genome + cfg.mutation_std * jax.random.normal(key, (cfg.pop_size - 1, genome.size))
    return jnp.concatenate([genome[None], jnp.clip(children, -1.0, 1.0)])


def ask(key: jax.Array, pop: jax.Array, cfg: Config) -> jax.Array:
    return pop


def tell(key: jax.Array, pop: jax.Array, scored: jax.Array, scores: jax.Array, cfg: Config, cases=None) -> jax.Array:
    return next_generation(key, scored, scores, cfg)


def best(pop: jax.Array) -> jax.Array:
    return pop[0]
