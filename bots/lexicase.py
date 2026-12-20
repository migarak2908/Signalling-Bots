"""Epsilon-lexicase selection: each parent survives a filter on the trials in a random order, keeping at each trial
the genomes within epsilon of the best one still in the running. The best genome by fitness is kept unchanged. The
other children are mutated copies of the parents, as in the GA. The state is the population."""

import jax
import jax.numpy as jnp

from bots import ga
from bots.config import Config

init = ga.initial_population
around = ga.around
ask = ga.ask
best = ga.best


def epsilons(cases: jax.Array, cfg: Config) -> jax.Array:
    """Per trial: lexicase_epsilon if set, otherwise the median absolute deviation of the population's scores."""
    if cfg.lexicase_epsilon is not None:
        return jnp.full(cases.shape[1], cfg.lexicase_epsilon)
    return jnp.median(jnp.abs(cases - jnp.median(cases, axis=0)), axis=0)


def select(key: jax.Array, cases: jax.Array, eps: jax.Array) -> jax.Array:
    """The index of one parent, from cases of shape (pop_size, n_cases); higher scores are better."""
    order_key, pick_key = jax.random.split(key)

    def keep_near_best(alive, trial):
        score = cases[:, trial]
        top = jnp.where(alive, score, -jnp.inf).max()
        return alive & (score >= top - eps[trial]), None

    order = jax.random.permutation(order_key, cases.shape[1])
    alive, _ = jax.lax.scan(keep_near_best, jnp.ones(cases.shape[0], dtype=bool), order)
    return jax.random.choice(pick_key, cases.shape[0], p=alive / alive.sum())


def tell(key: jax.Array, pop: jax.Array, scored: jax.Array, scores: jax.Array, cfg: Config, cases: jax.Array) -> jax.Array:
    select_key, noise_key = jax.random.split(key)
    eps = epsilons(cases, cfg)
    parents = scored[jax.vmap(select, (0, None, None))(jax.random.split(select_key, cfg.pop_size - 1), cases, eps)]
    children = parents + cfg.mutation_std * jax.random.normal(noise_key, parents.shape)
    return jnp.concatenate([scored[jnp.argmax(scores)][None], jnp.clip(children, -1.0, 1.0)])
