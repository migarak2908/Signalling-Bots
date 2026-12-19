import dataclasses

import jax
import jax.numpy as jnp

from bots.config import Config
from bots.env import random_layouts
from bots.rollout import all_trials


def landmark_distances(positions: jax.Array, landmark_x: jax.Array, cfg: Config) -> jax.Array:
    """The receiver's distance to each landmark over the last score_steps steps, shape (score_steps, n_colours)."""
    return jnp.abs(positions[-cfg.score_steps:, 1, None] - landmark_x)


def closeness(distances: jax.Array, cfg: Config) -> jax.Array:
    return jnp.maximum(0.0, 1.0 - distances / cfg.score_range)


def default_score(positions: jax.Array, landmark_x: jax.Array, colour: jax.Array, cfg: Config) -> jax.Array:
    """Mean closeness to the target, counting 0 at steps where a wrong landmark is nearer. From 0 to 1."""
    distances = landmark_distances(positions, landmark_x, cfg)
    to_target = distances[:, colour]
    wrong_nearer = (distances < to_target[:, None]).any(axis=1)
    return jnp.where(wrong_nearer, 0.0, closeness(to_target, cfg)).mean()


def contrast_score(positions: jax.Array, landmark_x: jax.Array, colour: jax.Array, cfg: Config) -> jax.Array:
    """Mean of closeness to the target minus contrast_weight * closeness to the closest wrong landmark.
    From -contrast_weight to 1."""
    near = closeness(landmark_distances(positions, landmark_x, cfg), cfg)
    wrong = jnp.arange(landmark_x.size) != colour
    return (near[:, colour] - cfg.contrast_weight * jnp.where(wrong, near, 0.0).max(axis=1)).mean()


SCORES = {"default": default_score, "contrast": contrast_score}


def score(positions: jax.Array, landmark_x: jax.Array, colour: jax.Array, cfg: Config) -> jax.Array:
    return SCORES[cfg.score_mode](positions, landmark_x, colour, cfg)


def success(positions: jax.Array, landmark_x: jax.Array, colour: jax.Array, cfg: Config) -> jax.Array:
    return jnp.abs(positions[-1, 1] - landmark_x[colour]) <= cfg.success_radius


def evaluate(genome: jax.Array, layouts: jax.Array, cfg: Config, hide_colour: bool = False):
    """Scores, successes and default-mode scores, each shape (n_layouts, n_world)."""
    positions = all_trials(genome, layouts, cfg, hide_colour, last=cfg.score_steps)
    colours = jnp.arange(cfg.n_world)

    def grid(fn):
        per_colour = jax.vmap(lambda p, c, x: fn(p, x, c, cfg), (0, 0, None))
        return jax.vmap(per_colour, (0, None, 0))(positions, colours, layouts)

    return grid(score), grid(success), grid(default_score)


def fitness(genome: jax.Array, layouts: jax.Array, cfg: Config) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The fitness that evolution selects on, the mean default-mode score, which is comparable across settings,
    and the score of every trial (the cases for lexicase selection)."""
    scores, _, plain = evaluate(genome, layouts, cfg)
    w = cfg.worst_weight
    return (scores.mean() + w * scores.mean(axis=0).min()) / (1 + w), plain.mean(), scores.ravel()


def heldout_success(genome: jax.Array, cfg: Config, hide_colour: bool = False) -> list[float]:
    """Success per colour on the fixed held-out layouts, each run with every target colour."""
    layouts = random_layouts(jax.random.key(cfg.test_seed), cfg.test_layouts, cfg)
    return evaluate(genome, layouts, cfg, hide_colour)[1].mean(axis=0).tolist()


def heldout_results(genome: jax.Array, cfg: Config) -> dict:
    success = heldout_success(genome, cfg)
    small_dt = heldout_success(genome, dataclasses.replace(cfg, dt=cfg.test_dt))
    return {
        "success": success,
        "success_small_dt": small_dt,
        "success_no_signal": heldout_success(genome, cfg, hide_colour=True),
        "solved": min(success + small_dt) >= cfg.solved_success,
    }
