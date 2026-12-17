"""%run bots/evolve.py --colours 2 --seeds 0 1 2 3 4 5 6 7 8 9"""

import dataclasses
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from bots.config import Config
from bots.ctrnn import scale, split_genome, unpack, unscale
from bots.env import training_layouts
from bots.fitness import fitness, heldout_results
from bots.plots import plot_fitness, plot_trajectories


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


def silence_input(pops: jax.Array, k: int, cfg: Config) -> jax.Array:
    """Sets the weights from input k to 0 (gene 0) in both agents of every genome."""
    n = cfg.n_neurons
    g = slice(n * n + 2 * n, n * n + 2 * n + cfg.n_input_weights)
    agents = pops.reshape(*pops.shape[:-1], 2, cfg.params_per_agent)
    weights = agents[..., g].reshape(*agents.shape[:-1], cfg.n_inputs, -1).at[..., k, :].set(0.0)
    return agents.at[..., g].set(weights.reshape(*agents.shape[:-1], -1)).reshape(pops.shape)


def next_generation(key: jax.Array, pop: jax.Array, scores: jax.Array, cfg: Config) -> jax.Array:
    """The elites are kept unchanged, best first. The rest are mutated copies of them."""
    n_elite = round(cfg.pop_size * cfg.elite_fraction)
    elites = pop[jnp.argsort(-scores)[:n_elite]]
    parents = elites[jnp.arange(cfg.pop_size - n_elite) % n_elite]
    children = parents + cfg.mutation_std * jax.random.normal(key, parents.shape)
    return jnp.concatenate([elites, jnp.clip(children, -1.0, 1.0)])


def start(seeds: list[int], cfg: Config) -> tuple[jax.Array, jax.Array]:
    """A random key and a starting population for each seed."""

    def one(seed):
        key, init_key = jax.random.split(jax.random.key(seed))
        return key, initial_population(init_key, cfg)

    return jax.vmap(one)(jnp.array(seeds))


def evolve(cfg: Config, keys: jax.Array, pops: jax.Array, log_every: int = 50):
    """One population per seed, all run together. Returns the keys, the final populations and the fitness history."""

    def generation(key, pop):
        key, layout_key, mutate_key = jax.random.split(key, 3)
        layouts = training_layouts(layout_key, cfg)
        scores = jax.vmap(lambda g: fitness(g, layouts, cfg))(pop)
        return key, next_generation(mutate_key, pop, scores, cfg), scores

    print("compiling...", flush=True)
    step = jax.jit(jax.vmap(generation)).lower(keys, pops).compile()

    best, mean = [], []
    clock = time.time()
    for gen in range(cfg.generations):
        keys, pops, scores = step(keys, pops)
        best.append(scores.max(axis=1))
        mean.append(scores.mean(axis=1))
        if gen % log_every == 0 or gen == cfg.generations - 1:
            elapsed = time.time() - clock
            left = elapsed / (gen + 1) * (cfg.generations - gen - 1)
            line = " ".join(f"{b:.2f}" for b in best[-1])
            print(f"{gen:5d}/{cfg.generations}  best: {line}  ({elapsed / 60:.1f} min, ~{left / 60:.1f} min left)", flush=True)

    history = {"best": np.stack(best, axis=1), "mean": np.stack(mean, axis=1)}
    return keys, pops, history


def save_run(out: Path, cfg: Config, genome: jax.Array, history: dict):
    out.mkdir(parents=True, exist_ok=True)
    results = heldout_results(genome, cfg)
    if cfg.plastic:
        results["rule"] = {
            name: dict(zip(["eta", "A", "B", "C", "D"], unpack(genes, cfg).rule.tolist()))
            for name, genes in zip(["signaller", "receiver"], split_genome(genome, cfg))
        }
    (out / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=2))
    (out / "results.json").write_text(json.dumps(results, indent=2))
    np.save(out / "best_genome.npy", np.asarray(genome))
    np.savez(out / "history.npz", **history)
    success = " / ".join(f"{s:.2f}" for s in results["success"])
    print(f"{out}: success {success}, solved {results['solved']}", flush=True)
    plot_fitness(out, history)
    plot_trajectories(out, genome, cfg)


def run_folder(cfg: Config) -> str:
    options = {
        "pair": cfg.motor == "pair",
        "fullinput": cfg.full_input,
        "nomotorinput": not cfg.motor_input,
        "plastic": cfg.plastic,
        f"init{cfg.init_range:g}": cfg.init_range != 1.0,
        "centre": cfg.centre,
        f"curric{cfg.curriculum}": cfg.curriculum > 0,
    }
    names = [name for name, on in options.items() if on]
    return f"{cfg.n_colours}col/n{cfg.n_neurons}/" + ("_".join(names) or "base")


def main(cfg: Config, seeds: list[int]):
    keys, pops = start(seeds, cfg)
    outs = [Path("results") / run_folder(cfg) / f"s{seed}_g{cfg.generations}" for seed in seeds]

    if cfg.curriculum:
        first_cfg = dataclasses.replace(cfg, world_colours=2, generations=cfg.curriculum)
        keys, pops, first = evolve(first_cfg, keys, pops)
        for i, out in enumerate(outs):
            save_run(out / "stage1", first_cfg, pops[i, 0], {k: v[i] for k, v in first.items()})
        pops = silence_input(pops, first_cfg.n_world, cfg)  # blue's weights drifted unselected in stage 1

    rest_cfg = dataclasses.replace(cfg, generations=cfg.generations - cfg.curriculum)
    keys, pops, history = evolve(rest_cfg, keys, pops)
    if cfg.curriculum:
        history = {k: np.concatenate([first[k], v], axis=1) for k, v in history.items()}
    for i, out in enumerate(outs):
        save_run(out, cfg, pops[i, 0], {k: v[i] for k, v in history.items()})


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--colours", type=int, choices=[2, 3], default=Config.n_colours)
    parser.add_argument("--extra", type=int, default=Config.n_extra)
    parser.add_argument("--full-input", action="store_true")
    parser.add_argument("--no-motor-input", action="store_true")
    parser.add_argument("--motor", choices=["single", "pair"], default=Config.motor)
    parser.add_argument("--plastic", action="store_true")
    parser.add_argument("--init", type=float, default=Config.init_range)
    parser.add_argument("--centre", action="store_true")
    parser.add_argument("--curriculum", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--generations", type=int, default=Config.generations)
    args = parser.parse_args()
    if args.no_motor_input and not (args.full_input and args.motor == "pair"):
        parser.error("--no-motor-input needs --full-input and --motor pair")
    if args.curriculum and not (args.colours == 3 and args.curriculum < args.generations):
        parser.error("--curriculum needs --colours 3 and fewer generations than --generations")
    cfg = Config(
        n_colours=args.colours,
        n_extra=args.extra,
        full_input=args.full_input,
        motor_input=not args.no_motor_input,
        motor=args.motor,
        plastic=args.plastic,
        init_range=args.init,
        centre=args.centre,
        curriculum=args.curriculum,
        generations=args.generations,
    )
    main(cfg, args.seeds)
