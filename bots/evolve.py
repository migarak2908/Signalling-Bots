"""%run bots/evolve.py --colours 2 --seeds 0 1 2 3 4 5 6 7 8 9"""

import dataclasses
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from bots import cma, ga, lexicase
from bots.config import Config
from bots.ctrnn import split_genome, unpack
from bots.env import training_layouts
from bots.fitness import SCORES, fitness, heldout_results
from bots.plots import plot_fitness, plot_trajectories
from bots.summarize import run_dirs, seed_of


def silence_input(pops: jax.Array, k: int, cfg: Config) -> jax.Array:
    """Sets the weights from input k to 0 (gene 0) in both agents of every genome."""
    n = cfg.n_neurons
    g = slice(n * n + 2 * n, n * n + 2 * n + cfg.n_input_weights)
    agents = pops.reshape(*pops.shape[:-1], 2, cfg.params_per_agent)
    weights = agents[..., g].reshape(*agents.shape[:-1], cfg.n_inputs, -1).at[..., k, :].set(0.0)
    return agents.at[..., g].set(weights.reshape(*agents.shape[:-1], -1)).reshape(pops.shape)


EVOLVERS = {"ga": ga, "cma": cma, "lexicase": lexicase}  # each has init, around, ask, tell and best
NETWORK = ["n_colours", "n_extra", "motor", "full_input", "motor_input", "plastic"]  # options that set the genome layout


def start_genomes(cfg: Config, seeds: list[int]) -> jax.Array:
    """Each seed's starting genome: the best genome of the run cfg.start_from, or, if it's a folder of runs, of the
    run with the same seed."""
    folder = Path("results", cfg.start_from)
    if (folder / "best_genome.npy").exists():
        runs = [folder] * len(seeds)
    else:
        listed = run_dirs(cfg.start_from)
        found = {seed_of(run): run for run in listed}
        if len(found) < len(listed):
            raise ValueError(f"{folder} has runs of different lengths: end it with /g<generations>")
        missing = [seed for seed in seeds if seed not in found]
        if missing:
            raise ValueError(f"{folder} has no runs for seeds {missing}")
        runs = [found[seed] for seed in seeds]
    for run in runs:
        saved = json.loads((run / "config.json").read_text())
        different = [name for name in NETWORK if saved.get(name, getattr(Config, name)) != getattr(cfg, name)]
        if different:
            raise ValueError(f"{run} has a different network: {', '.join(different)}")
    return jnp.array(np.stack([np.load(run / "best_genome.npy") for run in runs]))


def start(seeds: list[int], cfg: Config) -> tuple[jax.Array, jax.Array]:
    """A random key and a starting evolver state for each seed: from scratch, or around cfg.start_from's genomes."""
    evolver = EVOLVERS[cfg.evolver]

    def one(seed, genome=None):
        key, init_key = jax.random.split(jax.random.key(seed))
        if genome is None:
            return key, evolver.init(init_key, cfg)
        return key, evolver.around(init_key, genome, cfg)

    if cfg.start_from is None:
        return jax.vmap(one)(jnp.array(seeds))
    return jax.vmap(one)(jnp.array(seeds), start_genomes(cfg, seeds))


def evolve(cfg: Config, keys: jax.Array, states, log_every: int = 50):
    """One evolver per seed, all run together. Returns the keys, the final evolver states and the history:
    best and mean fitness, and best and mean default-mode score (plain), per generation."""
    evolver = EVOLVERS[cfg.evolver]

    def generation(key, state):
        key, layout_key, evolver_key = jax.random.split(key, 3)
        pop = evolver.ask(evolver_key, state, cfg)
        layouts = training_layouts(layout_key, cfg)
        scores, plain, cases = jax.vmap(lambda g: fitness(g, layouts, cfg))(pop)
        return key, evolver.tell(evolver_key, state, pop, scores, cfg, cases=cases), scores, plain

    print("compiling...", flush=True)
    step = jax.jit(jax.vmap(generation)).lower(keys, states).compile()

    best, mean, best_plain, mean_plain = [], [], [], []
    clock = time.time()
    for gen in range(cfg.generations):
        keys, states, scores, plain = step(keys, states)
        best.append(scores.max(axis=1))
        mean.append(scores.mean(axis=1))
        best_plain.append(plain.max(axis=1))
        mean_plain.append(plain.mean(axis=1))
        if gen % log_every == 0 or gen == cfg.generations - 1:
            elapsed = time.time() - clock
            left = elapsed / (gen + 1) * (cfg.generations - gen - 1)
            line = " ".join(f"{b:.2f}" for b in best[-1])
            print(f"{gen:5d}/{cfg.generations}  best: {line}  ({elapsed / 60:.1f} min, ~{left / 60:.1f} min left)", flush=True)

    history = {
        "best": np.stack(best, axis=1),
        "mean": np.stack(mean, axis=1),
        "best_plain": np.stack(best_plain, axis=1),
        "mean_plain": np.stack(mean_plain, axis=1),
    }
    return keys, states, history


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
        cfg.evolver: cfg.evolver != "ga",
        f"eps{cfg.lexicase_epsilon}": cfg.lexicase_epsilon is not None,
        f"contrast{cfg.contrast_weight:g}": cfg.score_mode == "contrast",
        f"worst{cfg.worst_weight:g}": cfg.worst_weight > 0,
        f"window{cfg.score_time:g}": cfg.score_time != 2.0,
    }
    names = [name for name, on in options.items() if on]
    if cfg.start_from:
        names.append("from-" + "-".join(Path(cfg.start_from).parts[2:]))
    return f"{cfg.n_colours}col/n{cfg.n_neurons}/" + ("_".join(names) or "base")


def main(cfg: Config, seeds: list[int]):
    best = jax.vmap(EVOLVERS[cfg.evolver].best)
    keys, states = start(seeds, cfg)
    outs = [Path("results") / run_folder(cfg) / f"s{seed}_g{cfg.generations}" for seed in seeds]

    if cfg.curriculum:
        first_cfg = dataclasses.replace(cfg, world_colours=2, generations=cfg.curriculum)
        keys, states, first = evolve(first_cfg, keys, states)
        genomes = best(states)
        for i, out in enumerate(outs):
            save_run(out / "stage1", first_cfg, genomes[i], {k: v[i] for k, v in first.items()})
        states = silence_input(states, first_cfg.n_world, cfg)  # blue's weights drifted unselected in stage 1

    rest_cfg = dataclasses.replace(cfg, generations=cfg.generations - cfg.curriculum)
    keys, states, history = evolve(rest_cfg, keys, states)
    if cfg.curriculum:
        history = {k: np.concatenate([first[k], v], axis=1) for k, v in history.items()}
    genomes = best(states)
    for i, out in enumerate(outs):
        save_run(out, cfg, genomes[i], {k: v[i] for k, v in history.items()})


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
    parser.add_argument("--start-from", default=Config.start_from)
    parser.add_argument("--evolver", choices=list(EVOLVERS), default=Config.evolver)
    parser.add_argument("--lexicase-epsilon", type=float, default=Config.lexicase_epsilon)
    parser.add_argument("--score", choices=list(SCORES), default=Config.score_mode)
    parser.add_argument("--contrast-weight", type=float, default=Config.contrast_weight)
    parser.add_argument("--worst-weight", type=float, default=Config.worst_weight)
    parser.add_argument("--score-time", type=float, default=Config.score_time)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--generations", type=int, default=Config.generations)
    args = parser.parse_args()
    if args.no_motor_input and not (args.full_input and args.motor == "pair"):
        parser.error("--no-motor-input needs --full-input and --motor pair")
    if args.curriculum and not (args.colours == 3 and args.curriculum < args.generations):
        parser.error("--curriculum needs --colours 3 and fewer generations than --generations")
    if args.evolver == "cma" and (args.init != Config.init_range or args.centre or args.curriculum):
        parser.error("--evolver cma starts from its own distribution and can't use --init, --centre or --curriculum")
    if args.start_from and (args.init != Config.init_range or args.centre or args.curriculum):
        parser.error("--start-from starts from saved genomes and can't use --init, --centre or --curriculum")
    if args.lexicase_epsilon is not None and (args.evolver != "lexicase" or args.lexicase_epsilon < 0):
        parser.error("--lexicase-epsilon needs --evolver lexicase and can't be negative")
    if args.contrast_weight != Config.contrast_weight and args.score != "contrast":
        parser.error("--contrast-weight needs --score contrast")
    if args.contrast_weight < 0 or args.worst_weight < 0:
        parser.error("--contrast-weight and --worst-weight can't be negative")
    if not Config.dt <= args.score_time <= Config.trial_time:
        parser.error(f"--score-time must be between {Config.dt:g} and {Config.trial_time:g}")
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
        start_from=args.start_from,
        evolver=args.evolver,
        lexicase_epsilon=args.lexicase_epsilon,
        score_mode=args.score,
        contrast_weight=args.contrast_weight,
        worst_weight=args.worst_weight,
        score_time=args.score_time,
        generations=args.generations,
    )
    main(cfg, args.seeds)
