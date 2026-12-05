"""Training entry point. Run from the project root (needs ./collision_meshes).

    .venv\\Scripts\\python.exe train.py --stage merged --procs 24

Stages: merged (the one network: normal games and freestyle drills, freestyle/merged.py), mixed (normal games only),
freestyle_air (freestyle drills only).

The stage is passed to worker processes through the FREESTYLE_STAGE environment variable.
"""
import argparse
import os

from freestyle.env import build_env


def make_env():
    if os.environ.get("FREESTYLE_STAGE") == "merged":
        from freestyle.merged import build_merged_env
        return build_merged_env()
    if os.environ.get("FREESTYLE_STAGE") == "freestyle_air":    # the separate freestyle network (freestyle/air.py)
        from freestyle.air import build_air_env
        return build_air_env()
    # stage comes from FREESTYLE_STAGE, opponent for normal games from FREESTYLE_OPPONENT
    if os.environ.get("FREESTYLE_STAGE") == "mixed" and os.environ.get("FREESTYLE_OPPONENT") == "chronos":
        from freestyle.opponent import ChronosOpponentEnv
        holder = []
        env = build_env(manager_out=holder)
        return ChronosOpponentEnv(env, holder[0])
    return build_env()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="mixed")
    p.add_argument("--procs", type=int, default=16)
    p.add_argument("--min-inference", type=float, default=0.9)  # share of workers the learner waits for each step
    p.add_argument("--p-play", type=float, default=0.85)  # V1.2: 85% games against Chronos, 15% drills
    p.add_argument("--opponent", default="chronos", choices=["chronos", "self"])
    p.add_argument("--chronos-frac", type=float, default=0.5)   # share of games against Chronos; the rest are self-play
    # after the copy of Chronos (distill.py) PPO takes small steps so it does not undo it
    p.add_argument("--policy-lr", type=float, default=None)     # match: 1e-5 (5e-5 wore the copy down); freestyle: 1e-4; 0 = critic only
    p.add_argument("--ent-coef", type=float, default=None)     # match: 0.002; freestyle: 0.005
    p.add_argument("--skip-drills", default="")  # V1.2 does its own kickoffs, saves and flicks again
    p.add_argument("--ts-per-iter", type=int, default=200_000)
    p.add_argument("--timesteps", type=int, default=50_000_000_000)  # V1.2 goal: 50 billion steps, aiming for GC1
    p.add_argument("--checkpoints", default=None)
    p.add_argument("--resume", default="latest", help="checkpoint folder to load, or 'latest', or 'none'")
    # merged: after each update normal play is pulled back to how it was (freestyle/anchor.py); 0 turns it off
    p.add_argument("--anchor-steps", type=int, default=15)
    a = p.parse_args()
    air, merged = a.stage == "freestyle_air", a.stage == "merged"
    if a.policy_lr is None:
        # merged: between the two; faster wears the match play down, slower learns the new touches too slowly
        a.policy_lr = 1e-4 if air else (2e-5 if merged else 1e-5)
    if a.ent_coef is None:
        a.ent_coef = 0.005 if air else (0.003 if merged else 0.002)
    os.environ["FREESTYLE_STAGE"] = a.stage
    os.environ["FREESTYLE_P_PLAY"] = str(a.p_play)
    os.environ["FREESTYLE_SKIP_DRILLS"] = a.skip_drills
    os.environ["FREESTYLE_OPPONENT"] = a.opponent
    os.environ["FREESTYLE_CHRONOS_FRAC"] = str(a.chronos_frac)
    ckpt = a.checkpoints or os.path.join("checkpoints", a.stage)

    if merged:
        from freestyle.air import MatchNet
        from freestyle.chronos_opponent import SharedNet
        MatchNet.build_cache()           # defends in the freestyle drills
        SharedNet.build_cache()          # Chronos, for the normal games
    elif air:
        from freestyle.air import MatchNet
        MatchNet.build_cache()           # the frozen match network that defends, once, before the workers start
    elif a.opponent == "chronos":
        from freestyle.chronos_opponent import SharedNet
        SharedNet.build_cache()          # once, before the workers start
    from rlgym_ppo import Learner
    learner = Learner(
        make_env,
        n_proc=a.procs,
        min_inference_size=max(1, int(a.procs * a.min_inference)),
        timestep_limit=a.timesteps,
        ts_per_iteration=a.ts_per_iter,
        exp_buffer_size=a.ts_per_iter * 3,
        ppo_batch_size=a.ts_per_iter,
        ppo_minibatch_size=50_000,
        ppo_epochs=2,
        ppo_ent_coef=a.ent_coef,
        policy_layer_sizes=(1024, 1024, 512, 512),
        critic_layer_sizes=(1024, 1024, 512, 512),
        policy_lr=a.policy_lr,
        critic_lr=2e-4,
        gae_gamma=0.9925,
        standardize_returns=True,
        standardize_obs=False,
        checkpoints_save_folder=ckpt,
        checkpoint_load_folder=(None if a.resume == "none" else a.resume),
        add_unix_timestamp=False,
        save_every_ts=1_000_000,       # so play.ps1 gets a fresh bot
        n_checkpoints_to_keep=25,      # still 25M steps of history
        log_to_wandb=False,
    )
    if merged and a.anchor_steps and a.policy_lr:
        from freestyle.anchor import MatchAnchor
        MatchAnchor.attach(learner, steps=a.anchor_steps)
    learner.learn()
