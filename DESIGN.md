# Freestyle 1v1 RLBot - design

Goal: a 1v1 bot aiming at GC1+ with freestyle mechanics, trained with RLGym-PPO on RocketSim (offline, no online use).

Target mechanics: glued air dribbles, flip resets (aim 1-2), ceiling shots, precise corner aiming away from the
opponent, nexto-style flicks, double touches, the sideways wave-dash kickoff chain, wall dashes, consistent kickoff wins.

## Stages (curriculum)
1. basics      - driving, boost, aerials, shooting (plain self-play with shaped rewards)
2. drills      - per-mechanic state setters + rewards, with a reverse curriculum (train the end of a mechanic first,
                 then move the start backward until it begins from normal play)
3. setups      - wall roll / ball-off-wall / ceiling setups via shaped setup rewards + reverse curriculum
4. kickoffs    - the 5 kickoff spawns, reward first touch / wave-dash chain
5. replay pretraining (optional) - Ballchasing replays
6. mixed self-play - everything mixed, league of past versions

Fallback for setups that RL cannot find: scripted setup phase + learned touch.

## Layout
- freestyle/actions.py   lookup-table action parser (90 actions)
- freestyle/obs.py       advanced obs + ballistic ball prediction
- freestyle/rewards.py   reward functions (basics now, one module per mechanic later)
- freestyle/env.py       env factory per stage
- train.py               Learner entry point (run from project root: needs ./collision_meshes)
- eval/                  per-mechanic success tests (later)
- bot/                   RLBot wrapper (later)

## Phase 2 (after the main 5.4B-step run finishes) - requested 2026-12-01
Goal: Champ3+ level 1v1 play AND precise wall setups. The user says most setups happen off kickoffs, on the left and right walls.
- Kickoff -> wall setup drill: win the kickoff, play the ball to the left/right wall, roll up the wall with it
  (air dribble / flip reset follow-up). Reverse curriculum: ball already on the wall -> ball bounces to wall -> from kickoff.
  Challenged versions (opponent contests). Check left/right symmetry.
- Full 1v1 league self-play (past versions), boost control, challenge timing, fake resistance.
- Add opponent prediction + short frame history to the observation (needs a retrain).
- Evaluate: win rate vs own old checkpoints, vs community bots (RLBot botpack), and by the user playing it (needs bot wrapper).
Note: Champ3+ cannot be measured in the simulator; it is a goal, not a promise.

## Update 2026-12-01
- Goal extended: aim for Champ1+ 1v1 level (still a goal, not measurable in the simulator).
- Training mix changed from drills to 100% normal 1v1 games (`--p-play 1.0`, half of them start from a real kickoff) with freestyle bonus rewards
  inside normal play (`freestyle/play_rewards.py`: air-dribble streaks, flip reset + follow-up hit, ceiling/wall touches, flicks, double touches,
  wave dashes, precise shots away from the keeper, kickoff first touch). Bonuses are small and capped per episode.
  Drills remain in `drills.py` and can be mixed back in with `--p-play 0.5`. Switch the bonuses off with FREESTYLE_PLAY_BONUS=0.

## Phase 2 started 2026-12-02: full freestyling (user's definition; replaces the earlier Champ3+ note as the active phase)
- Training: 30% normal 1v1 games with freestyle bonuses, 70% freestyle drills (glued air dribble, flip reset, double touch, ceiling shot,
  wall dash, precision shot). Kickoff / flick / save / defense drills are off: Nexto's brain covers those in game.
- Phase 1 backup: checkpoints/keep/phase1.

## Chronos hand-over (2026-12-03)

User chose switching over learning. `bot/chronos_brain.py` reads ChronosV2 weights from the local RLBot bot pack (repo has no license: private offline use only, never share, nothing copied here). Order in `bot/bot.py`: Nexto (kickoff / save / flick) > Chronos (freestyle moments, or first to the ball) > stxry. `play.ps1 -ChronosOnly` = Chronos drives everything, `-NoChronos` = off. Compare with `switch_sim.py --who now|air|ours|all`; results in `eval_out/switch_*.txt` and `eval_out/bot_chronos_*.txt`. Chronos-only freestyled and scored clearly more than the three-way mix.

Setup priority (2026-12-03, user asked): with Chronos on, `Handover(setup_first=True)`: Nexto takes kickoffs, shots really going in, and flicks only with the opponent within 900. Sim, 90 min vs Nexto: flip resets 42 -> 59, air dribbles 21 -> 29, double touches 61 -> 101.

## stxry V1 (2026-12-03)

Frozen and compiled: `releases/stxry-v1/` (+ `releases/stxry-v1-backup.zip`), installed in `%LOCALAPPDATA%\RLBot5/bots/stxry-v1` so the RLBot GUI lists "stxry V1". Own network = step 3170102886. Entry point `bot/v1_main.py` (`--selftest` fingerprint 234f9843b12c1cc9). Contains Chronos weights: repo has no license; the user says its author gave permission (2026-12-03) for sharing as long as it is not published or shared publicly. The official zip to send is releases/stxry-v1-backup.zip. A botpack reset could remove the installed copy; re-copy `releases/stxry-v1/rlbot`.

## V1.1 and V1.2 (2026-12-03)

V1.1 (frozen: `releases/stxry-v1.1/`, `releases/stxry-v1.1.zip`, installed in the RLBot GUI): Nexto removed, Chronos also does
kickoffs, saves and flicks. Sim, 90 min: beat V1 182-145 and full Nexto 196-123.

V1.2 (in training, not released): the bot is stxry's own network only. Goal: 50B steps, aiming for GC1.
- `freestyle/opponent.py`: every normal game (p_play 0.85) is against Chronos, only stxry learns; 15% drills (all drills on).
- `freestyle/chronos_opponent.py`: Chronos in numpy with memory-mapped weights shared by all workers (identical actions;
  workers went from 5k to 18k env steps/s - a copy per process hit the memory bandwidth limit).
- `run_training.ps1`: keeper (restarts, High priority / BelowNormal while Rocket League is open, milestone copies every
  250M in `checkpoints/keep/milestones`). Stop with `-Stop` (stays stopped across reboots). Auto-starts at sign-in via "stxry training.lnk" in the Windows Startup folder.
- 24 workers, min_inference 0.4: ~9.3k steps/s (32: ~11k but only 1 GB memory headroom).
- Start point: step 3,220,104,640 (`checkpoints/keep/before_v12`), about 10% of goals against Chronos.
- Progress: `logs/vs_chronos/*.json` (recent_scored / recent_conceded; since step 3.34B also kickoff_* and open_*).
- Open-play fix (3,340,107,967; backup `checkpoints/keep/before_openplay`): by 3.33B stxry had only learned a quick kickoff
  goal (share vs the always-same Chronos from kickoff 8% -> 50%, from random spots still 3%) because 80% of games started
  at kickoff and Chronos never varied. Now Chronos samples its actions in training and 30% of games start from kickoff.
  Old score logs: `logs/vs_chronos_before_openplay_*`. Judge progress by open_scored / (open_scored + open_conceded):
  about 5% in the first minutes after the change. Tests (`chronos_test.py`) still use the non-sampling Chronos.
- 2026-12-04: checkpoints every 1M steps, 25 kept (train.py). `play.ps1` plays the newest complete one (unlimited match, user's choice);
  run_match.py deletes the `bot/snapshots` copy when the game closes or on Ctrl+C. Training checkpoints are untouched.
- 2026-12-04, user approved: copy Chronos into stxry's own network, then train past it (still V1.2, unreleased).
  `distill.py` (two rounds, 115M + 168M samples, 390 min; best round saved in `checkpoints/keep/distill_round2`). Best move,
  150 games each: vs sampling Chronos 55% (kickoff) / 51% (open play) of goals, vs best-move Chronos 37% / 34%; open
  play was 3-6% before. Then 30M steps critic-only (`--policy-lr 0`), then training from step 3,729,119,367 with 25% of
  games against Chronos, the rest self-play, policy lr 5e-5, entropy 0.002. Pre-copy V1.2: `checkpoints/keep/before_distill`.
  Do not share a copy-based build without asking its author again (their permission was given before the copying).
  Asked again 2026-12-05: its author agreed to publishing V1.2 (the copied network, none of Chronos's files), no credit needed.
- After 27M more steps (3,756,120,677): vs best-move Chronos 32% / 36%, vs sampling Chronos 52% / 38% (kickoff / open); overall 44% -> 40% over about 560 goals, so roughly held with a possible small dip. Re-test after a few hundred million steps; revert point checkpoints/keep/after_warmup.
- 2026-12-04 16:41: policy lr 5e-5 wore the copy down (best-move share 44% -> 40% -> 36% in 45M steps; sampled 22% -> 26%). User approved going back to checkpoints/keep/after_warmup (3,729,119,367) with policy lr 1e-5 and 50% of games vs Chronos. The dipped run is in checkpoints/keep/dipped_run_5e-5.
- Gentle run after 40M steps (3,769,121,069, 17:42): best-move share 45% (42/38/53/49) vs 44% right after copying: held. Saved in checkpoints/keep/gentle_1h.

## Freestyle network (2026-12-04)

See docs/superpowers/specs/2026-12-04-freestyle-network-design.md. To go back to training the match network:
write mixed into training_stage.txt and restart the keeper.

## Match rule: no setup off its own back wall (2026-12-05, user asked)

bot/core.py BackwallRule: from being up its own back wall (or own corners) until back on the floor, the bot may not jump or boost; saves are exempt. Applies to both networks in matches only (not training). The freestyle network also no longer keeps the car deep in its own end. Sim, 500 balls rolled into its own back wall: powered take-offs with the ball off that wall 425 -> 0 (19 drop beside it unpowered, 45 land and take off again from the floor); no own goals either way. Test: test_backwall_rule.py.


## One network (2026-12-05, user asked) - replaces the two-network setup above

The match network (3,778,121,503 steps) and the freestyle network (57,001,637 steps) are merged into one network
(143 inputs + 7 freestyle inputs, zero in normal play): `merge.py` teaches it what each of the two did (120 min on equal
amounts of play, then 36 min focused on the moments a match hands over to freestyling), `merge.py --export` makes
checkpoints/merged/3835123140. Sources: checkpoints/keep/merge_sources. Training: stage "merged"
(freestyle/merged.py, half the samples normal games, half freestyle drills).
Checked in the sim before training: vs Chronos 34.0% / 47.3% of goals (old match network 34.1% / 47.3%); reset drill like
the old freestyle network; reset goals in matches 32 vs 33-40.

Which moments are freestyle moments is still decided by the switch rule (core.FreestyleSwitch), which sets the inputs.

**Touches before the reset** (user asked): in the reset-chain drills, after the setup, three separate soft touches in the
air with the car upright and facing their net, then an air roll that brings the wheels under the ball, the reset, the goal
with that flip. A reset before the touches ends the attempt with a penalty (user approved 10:15: after 100M steps it was
taking the reset first and "touching" by tumbling into the ball). Touches are counted from the ball's change in speed
(core.TouchCounter, the same in the sim and the game; it saw 86% of the simulator's separate contacts before the next
rule), and only with the roof up and the nose towards their net, both within 60 degrees. Attempts that still need a
touch start with the ball coming down on the upright car. Training restarted from merged_before_touches at 10:20; the
lenient run is in checkpoints/keep/merged_lenient_touches_2026-12-05.
The bot applies the rule only if touch_rule_from.txt exists (first step it applies to); write it once a sim test shows
the touches (not yet: at 3,885M it still reset after about one touch).

**Match anchor** (freestyle/anchor.py): the trainer does not normalise advantages, so the drills' large rewards moved the
shared network and normal play fell from 34% / 47% to 25% / 37% vs Chronos in 70M steps. Now, after every PPO update, the
network is pulled back on normal-play states (freestyle inputs zero) to checkpoints/keep/merged_before_touches. Normal
play is held at that level, not improved, while this is on (`train.py --anchor-steps 0` turns it off). Log line:
"Match Anchor KL". Test: test_anchor.py. The degraded run is in checkpoints/keep/merged_degraded_2026-12-05.

play.ps1: the one network, freestyling on; -NoFreestyle plays straight; -Pair plays the saved two-network pair the user
rated at ~95% resets, ~80% scoring (checkpoints/keep/liked_pair_2026-12-05).
Tests: test_merged.py, test_merged_env.py.
