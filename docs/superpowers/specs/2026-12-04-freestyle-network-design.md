# stxry V1.2: a separate freestyle network

Status: built and training since 2026-12-04 19:54 (user approved). Differences from the plan are listed at the end.

## Goal (the user's definition of freestyling)

Carry the ball slowly toward the opponent's net and get 3+ flip resets, double taps and the like, ending in a goal.
No scripted mechanics. A drill only succeeds on a goal made with the move.

## Design: two networks that switch

| Network | Does | Training |
|---|---|---|
| Match | normal 1v1 | the copy of Chronos (frozen while the freestyle one trains) |
| Freestyle | the carry, resets, double tap | new, freestyle drills only |

Chronos itself is not in the bot.

**Takeover (default: only when it is safe).** The freestyle network takes the car when stxry reaches the ball clearly first,
the opponent is far from it, the ball is in the air, popped or on a wall, in the opponent's half or midfield, and stxry has
boost. It hands back when the ball is lost, drops to the ground, or the opponent gets close. Exact distances are tuned in
the simulator.

## Freestyle network

Starts from the current network's weights (it can already drive and fly); critic starts fresh.

Stages, each a drill with the reverse curriculum (easy end right next to the finish, hard end a full set-up):

1. Slow air-dribble carry to the net, from the wall or a pop, and score.
2. Carry, one flip reset, score with it.
3. Two resets.
4. Three or more resets.
5. Reset(s), then double tap off the backboard.

- A stage counts only as a goal made with that many resets (stage 5: with the second touch off the backboard).
- "Slow" means at least about 3 seconds of controlled carry before the finish; a hard shot straight at the net fails.
- Defender: parked off the net at first, then the frozen match network at higher levels.
- Earlier stages stay in the mix (about 30% of episodes) so they are not forgotten.

## Needed first

- **Reset counting.** Today's detector only sees the flip coming back after it was used, so two resets in a row without a
  flip between them count as one. It must count each separate wheels-on-ball contact in the air. Test it in the simulator
  with built situations before any training.
- A `freestyle_air` training stage in `train.py` / `freestyle/env.py`, its own checkpoint folder, and the keeper able to
  run it.
- The switch in `bot/bot.py` for two policy files.

## Progress checks and stop rule

Report per stage: success rate, drill level, resets per goal. Move on when a stage succeeds about 30% of the time at a
raised level. If a stage stays near zero after about 500M steps, stop, report it and decide together.

At the end: matches against Chronos in the simulator with and without the switch (the switch must not cost many goals),
and the user plays it.

## Costs and risks

- The match network stops training meanwhile (it was holding at about 45% of goals against Chronos, not clearly rising).
- Chaining 3+ resets is very hard for a trained bot. No promise it gets there; stages 1-2 are the likelier part.
- Why it may still do far better than before: flip-reset practice was only about 2% of episodes; here it is nearly all.
- The match network is copied from Chronos: ask its author again before sharing a build.

## As built

- The freestyle network has 5 extra inputs (resets done, resets wanted, double tap, backboard hit, carry time); without
  them it could not know when to finish. Reverse curriculum for chains pre-counts all but the last reset at the easy end.
- Resets must be 0.4 s apart to count (bouncing the wheels on the ball is not a chain).
- All five stages train side by side with their own difficulty levels instead of unlocking one after another.
- Code: freestyle/air.py, bot/core.py (ResetCounter, FreestyleSwitch), checkpoints/freestyle_air, logs/air.
- training_stage.txt chooses what the keeper trains (mixed or freestyle_air). Match network paused at step 3,778,121,503
  (checkpoints/keep/match_before_freestyle). play.ps1 -Freestyle adds the switch; it is off by default.
- Unverified: whether RLBot reports wheels-on-ball as on-ground in a real match, which the in-game reset count needs.
- 20:23 (17.8M steps): levels carry 1.00, one 0.93, two 0.69, three 0.47, double tap 0.56; goals 20-39%. Every reset goal still uses exactly 1 real reset (rest pre-counted) and no attempt has 3 real resets. Watch: if goals never use 2 real resets by ~100M, fix the curriculum (easy draws may be inflating the levels).

## Setups (added 2026-12-04 22:39, user approved)

The user: setups are the most important part; it cannot freestyle if it cannot set a shot up. A test showed the 72M
freestyle network had forgotten the wall setup (28% from the ground, match network 87%): no drill practised it.

- A third of the attempts in every drill start on the ground, ball going to a side wall (8 s to get airborne, +5 s overall).
  air_status.py column "setups from ground" = 2 s+ in the air with the ball after going up the wall.
- Levels move only on attempts at the drill's own difficulty (not easier draws, not ground starts). Before, two and
  three resets read as maxed while no goal had ever used two real resets.
- The match switch can also take over on the ground (setup_chance) and keeps the car for up to 6 s until airborne.
- Bug fixed (all stages): the simulator kept car state between episodes, so a demoed car sat out the next one (35 of 120
  in one check). Every episode now starts with a clean car.
- Restarted from the match network. Baseline for the new start in this environment: 78-85% setups from the ground.
  Previous run: checkpoints/keep/freestyle_before_setups (about 96M), logs/history/air_before_setups.
- Test: .venv\Scripts\python.exe test_freestyle_setup.py (stop training first: MatchNet's cache file is mapped).
- 30M check: the ground setup improved at the easy level (airborne with the ball 1 s+ 95% vs 82%, goals 79% vs 54%); at level 1 the ball is held 2 s+ in only 49% vs 86%. Recheck at about 150M.
