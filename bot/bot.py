"""RLBot v5 wrapper for the freestyle policy.

Env var FREESTYLE_POLICY overrides the policy file (default: bot/PPO_POLICY.pt).
Env var FREESTYLE_SAMPLE=1 samples actions instead of taking the argmax.
The policy is one network for match play and freestyling: when it is safe to freestyle, the switch sets its freestyle
inputs, otherwise they are zero. FREESTYLE_SWITCH=0 keeps them zero. FREESTYLE_TOUCHES=1: it has learned that touches
come before the first flip reset.
Env var FREESTYLE_AIR_POLICY: the older two-network setup (play.ps1 -Pair), a separate network that does the freestyling.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import core  # noqa: E402
from scripts import KickoffScript  # noqa: E402

from rlbot.flat import ControllerState, GamePacket  # noqa: E402
from rlbot.managers import Bot  # noqa: E402

HERE = Path(__file__).parent


class StxryBot(Bot):
    def initialize(self):
        path = os.environ.get("FREESTYLE_POLICY") or str(HERE / "PPO_POLICY.pt")
        self.policy = core.Policy(path)
        self.table = core.make_lookup_table()
        air = os.environ.get("FREESTYLE_AIR_POLICY")
        self.air = core.Policy(air) if air else None
        driver = self.air or self.policy
        # who freestyles: the separate network of the old pair, or the one network if it has the freestyle inputs
        self.freestyle = os.environ.get("FREESTYLE_SWITCH", "1") == "1" and driver.obs_dim > 143
        self.switch = core.switch_for(driver.obs_dim, os.environ.get("FREESTYLE_TOUCHES") == "1")
        self.backwall = core.BackwallRule()
        self.grounded_only = core.no_jump_or_boost(self.table)     # what is left while the back wall rule applies
        self.sample = os.environ.get("FREESTYLE_SAMPLE") == "1"
        self.orange = self.team == 1
        # RLBot orders boost pads by (y, x); training used the simulator's order. Build the permutation by position.
        sim = np.array(json.load(open(HERE / "sim_pads.json")))
        rl = np.array([[p.location.x, p.location.y] for p in self.field_info.boost_pads])
        self.pad_perm = np.array([int(np.argmin(np.linalg.norm(rl - s[:2], axis=1))) for s in sim])  # sim index -> rlbot index
        assert len(set(self.pad_perm.tolist())) == len(sim), "boost pad matching failed"
        self.prev_action = np.zeros(8, dtype=np.float32)
        # the learned policy does its own kickoffs; FREESTYLE_SCRIPT_KICKOFF=1 turns the scripted speedflip back on
        self.script_kickoff = os.environ.get("FREESTYLE_SCRIPT_KICKOFF", "0") == "1"
        self.ko = KickoffScript()
        self.last_frame = -10_000
        self.last_controller = ControllerState()
        self.logger.info("loaded policy %s (%d obs dims), team=%d, index=%d", path, self.policy.obs_dim, self.team, self.index)

    def get_output(self, packet: GamePacket) -> ControllerState:
        frame = packet.match_info.frame_num
        if 0 <= frame - self.last_frame < core.TICK_SKIP:
            return self.last_controller
        if not packet.balls or len(packet.players) < 2:
            return self.last_controller
        enemy_idx = next((i for i, p in enumerate(packet.players) if p.team != self.team), None)
        if enemy_idx is None:
            enemy_idx = 1 - self.index if len(packet.players) == 2 else self.index
        me = core.car_from_packet(packet.players[self.index])
        enemy = core.car_from_packet(packet.players[enemy_idx])
        ball = core.ball_from_packet(packet.balls[0])
        row = None
        if self.script_kickoff:
            if int(packet.match_info.match_phase) == 2:  # MatchPhase.Kickoff: from the whistle until the first touch
                body, bball = (me.body.inverted(), ball.inverted()) if self.orange else (me.body, ball)
                right = np.cross(body.up, body.fwd)
                row = self.ko.act(body.pos, body.fwd, right, me.on_ground, bball.pos, float(np.linalg.norm(bball.vel)))
            else:
                self.ko.reset()
        if row is None:
            pads = np.array([1.0 if packet.boost_pads[j].is_active else 0.0 for j in self.pad_perm], dtype=np.float64)
            obs = core.build_obs(me, enemy, ball, pads, self.prev_action, self.orange)
            extra = self.switch.step(me, enemy, ball, self.orange) if self.freestyle else None
            allowed = self.grounded_only if self.backwall.step(me, ball, self.orange) else None
            driver = self.policy if extra is None or self.air is None else self.air
            a = driver.act(core.policy_input(obs, extra), deterministic=not self.sample, allowed=allowed)
            row = self.table[a]
        self.prev_action = row
        self.last_frame = frame
        self.last_controller = ControllerState(
            throttle=float(row[0]), steer=float(row[1]), pitch=float(row[2]), yaw=float(row[3]), roll=float(row[4]),
            jump=bool(row[5]), boost=bool(row[6]), handbrake=bool(row[7]))
        return self.last_controller


if __name__ == "__main__":
    StxryBot("stxry/stxry").run()
