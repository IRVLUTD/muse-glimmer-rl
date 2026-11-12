"""
author: May Lynn Espinola
email : maylynnespinola {at} gmail {dot} com
LIBERO embodiment: bounded absolute-pose control and physical-state probes.
"""

from __future__ import annotations

import numpy as np

from ..config import TaskConfig
from ..reward import PhysicalState

# OSC_POSE action layout: [x y z  ax ay az  gripper]
# With controller.use_delta = False the first six entries are an ABSOLUTE
# target pose (position + axis-angle orientation), matching the paper's
# protocol. Gripper is -1 open / +1 close.
_ACTION_DIM = 7
_GRIPPER_IDX = 6
_OPEN, _CLOSE = -1.0, 1.0


class SceneResolutionError(RuntimeError):
    """Raised when the task's goal structure cannot be read."""


class LiberoEmbodiment:
    """One LIBERO task, one initial state, bounded absolute-pose moves."""

    def __init__(self, cfg: TaskConfig):
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self.cfg = cfg

        suite = benchmark.get_benchmark_dict()[cfg.benchmark]()
        self.task = suite.get_task(cfg.task_id)
        self.language: str = self.task.language

        bddl = (
            f"{get_libero_path('bddl_files')}/"
            f"{self.task.problem_folder}/{self.task.bddl_file}"
        )
        self.env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=cfg.image_size,
            camera_widths=cfg.image_size,
            camera_names=list(cfg.camera_names),
        )

        self.init_states = suite.get_task_init_states(cfg.task_id)
        if not 0 <= cfg.init_state_id < len(self.init_states):
            raise IndexError(
                f"init_state_id {cfg.init_state_id} out of range: task has "
                f"{len(self.init_states)} initial states"
            )

        self._rest_heights: dict[str, float] = {}
        self._home_orientation: np.ndarray | None = None
        self._sim_steps = 0

    # ------------------------------------------------------------------
    # handles
    # ------------------------------------------------------------------

    @property
    def _domain(self):
        """The robosuite/BDDL domain inside the LIBERO wrapper."""
        return self.env.env

    @property
    def _robot(self):
        return self._domain.robots[0]

    @property
    def sim_steps(self) -> int:
        return self._sim_steps

    @property
    def budget_exhausted(self) -> bool:
        return self._sim_steps >= self.cfg.max_sim_steps

    # ------------------------------------------------------------------
    # goal structure
    # ------------------------------------------------------------------

    def goals(self) -> list:
        return self._domain.parsed_problem["goal_state"]

    def _moves(self) -> list[tuple[str, str, bool]]:
        """(object, destination, satisfied) for every two-argument goal.

        A BDDL goal like ("In", "alphabet_soup_1", "basket_1_contain_region")
        names what must move and where it must end up.
        """
        out = []
        for g in self.goals():
            if len(g) == 3:
                out.append(
                    (str(g[1]), str(g[2]), bool(self._domain._eval_predicate(g)))
                )
        return out

    def describe(self) -> dict:
        moves = self._moves()
        return {
            "task": self.language,
            "n_init_states": int(len(self.init_states)),
            "goals": [" ".join(map(str, g)) for g in self.goals()],
            "objects_to_move": [a for a, _, _ in moves],
            "destinations": [b for _, b, _ in moves],
            "cameras": list(self.cfg.camera_names),
        }

    # ------------------------------------------------------------------
    # geometry
    # ------------------------------------------------------------------

    def position(self, name: str) -> np.ndarray | None:
        """World position of an object body, or of a region site.

        Destinations are often regions rather than bodies -- a basket's
        target is `basket_1_contain_region`, which has a site and no body.
        Looking only in obj_body_id would miss exactly the thing carry
        distance is measured against.
        """
        domain = self._domain
        try:
            if name in getattr(domain, "obj_body_id", {}):
                return np.asarray(
                    domain.sim.data.body_xpos[domain.obj_body_id[name]], dtype=float
                )
            site = domain.object_sites_dict[name]
            return np.asarray(domain.sim.data.get_site_xpos(site.name), dtype=float)
        except (AttributeError, KeyError, ValueError):
            return None

    def hand_position(self) -> np.ndarray:
        return np.asarray(self._robot.controller.ee_pos, dtype=float)

    def hand_orientation(self) -> np.ndarray:
        """Current end-effector orientation as an axis-angle vector."""
        import robosuite.utils.transform_utils as T

        return np.asarray(
            T.quat2axisangle(T.mat2quat(self._robot.controller.ee_ori_mat)),
            dtype=float,
        )

    def is_grasping(self, name: str) -> bool:
        """Contact-based grasp check against both finger pads.

        Not a proximity proxy: 'near the object' is farmable by hovering,
        and holding reward would be paid for never closing the fingers.
        """
        obj = getattr(self._domain, "objects_dict", {}).get(name)
        if obj is None:
            return False
        try:
            return bool(
                self._domain._check_grasp(
                    gripper=self._robot.gripper, object_geoms=obj
                )
            )
        except Exception:
            return False

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    def reset(self, start=None) -> dict:
        """Restore a Start, or the config's initial state when given None."""
        self.env.reset()
        # A previous episode switches this controller to absolute mode.
        # The settling action below is a zero *delta*, including on reset 2+.
        self._robot.controller.use_delta = True

        if start is not None and start.sim_state is not None:
            obs = self.env.set_init_state(
                np.asarray(start.sim_state, dtype=float)
            )
        else:
            index = self.cfg.init_state_id if start is None else start.init_state
            obs = self.env.set_init_state(self.init_states[index])
        self._sim_steps = 0

        # Settle before measuring: set_init_state can leave objects a
        # millimetre above the table, so the first frame would catch them
        # mid-drop and the rest heights would be wrong.
        #
        # The gripper command matters for demo starts: a state captured
        # mid-carry must settle CLOSED, or the hand opens and drops the
        # object before the first decision.
        settle_gripper = _OPEN if start is None else start.settle_gripper
        hold = np.zeros(_ACTION_DIM, dtype=np.float64)
        hold[_GRIPPER_IDX] = settle_gripper
        for _ in range(10):
            obs, _, _, _ = self.env.step(hold)
            self._sim_steps += 1

        # Absolute pose control from here on. Must come after the settle
        # loop: the zero action above is a delta command.
        self._robot.controller.use_delta = False

        moves = self._moves()
        if not moves:
            raise SceneResolutionError(
                "no two-argument goal conditions found for "
                f"{self.cfg.benchmark} task {self.cfg.task_id}. "
                f"goal_state = {self.goals()}"
            )

        self._home_orientation = self.hand_orientation()
        self._rest_heights = {}
        for name, _, _ in moves:
            pos = self.position(name)
            if pos is not None:
                self._rest_heights[name] = float(pos[2])

        return obs

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # acting
    # ------------------------------------------------------------------

    def _step(self, action: np.ndarray) -> dict:
        obs, _, _, _ = self.env.step(action)
        self._sim_steps += 1
        return obs

    def _pose_action(self, position: np.ndarray, gripper_cmd: float) -> np.ndarray:
        action = np.zeros(_ACTION_DIM, dtype=np.float64)
        action[:3] = position
        action[3:6] = (
            self._home_orientation
            if self._home_orientation is not None
            else self.hand_orientation()
        )
        action[_GRIPPER_IDX] = gripper_cmd
        return action

    def move_to(self, target, gripper: float) -> tuple[dict, bool]:
        """Command an absolute pose, clipped to one step's travel.

        Returns (observation, truncated_by_sim_budget).

        Clipping lives here rather than in the parser: the parser records
        what the model asked for, the embodiment decides what is
        physically allowed in one call. Keeping both makes 'asked for
        40 cm, moved 10 cm' visible in the log.

        Orientation is held at the pose captured on reset. The model
        commands position only, which is the paper's protocol -- letting
        it command orientation too would add three axes it has no way to
        observe.
        """
        start = self.hand_position()
        delta = np.asarray(target, dtype=float) - start
        distance = float(np.linalg.norm(delta))
        if distance > self.cfg.max_step_distance_m:
            delta *= self.cfg.max_step_distance_m / distance
        goal = start + delta

        grip_cmd = _CLOSE if gripper >= 0.5 else _OPEN
        action = self._pose_action(goal, grip_cmd)
        obs = None

        for _ in range(self.cfg.sim_steps_per_move):
            if self.budget_exhausted:
                return (obs if obs is not None else self.observe()), True
            obs = self._step(action)
            if float(np.linalg.norm(goal - self.hand_position())) < (
                self.cfg.move_tolerance_m
            ):
                break

        # Hold the pose and the gripper command so a close completes --
        # fingers need several physics steps, and exiting the moment the
        # position error is small is how you get a policy that reaches
        # perfectly and never picks anything up.
        for _ in range(self.cfg.settle_steps):
            if self.budget_exhausted:
                break
            obs = self._step(action)

        return (obs if obs is not None else self.observe()), False

    def idle(self, steps: int | None = None) -> dict:
        """Advance physics holding the current pose and gripper state."""
        action = self._pose_action(
            self.hand_position(),
            float(np.sign(self._robot.gripper.current_action[-1]) or _OPEN),
        )
        obs = None
        for _ in range(self.cfg.settle_steps if steps is None else steps):
            if self.budget_exhausted:
                break
            obs = self._step(action)
        return obs if obs is not None else self.observe()

    def observe(self) -> dict:
        return self._domain._get_observations()

    def images(self, obs: dict) -> dict[str, np.ndarray]:
        """Camera frames, upright.

        agentview is stored rotated 180 degrees, so it needs BOTH axes
        reversed. Flipping only the rows mirrors it instead, and the
        policy learns a coordinate frame that does not match the world.
        """
        out: dict[str, np.ndarray] = {}
        for camera in self.cfg.camera_names:
            key = f"{camera}_image"
            if key not in obs:
                continue
            frame = np.asarray(obs[key])
            out[key] = (frame[::-1, ::-1] if camera == "agentview" else frame).copy()
        return out

    # ------------------------------------------------------------------
    # the contract with reward.py
    # ------------------------------------------------------------------

    def read_state(self) -> PhysicalState:
        moves = self._moves()
        satisfied = [ok for _, _, ok in moves]
        pending = [(a, b) for a, b, ok in moves if not ok]

        held = next((ab for ab in pending if self.is_grasping(ab[0])), None)

        reach: float | None = None
        carry: float | None = None
        lift = 0.0

        if held is not None:
            name, destination = held
            here, there = self.position(name), self.position(destination)
            if here is not None and there is not None:
                carry = float(np.linalg.norm(here - there))
            if here is not None and name in self._rest_heights:
                lift = float(here[2] - self._rest_heights[name])
        elif pending:
            hand = self.hand_position()
            distances = [
                float(np.linalg.norm(hand - pos))
                for name, _ in pending
                if (pos := self.position(name)) is not None
            ]
            reach = min(distances) if distances else None

        return PhysicalState(
            success=bool(self.env.check_success()),
            n_satisfied=sum(satisfied),
            n_conditions=len(satisfied),
            holding_target=held is not None,
            lift_height_m=lift,
            reach_distance_m=reach,
            carry_distance_m=carry,
        )
