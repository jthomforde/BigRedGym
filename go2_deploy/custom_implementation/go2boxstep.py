# Started by Abha Bhole (jthomforde/BigRedGym#2) in the CustomConfig format.
# AI-assisted: completed with the beat clock, clock observations and the
# time-varying joint reference. Self-contained per the TA instructions (no
# imports of our env/config files): the math is a one-robot copy of
# gym/envs/go2/boxstep_reference.py, and
# gym/envs/go2/test_boxstep_deploy.py checks the copy matches training.
"""Go2 waltz box step: custom deploy implementation for task "go2boxstep".

Team: James Thomforde (jht224), Max Kinder (dmk299), Abha Bhole (ab2792).

Notes for course staff
----------------------
- Task: go2boxstep. Please use our log folder Nov29_21-17-16_ (model_1000.pt
  and its files/gym/envs snapshot) rather than retraining. It was trained for
  1000 iterations (``uv run --frozen scripts/train.py --task=go2boxstep
  --headless``).
- Beat clock: starts when the controller enters CUSTOM_CTRL (press "c" / A on
  beat 1 of the music) and runs at TEMPO_BPM. Before that it holds beat 1, so
  the reference is the standing pose.
- **Action space is customized.** The policy outputs corrections on top of a
  time-varying reference (absolute joint angles), and the training default
  posture is all zeros. The deploy code applies targets as
  ``action + cfg.default_dof_pos``, so update_custom_buffers writes the current
  reference into ``cfg.default_dof_pos`` every control step. For the same reason
  ``dof_pos_obs`` is overridden to the raw joint angles (training observes
  q - 0).
- **PD gains differ.** We trained with the Go2Cfg default, kp = 20, kd = 0.5
  (randomized +/-10 % and +/-20 %); DeployConfig defaults to kp = 30, kd = 2.
  We would prefer kp = 20, kd = 0.5. In simulation (8 robots, four boxes) the
  policy also handled kp = 30, kd = 2: no falls, near-full steps, every hold
  beat stable, but more hopping (all four feet off the ground on 17 % of
  moving beats instead of 10 %). Raising kp alone (30 / 0.5) was worse: more
  hopping and one of 8 robots fell, so please change kp and kd together. We
  did not retrain at 30 / 2 because at our 100 Hz training physics step,
  kd = 2 makes the simulated legs oscillate numerically; the 30 / 2 check above
  used a 500 Hz step.
- **Action smoothing.** Training has none; DeployConfig applies an EMA
  (0.095 s). It smooths only the corrections, not the reference.
"""

import math

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig
from go2_deploy.state import State

# ---------------------------------------------------------------------------
# Settings (Go2BoxStepCfg.boxstep at training time)
# ---------------------------------------------------------------------------
TEMPO_BPM = 70.0  # trained at 70 BPM
STEP_SIZE_M = 0.25  # trained on 0.25-0.30 m; deploy the smallest
SWING_FRACTION = 0.2 * 70.0 / 60.0  # one pair's swing, fraction of a beat
STANDING_HEIGHT_M = 0.30  # hip joint above the feet
SWING_CLEARANCE_M = 0.06  # swing foot lift

# ---------------------------------------------------------------------------
# Box schedule and leg geometry (boxstep_reference.py)
# ---------------------------------------------------------------------------
BEATS_PER_BOX = 6
# Body direction (x forward, y left) per beat: forward, right, hold, back,
# left, hold.
BEAT_DIRECTIONS = [
    (1.0, 0.0),
    (0.0, -1.0),
    (0.0, 0.0),
    (-1.0, 0.0),
    (0.0, 1.0),
    (0.0, 0.0),
]
# Legs (FL, FR, RL, RR) in the lead pair per beat. Forward/back bound (front
# and rear pairs, leading end first); sideways pace (left and right pairs,
# side of travel first).
BEAT_LEG_LEADS = [
    (True, True, False, False),  # forward: front pair leads
    (False, True, False, True),  # right: right pair leads
    (False, False, False, False),  # hold
    (False, False, True, True),  # back: rear pair leads
    (True, False, True, False),  # left: left pair leads
    (False, False, False, False),  # hold
]
BEAT_IS_MOVING = [True, True, False, True, True, False]

HIP_OFFSET_M = 0.0955
LINK_LENGTH_M = 0.213
CALF_STRAIGHTEST_RAD = -0.83776
CALF_MOST_BENT_RAD = -2.7227
LEG_SIDE_SIGN = [1.0, -1.0, 1.0, -1.0]  # FL, FR, RL, RR

# Unitree motor order -> canonical FL, FR, RL, RR (same as deploy_utility).
UNITREE_TO_CANONICAL_JOINT_IDX = torch.tensor([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])


def compute_beat_state(beat_time_s, beat_period_s):
    """Return (beat index 0..5, beat fraction in [0, 1))."""
    beats_elapsed = beat_time_s / beat_period_s
    beats_completed = math.floor(beats_elapsed)
    return int(beats_completed % BEATS_PER_BOX), beats_elapsed - beats_completed


def smooth_step(progress):
    """Rest-to-rest profile (1 - cos(pi x)) / 2 for x in [0, 1]."""
    return 0.5 * (1.0 - math.cos(math.pi * progress))


def clamp(value, low, high):
    return min(max(value, low), high)


def compute_foot_offsets(beat_index, beat_fraction):
    """Return each foot's (x, y, z) offset from neutral, FL, FR, RL, RR [m].

    Lead pair swings in [0, sigma), follow pair in [sigma, 2 sigma); the body
    moves rest to rest over [0, 2 sigma). Offset = d * (q - p) * e, lift
    g_c * sin(pi * u). Zero on hold beats.
    """
    if not BEAT_IS_MOVING[beat_index]:
        return [(0.0, 0.0, 0.0)] * 4
    sigma = SWING_FRACTION
    lead_progress = clamp(beat_fraction / sigma, 0.0, 1.0)
    follow_progress = clamp((beat_fraction - sigma) / sigma, 0.0, 1.0)
    body_progress = smooth_step(min(beat_fraction / (2.0 * sigma), 1.0))
    direction_x, direction_y = BEAT_DIRECTIONS[beat_index]
    offsets = []
    for leads in BEAT_LEG_LEADS[beat_index]:
        swing_progress = lead_progress if leads else follow_progress
        relative = STEP_SIZE_M * (smooth_step(swing_progress) - body_progress)
        lift = SWING_CLEARANCE_M * math.sin(math.pi * swing_progress)
        offsets.append((relative * direction_x, relative * direction_y, lift))
    return offsets


def solve_leg_joint_angles(foot_x, foot_y, foot_z, side_sign):
    """Return (hip, thigh, calf) for a foot target in the hip frame [rad].

    Closed-form leg IK (BOXSTEP_MATH.md 3.3-3.5), knee clamped to its limits.
    """
    side_offset = side_sign * HIP_OFFSET_M
    leg_plane_length = math.sqrt(max(foot_y**2 + foot_z**2 - HIP_OFFSET_M**2, 0.0))
    hip = math.atan2(
        leg_plane_length * foot_y + side_offset * foot_z,
        side_offset * foot_y - leg_plane_length * foot_z,
    )
    knee_cosine = clamp(
        (foot_x**2 + leg_plane_length**2) / (2.0 * LINK_LENGTH_M**2) - 1.0,
        math.cos(CALF_MOST_BENT_RAD),
        math.cos(CALF_STRAIGHTEST_RAD),
    )
    calf = -math.acos(knee_cosine)
    thigh = math.atan2(-foot_x, leg_plane_length) - 0.5 * calf
    return hip, thigh, calf


def compute_reference_angles(beat_time_s):
    """Return the absolute reference joint angles (12,) at beat_time_s."""
    beat_index, beat_fraction = compute_beat_state(beat_time_s, 60.0 / TEMPO_BPM)
    angles = []
    for side_sign, (dx, dy, dz) in zip(
        LEG_SIDE_SIGN, compute_foot_offsets(beat_index, beat_fraction)
    ):
        neutral_y = side_sign * HIP_OFFSET_M
        angles.extend(
            solve_leg_joint_angles(
                dx, neutral_y + dy, -STANDING_HEIGHT_M + dz, side_sign
            )
        )
    return torch.tensor(angles, dtype=torch.float)


class Go2BoxStepDeploy(CustomConfig):
    task_name = "go2boxstep"

    # Must match Go2BoxStepRunnerCfg.actor.obs (52 numbers).
    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
        "beat_clock_obs",
        "tempo_bpm",
        "beat_of_box_obs",
        "step_size",
    ]

    custom_obs_sizes = {
        "beat_clock_obs": 2,
        "tempo_bpm": 1,
        "beat_of_box_obs": BEATS_PER_BOX,
        "step_size": 1,
    }

    # Training uses zero default joint angles; the gait reference supplies the
    # posture. update_custom_buffers overwrites cfg.default_dof_pos with it.
    default_dof_pos = 12 * [0.0]

    # Go2BoxStepCfg.scaling at training time (observations are divided by these;
    # dof_pos_target is also the action scale).
    class DeployScaling:
        base_ang_vel = 0.3
        base_lin_vel = 0.4
        base_height = 0.3
        commands = [3, 1, 3]
        dof_pos = 4 * [1.0472, 2.53075, 0.94247]
        dof_pos_obs = 4 * [1.0472, 2.53075, 0.94247]
        dof_pos_target = 4 * [0.5236, 1.265375, 0.471235]
        dof_vel = 4 * [2.0, 2.0, 4.0]
        tau_ff = 4 * [23.7, 23.7, 45.43]
        tempo_bpm = 100.0
        reference_body_velocity = 0.4
        beat_displacement = 0.3

    def get_custom_buffers_dict(self):
        return {
            "beat_time": 0.0,  # seconds since beat 1 of the box
            "beat_start_time": -1.0,  # monotonic time of beat 1; -1 = not started
            "tempo_bpm": TEMPO_BPM,
            "step_size": STEP_SIZE_M,
            "gait_reference": compute_reference_angles(0.0),
        }

    def update_custom_buffers(self, main_controller, t):
        running = main_controller._state == State.CUSTOM_CTRL
        if running and main_controller.beat_start_time < 0.0:
            main_controller.beat_start_time = t
        elif not running:
            main_controller.beat_start_time = -1.0
        main_controller.beat_time = (
            t - main_controller.beat_start_time if running else 0.0
        )
        main_controller.gait_reference = compute_reference_angles(
            main_controller.beat_time
        )
        # Targets are applied as action + default_dof_pos: make that the reference.
        main_controller.cfg.default_dof_pos[:] = main_controller.gait_reference

    def get_custom_obs_pieces(self):
        return {
            "dof_pos_obs": self._get_obs_dof_pos_obs,
            "beat_clock_obs": self._get_obs_beat_clock,
            "tempo_bpm": self._get_obs_tempo_bpm,
            "beat_of_box_obs": self._get_obs_beat_of_box,
            "step_size": self._get_obs_step_size,
        }

    @staticmethod
    def _beat_state(main_controller):
        return compute_beat_state(
            main_controller.beat_time, 60.0 / main_controller.tempo_bpm
        )

    # Raw joint angles: the training default posture is zero (see notes above).
    @staticmethod
    def _get_obs_dof_pos_obs(main_controller, lowstate_msg):
        motor_states = lowstate_msg.motor_state
        joint_angles = torch.tensor([motor_states[i].q for i in range(12)])
        return joint_angles[UNITREE_TO_CANONICAL_JOINT_IDX]

    # Music clock: sin crosses zero upward on each beat.
    @staticmethod
    def _get_obs_beat_clock(main_controller, lowstate_msg):
        _, beat_fraction = Go2BoxStepDeploy._beat_state(main_controller)
        beat_phase = 2.0 * math.pi * beat_fraction
        return torch.tensor([math.sin(beat_phase), math.cos(beat_phase)])

    @staticmethod
    def _get_obs_tempo_bpm(main_controller, lowstate_msg):
        return torch.tensor([main_controller.tempo_bpm])

    # Which beat of the six-beat box it is, one-hot.
    @staticmethod
    def _get_obs_beat_of_box(main_controller, lowstate_msg):
        beat_index, _ = Go2BoxStepDeploy._beat_state(main_controller)
        one_hot = torch.zeros(BEATS_PER_BOX)
        one_hot[beat_index] = 1.0
        return one_hot

    @staticmethod
    def _get_obs_step_size(main_controller, lowstate_msg):
        return torch.tensor([main_controller.step_size])
