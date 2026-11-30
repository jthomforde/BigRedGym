# AI-assisted: box-step reference math (beat clock, clock observations, foot
# paths, leg inverse kinematics) written from BOXSTEP_MATH.md Parts 1-3, so the
# training task and the robot deploy code share one copy.
"""Waltz box-step reference for the Go2.

Pure torch, no simulator imports. Every function is batched over N robots.
Symbols follow BOXSTEP_MATH.md:

    T_b  beat period (s)             k  beat within the box, 0..5
    s    beat fraction, 0 <= s < 1   sigma  swing fraction of a beat
    u    swing progress of a leg pair, 0..1
    q    foot progress over ground   p  body progress over ground
    d    step size (m)               h  standing height, g_c swing clearance

Leg order is FL, FR, RL, RR; joint order is hip, thigh, calf. Forward and
back beats bound (front/rear pairs); sideways beats pace (left/right pairs).
Body frame: x forward, y left, z up.
"""

import math

import torch

BEATS_PER_BOX = 6

# Beat schedule, MATH 1.3. Row k is beat k of the box.
BEAT_DIRECTIONS = torch.tensor(
    [
        [1.0, 0.0],  # 0 forward
        [0.0, -1.0],  # 1 right
        [0.0, 0.0],  # 2 hold
        [-1.0, 0.0],  # 3 back
        [0.0, 1.0],  # 4 left
        [0.0, 0.0],  # 5 hold
    ]
)
# Which legs (FL, FR, RL, RR) are in the lead pair on each beat. Forward and
# back beats bound (front and rear pairs, the leading end first); sideways
# beats pace (left and right pairs, the side of travel first). Holds: none.
BEAT_LEG_LEADS = torch.tensor(
    [
        [True, True, False, False],  # 0 forward: front pair leads (bound)
        [False, True, False, True],  # 1 right: right pair leads (pace)
        [False, False, False, False],  # 2 hold
        [False, False, True, True],  # 3 back: rear pair leads (bound)
        [True, False, True, False],  # 4 left: left pair leads (pace)
        [False, False, False, False],  # 5 hold
    ]
)
BEAT_IS_MOVING = torch.tensor([True, True, False, True, True, False])

# Leg geometry from go2.urdf, MATH 3.1.
HIP_OFFSET_M = 0.0955
LINK_LENGTH_M = 0.213
CALF_STRAIGHTEST_RAD = -0.83776
CALF_MOST_BENT_RAD = -2.7227
LEG_SIDE_SIGN = torch.tensor([1.0, -1.0, 1.0, -1.0])


def compute_beat_state(time_s, beat_period_s):
    """Return (beat_index (N,) long in 0..5, beat_fraction (N,) in [0, 1))."""
    beats_elapsed = time_s / beat_period_s
    beats_completed = torch.floor(beats_elapsed)
    beat_fraction = beats_elapsed - beats_completed
    beat_index = torch.remainder(beats_completed, BEATS_PER_BOX).long()
    return beat_index, beat_fraction


def compute_beat_clock(beat_fraction):
    """Return the music clock (N, 2): sin and cos of 2*pi*s.

    sin crosses zero upward exactly on each beat of the music.
    """
    beat_phase = 2.0 * math.pi * beat_fraction
    return torch.stack((torch.sin(beat_phase), torch.cos(beat_phase)), dim=1)


def compute_beat_of_box(beat_index):
    """Return which beat of the box it is (N, 6) as a one-hot float vector."""
    return torch.nn.functional.one_hot(beat_index, BEATS_PER_BOX).float()


def compute_swing_progress(beat_index, beat_fraction, swing_fraction):
    """Return u (N, 4) in [0, 1] for each leg (FL, FR, RL, RR). Zero on holds.

    The lead pair swings in [0, sigma), the follow pair in [sigma, 2 sigma).
    """
    is_moving = BEAT_IS_MOVING.to(beat_index.device)[beat_index]
    leg_leads = BEAT_LEG_LEADS.to(beat_index.device)[beat_index]
    lead_progress = torch.clamp(beat_fraction / swing_fraction, 0.0, 1.0)
    follow_progress = torch.clamp(
        (beat_fraction - swing_fraction) / swing_fraction, 0.0, 1.0
    )
    swing_progress = torch.where(
        leg_leads, lead_progress.unsqueeze(1), follow_progress.unsqueeze(1)
    )
    return swing_progress * is_moving.unsqueeze(1)


def compute_body_progress(beat_fraction, swing_fraction):
    """Return p (N,) in [0, 1]: option B, rest-to-rest over the two swings."""
    window_progress = torch.clamp(beat_fraction / (2.0 * swing_fraction), max=1.0)
    return 0.5 * (1.0 - torch.cos(math.pi * window_progress))


def compute_foot_offsets(
    beat_index, beat_fraction, swing_fraction, step_size_m, swing_clearance_m
):
    """Return each foot's offset from neutral (N, 4, 3) in metres.

    Horizontal: r = d * (q - p) * e_k. Vertical: g_c * sin(pi * u).
    """
    foot_progress = compute_swing_progress(beat_index, beat_fraction, swing_fraction)
    foot_ground_progress = 0.5 * (1.0 - torch.cos(math.pi * foot_progress))
    body_progress = compute_body_progress(beat_fraction, swing_fraction)
    direction = BEAT_DIRECTIONS.to(beat_fraction.device)[beat_index]

    relative_progress = foot_ground_progress - body_progress.unsqueeze(1)
    horizontal_offset = (
        step_size_m.reshape(-1, 1, 1)
        * relative_progress.unsqueeze(2)
        * direction.unsqueeze(1)
    )
    lift = swing_clearance_m * torch.sin(math.pi * foot_progress)
    return torch.cat((horizontal_offset, lift.unsqueeze(2)), dim=2)


def compute_scheduled_stance(beat_index, beat_fraction, swing_fraction):
    """Return (N, 4) bool, True where a foot is scheduled to be on the ground."""
    is_moving = BEAT_IS_MOVING.to(beat_index.device)[beat_index]
    leg_leads = BEAT_LEG_LEADS.to(beat_index.device)[beat_index]
    lead_swinging = is_moving & (beat_fraction < swing_fraction)
    follow_swinging = (
        is_moving
        & (beat_fraction >= swing_fraction)
        & (beat_fraction < 2.0 * swing_fraction)
    )
    leg_swinging = torch.where(
        leg_leads, lead_swinging.unsqueeze(1), follow_swinging.unsqueeze(1)
    )
    return ~leg_swinging


def compute_body_velocity(
    beat_index, beat_fraction, swing_fraction, step_size_m, beat_period_s
):
    """Return the reference body velocity d * dp/dt * e_k (N, 2) in m/s."""
    window = 2.0 * swing_fraction
    in_window = beat_fraction < window
    progress_rate_per_beat = (
        (math.pi / (2.0 * window)) * torch.sin(math.pi * beat_fraction / window)
    ) * in_window
    speed = step_size_m * progress_rate_per_beat / beat_period_s
    direction = BEAT_DIRECTIONS.to(beat_fraction.device)[beat_index]
    return speed.unsqueeze(1) * direction


def compute_neutral_foot_positions(standing_height_m, device="cpu"):
    """Return each foot's neutral position (4, 3) in its own hip frame.

    Directly below the thigh joint at the standing height: (0, side * l1, -h).
    """
    side_sign = LEG_SIDE_SIGN.to(device)
    return torch.stack(
        (
            torch.zeros(4, device=device),
            side_sign * HIP_OFFSET_M,
            torch.full((4,), -standing_height_m, device=device),
        ),
        dim=1,
    )


def solve_leg_joint_angles(foot_position_m):
    """Return joint angles (N, 12) for foot targets (N, 4, 3) in each hip frame.

    MATH 3.3-3.5. The knee is clamped to its joint limits, which also caps the
    leg at the reach limit; the leg then points at the target but falls short.
    """
    foot_x, foot_y, foot_z = foot_position_m.unbind(dim=2)
    side_offset = LEG_SIDE_SIGN.to(foot_position_m.device) * HIP_OFFSET_M

    leg_plane_length = torch.sqrt(
        torch.clamp(foot_y**2 + foot_z**2 - HIP_OFFSET_M**2, min=0.0)
    )
    hip_angle = torch.atan2(
        leg_plane_length * foot_y + side_offset * foot_z,
        side_offset * foot_y - leg_plane_length * foot_z,
    )

    thigh_to_foot_squared = foot_x**2 + leg_plane_length**2
    knee_cosine = torch.clamp(
        thigh_to_foot_squared / (2.0 * LINK_LENGTH_M**2) - 1.0,
        min=math.cos(CALF_MOST_BENT_RAD),
        max=math.cos(CALF_STRAIGHTEST_RAD),
    )
    calf_angle = -torch.arccos(knee_cosine)
    thigh_angle = torch.atan2(-foot_x, leg_plane_length) - 0.5 * calf_angle

    joint_angles = torch.stack((hip_angle, thigh_angle, calf_angle), dim=2)
    return joint_angles.reshape(foot_position_m.shape[0], 12)


def compute_foot_positions(joint_angles):
    """Return each foot's position (N, 4, 3) in its hip frame from (N, 12) angles.

    Forward kinematics, MATH 3.2. The inverse of solve_leg_joint_angles.
    """
    hip, thigh, calf = joint_angles.reshape(-1, 4, 3).unbind(dim=2)
    side_offset = LEG_SIDE_SIGN.to(joint_angles.device) * HIP_OFFSET_M
    foot_x = -LINK_LENGTH_M * (torch.sin(thigh) + torch.sin(thigh + calf))
    plane_z = -LINK_LENGTH_M * (torch.cos(thigh) + torch.cos(thigh + calf))
    foot_y = side_offset * torch.cos(hip) - plane_z * torch.sin(hip)
    foot_z = side_offset * torch.sin(hip) + plane_z * torch.cos(hip)
    return torch.stack((foot_x, foot_y, foot_z), dim=2)


def compute_reference_foot_positions(
    time_s,
    beat_period_s,
    swing_fraction,
    step_size_m,
    standing_height_m,
    swing_clearance_m,
):
    """Return the reference foot targets (N, 4, 3), each in its own hip frame.

    swing_fraction is sigma, one pair's swing as a fraction of the beat.
    """
    beat_index, beat_fraction = compute_beat_state(time_s, beat_period_s)
    foot_offsets = compute_foot_offsets(
        beat_index, beat_fraction, swing_fraction, step_size_m, swing_clearance_m
    )
    neutral_feet = compute_neutral_foot_positions(standing_height_m, time_s.device)
    return neutral_feet.unsqueeze(0) + foot_offsets


def compute_reference_joint_angles(
    time_s,
    beat_period_s,
    swing_fraction,
    step_size_m,
    standing_height_m,
    swing_clearance_m,
):
    """Return the absolute reference joint angles (N, 12) for the whole robot.

    time_s, beat_period_s and step_size_m are (N,) tensors; swing_fraction,
    standing_height_m and swing_clearance_m are floats.
    """
    foot_targets = compute_reference_foot_positions(
        time_s,
        beat_period_s,
        swing_fraction,
        step_size_m,
        standing_height_m,
        swing_clearance_m,
    )
    return solve_leg_joint_angles(foot_targets)
