# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""B2W specific configuration for navigation environment."""

import os

from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.sensors import patterns
from isaaclab.assets import RigidObjectCfg
import isaaclab.sim as sim_utils

from isaaclab_nav_task.navigation.navigation_env_cfg import (
    NavigationEnvCfg,
    RewardsCfg,
    apply_multimesh_blocker_depth_camera,
)
from isaaclab_nav_task.navigation.config.path_aware import (  # noqa: F401
    EVAL_TERRAIN_COLS,
    EVAL_TERRAIN_ROWS,
    HEADING_LOOKAHEAD_M,
    blocker_mode,
    apply_static_blocker_terrain_env,
    apply_path_aware_v2,
    insert_obs_terms,
)
from isaaclab_nav_task.navigation.mdp.navigation.detour_reward import (
    blocker_asset_name,
    blocker_height_m,
    blocker_size_classes,
    detour_progress_weight,
    detour_reward_enabled,
)
import isaaclab_nav_task.navigation.mdp as mdp

from isaaclab_nav_task.navigation.assets import B2W_CFG, ISAACLAB_NAV_TASKS_ASSETS_DIR  # isort: skip


LEG_JOINT_NAMES = [".*hip_joint", ".*thigh_joint", ".*calf_joint"]
WHEEL_JOINT_NAMES = [".*foot_joint"]

# Deployment RealSense D435 depth model, shared with the Go2W v1.6 task (2026-12-04).
# The intrinsics are the measured 848x480 K resized to 64x40; the pose is 16 deg down + 3.5 deg
# roll. The *height above the ground* is matched to Go2W's measured 0.498 m: B2W's base_link sits
# at 0.75 m, so the offset is negative (the mount is at leg level, which is what "same camera
# height as Go2W" means for this taller robot).
DEPLOY_CAMERA_HEIGHT_M = 0.498
B2W_BASE_HEIGHT_M = 0.75
DEPLOY_CAMERA_POS = (0.285, 0.0, DEPLOY_CAMERA_HEIGHT_M - B2W_BASE_HEIGHT_M)
DEPLOY_CAMERA_ROT = (0.9898061986, 0.0302413145, 0.1391081894, -0.0042501396)
DEPLOY_CAMERA_FX = 32.25380951503538
DEPLOY_CAMERA_FY = 35.61358133951823
DEPLOY_CAMERA_CX = 31.826275519604952
DEPLOY_CAMERA_CY = 20.370235443115234



@configclass
class B2WRewardsCfg(RewardsCfg):
    """B2W rewards: follow the planned path, with bounded autonomy to go around what is not on it.

    Design spec: `docs/archive/2026-12-07/agent_doing.md` section 2.5. Every term is multiplied by `dt` (0.2 s) by the
    reward manager and every `Episode_Reward/*` log entry is divided by `max_episode_length_s` (90 s).

    Per-episode budget (an ideal 25 m path is ~125 steps):

      progress_along_path : 1.2 per metre paid by the gated path tracker  ~+30
      progress (direct)   : 0.15 per metre of straight-line gain          ~+2.5
      heading_progress    : 1.0 per radian turned towards the path tangent ~+3 on a 180 deg start
      goal_dwell_progress : +25 total, paid 3.125 per dwell step           +25
      path_deviation      : -0.15 per metre beyond a 1.5 m corridor        ~0 when within 1.5 m
      velocity_at_goal    : -1.0 x speed inside 0.8 m                      -(arrive slowly)
      time_out            : -50 on a true 90 s horizon timeout              -50
      episode_termination : -50 on a crash / flip / fall                    -50

    **There is no positive reward for occupying the goal radius** (v1.1). Every `reach_goal*` term is
    weighted 0: a per-step income near the terminal state, combined with "completing ends the
    episode", makes "orbit the goal and never finish" the optimal policy - measured as 34.2/episode
    of in-goal income against a 5.4 completion bonus in the v1 run. The v1.3 dwell potential below
    is not an occupancy term: it pays each new dwell step once, through a high-water mark, so the
    episode total stays bounded by 25 however long the robot mills around.

    The path term *dominates* the direct one (roughly 10:1 in favour of the path, instead of the
    previous 22:1 against it), which is what makes the path a binding constraint rather than a hint.
    """

    # --- path following ---
    # `per_metre=True` divides by dt so the weight is literally "return per metre of paid progress"
    # (the reward manager would otherwise multiply it back down by dt = 0.2).
    progress_along_path = RewTerm(
        func=mdp.progress_along_path,
        weight=1.2,
        params={"command_name": "robot_goal", "probability": 1.0, "per_metre": True},
    )
    # Optional extra payment on the privileged detour route (world-path active episodes only).
    # Default weight 0 keeps every existing run bit-for-bit; set `GO2W_DETOUR_PROGRESS_WEIGHT`
    # (per metre, same gating as `progress_along_path`) to amplify detour-following.
    detour_path_progress = RewTerm(
        func=mdp.detour_path_progress,
        weight=detour_progress_weight(),
        params={"command_name": "robot_goal", "per_metre": True},
    )
    path_deviation_penalty = RewTerm(
        func=mdp.path_deviation_penalty,
        # 0.5 m (restored 2026-12-18; v1.2 had widened it to 1.5 m so the policy could leave the
        # path to go around a new obstacle). That detour is now handled by the detour reward and
        # the relax-mask exemption (`path_deviation_penalty` is multiplied by `(1 - relax)`), so
        # the wide dead band only made a permanent off-path lane free. 0.5 m leaves room for normal
        # tracking (eval median ~0.15 m, p90 ~0.32 m). Cap 2.0 keeps a gradient all the way out
        # so gross shortcuts still cost something.
        weight=-0.15,
        params={"command_name": "robot_goal", "corridor_radius": 0.5, "cap": 2.0},
    )

    # --- goal ---
    # Kept small on purpose: this is the term that let the robot ignore the path entirely when it
    # outweighed the path reward 22:1 per episode.
    progress = RewTerm(
        func=mdp.progress_to_goal,
        weight=0.15,
        params={"command_name": "robot_goal", "ignore_when_relaxed": True},
    )
    # v1.1: **zeroed**. Any positive reward for *occupying* the goal radius is a farmable income
    # stream, and completing the dwell terminates the episode - so for any per-step income the
    # rational policy is "stay inside, never finish" (measured: in-goal income 34.2/episode vs a
    # 5.4 completion bonus, 53 of 200 episodes stopping exactly one step short of the dwell).
    # A speed gate is not enough: a slow orbit still collects most of it. The only positive event
    # near the goal now is the dwell potential below; `velocity_at_goal` penalises loitering.
    # `RewardManager` skips terms whose weight is 0, so nothing is even evaluated.
    reach_goal = RewTerm(
        func=mdp.reach_goal_direct,
        weight=0.0,
        params={"command_name": "robot_goal", "distance_threshold": 0.5},
    )
    # v1.3: **partial credit instead of a one-shot pulse.** The all-or-nothing +25 turned "try to
    # finish" into a bet: with a timeout at -50 and a crash at -10 the break-even success probability
    # is p* = (C_crash - C_to) / (B - C_to) = 0.53, and v1p2 ran at p ~ 0.26 once its critic could see
    # the -50 (crash rate 0.31 -> 0.49). Paying 3.125 for every new dwell step, bounded by a
    # high-water mark, keeps the episode total at 25 while giving the braking behaviour a gradient:
    # trying is then worth >= -50 + partial credit whatever p is, so it strictly dominates giving up.
    goal_dwell_progress = RewTerm(
        func=mdp.goal_dwell_progress,
        weight=1.0,
        params={"command_name": "robot_goal", "bonus": 25.0},
    )
    # Dense *negative* term inside the radius: it pays nothing for being there, but gives the
    # "arrive slowly" gradient that the zeroed shaping terms used to provide by accident.
    # v1.4: -1.0 (was -0.2) and covering the full 0.8 m dwell radius. At -0.2 the term was ~10x too
    # weak to compete with the dwell credit, so the policy braked by commanding reverse at 1.4 m/s
    # while inside the radius and was carried out the far side (v1p3 diagnosis).
    velocity_at_goal = RewTerm(
        func=mdp.velocity_at_goal_penalty,
        weight=-1.0,
        params={"command_name": "robot_goal", "distance_threshold": 0.8},
    )
    # v1.5-F3c: **stopping is not free.** A crash costs -50 now, a timeout -50 after 450 steps
    # (~-32 in today's value at gamma 0.999), so standing still beats trying whenever the policy
    # expects to crash - which is exactly what it does on staircases and narrow doors (every v1p4
    # timeout is a frozen episode; shuffling depth removes all of them). A standstill window costs
    # 0.5/step, i.e. about -45 over a full horizon, while leaving the goal-radius stop exempt.
    # F3 measured the instantaneous velocity and never fired (0.0000 over 1.4M env-steps): the
    # actions are velocity commands scaled by 1.5 m/s, so at the exploration noise the robot is
    # never momentarily still. The window state lives on the command term (net displacement and yaw
    # change per `standstill_window_s`); `Metrics/robot_goal/standstill_*` report whether it fires.
    standstill_penalty = RewTerm(
        func=mdp.standstill_penalty,
        weight=-0.5,
        params={"command_name": "robot_goal"},
    )
    blocked_standstill_penalty = RewTerm(
        func=mdp.blocked_standstill_penalty,
        weight=-1.5 if detour_reward_enabled() else 0.0,
        params={"command_name": "robot_goal"},
    )
    # R4: small once-per-episode bonus after actually advancing past a blocked segment.
    # 0.5 is deliberately small next to the 1.2/m path progress and the -50 collision cost.
    rejoin_bonus = RewTerm(
        func=mdp.rejoin_bonus,
        weight=1.0,
        params={
            "command_name": "robot_goal",
            "bonus": 0.5,
            "min_block_steps": 2,
            "min_advance_m": 0.1,
        },
    )
    # Heading potential towards the path tangent (see `mdp.heading_progress_to_path`). Without it the
    # only heading gradient in the table points at the *goal*, and a path that starts behind the robot
    # gives it no reason to turn (P0 D4/D5: 120-180 deg episodes freeze 15-30x more than aligned ones).
    heading_progress_to_path = RewTerm(
        func=mdp.heading_progress_to_path,
        weight=1.0,
        params={"command_name": "robot_goal", "lookahead_m": HEADING_LOOKAHEAD_M},
    )
    # Terminal shaping around the goal radius: **zeroed in v1.1** for the same reason as
    # `reach_goal`. `instant_arrive` (which dropped the legacy latch) stays in the params so the
    # config still records what these terms used to do.
    reach_goal_xy_soft = RewTerm(
        func=mdp.reach_goal_xyz,
        weight=0.0,
        params={
            "command_name": "robot_goal",
            "sigmoid": 2.5,
            "T_r": 1.0,
            "probability": 0.01,
            "flat": False,
            "ratio": False,
            "instant_arrive": True,
        },
    )
    reach_goal_xy_tight = RewTerm(
        func=mdp.reach_goal_xyz,
        weight=0.0,
        params={
            "command_name": "robot_goal",
            "sigmoid": 0.25,
            "T_r": 0.2,
            "probability": 0.01,
            "flat": True,
            "ratio": False,
            "instant_arrive": True,
        },
    )

    # --- motion costs (unchanged: already below the reward for moving) ---
    action_rate_l1 = RewTerm(func=mdp.action_rate_l1, weight=-0.02)
    lateral_movement = RewTerm(
        func=mdp.lateral_movement,
        weight=-0.02,
        params={"command_name": "robot_goal", "ignore_when_relaxed": True},
    )

    # 90 s horizon timeout. Every reward term is multiplied by `dt` (0.2 s), so a weight of -50 paid
    # **-10**, not the -50 the budget assumed: with a -10 timeout, letting the clock run out while
    # collecting path progress and heading income was cheaper than finishing (measured -5.93 per
    # episode in both v1 and v1.1 against a 0.6 timeout rate => -10 per timeout). -250 * 0.2 = -50.
    time_out_penalty = RewTerm(func=mdp.episode_time_out, weight=-250.0)

    # v1.3: **crash and timeout must cost the same.** `mdp.is_terminated` reads
    # `termination_manager.terminated`, which only collects the `time_out=False` terms
    # (`base_contact`, `large_pitch_angle`) - this is the crash/flip price and nothing else. It paid
    # -10 against a -50 horizon timeout, so giving up by driving into a wall was 5x cheaper than
    # running out the clock: "walk the path, then crash" is worth about +9.7/episode, against
    # -11.2 for attempting the dwell at p=0.26, which is why the crash rate tracked the success rate
    # down in v1p2 (0.31 -> 0.49). At -50 for both exits, trying is worth
    # `p*25 + (1-p)*(credit - 50)`, which beats crashing for every p because the partial dwell credit
    # is never below zero. -250 * 0.2 = -50.
    episode_termination = RewTerm(func=mdp.is_terminated, weight=-250.0)


@configclass
class B2WNavigationEnvCfg(NavigationEnvCfg):
    # Go2W's deployment config (`Go2WRewardsCfg`) inherits the base `RewardsCfg` and is untouched.
    # `Go2WNavigationEnvCfg_Paper` deliberately inherits this class, so it gets this reward set too.
    rewards: B2WRewardsCfg = B2WRewardsCfg()
    # Depth-noise camera model key into `ROBOT_CAMERA_CONFIGS`. Subclasses that need a different
    # camera (the unified Go2W v1.6 RealSense task) override this; the default keeps B2W's ZED-X.
    camera_noise_config: str = "realsense_d435_deploy"

    def __post_init__(self):
        super().__post_init__()

        from isaaclab_nav_task.navigation.mdp.observations import initialize_depth_noise_generator
        from isaaclab_nav_task.navigation.mdp.depth_utils.camera_config import get_camera_config

        camera_noise = getattr(self, "camera_noise_config", "b2w") or "b2w"
        initialize_depth_noise_generator(robot_name=camera_noise, use_jit_precompiled=False)

        camera_config = get_camera_config(camera_noise)
        CAMERA_RESOLUTION = camera_config.resolution

        self.scene.robot = B2W_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        self.scene.raycast_camera.prim_path = "{ENV_REGEX_NS}/Robot/base_link"
        # Same RealSense model and same height above ground as the Go2W v1.6 task (see the module
        # constants): 0.498 m above the ground, 16 deg down, +3.5 deg roll, measured intrinsics.
        self.scene.raycast_camera.offset.pos = DEPLOY_CAMERA_POS
        self.scene.raycast_camera.offset.rot = DEPLOY_CAMERA_ROT
        self.scene.raycast_camera.pattern_cfg = patterns.PinholeCameraPatternCfg.from_ros_camera_info(
            fx=DEPLOY_CAMERA_FX,
            fy=DEPLOY_CAMERA_FY,
            cx=DEPLOY_CAMERA_CX,
            cy=DEPLOY_CAMERA_CY,
            width=64,
            height=40,
            downsample_factor=1,
        )
        self.scene.height_scanner_critic.prim_path = "{ENV_REGEX_NS}/Robot/base_link"

        self.terminations.base_contact.params = {"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link", ".*hip", ".*thigh"]), "threshold": 1.0}

        self.actions.velocity_command.low_level_position_action = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*hip_joint", ".*thigh_joint", ".*calf_joint"], scale=0.5, use_default_offset=True)
        self.actions.velocity_command.low_level_velocity_action = mdp.JointVelocityActionCfg(asset_name="robot", joint_names=[".*foot_joint"], scale=5.0, use_default_offset=True)
        self.actions.velocity_command.low_level_policy_file = os.path.join(ISAACLAB_NAV_TASKS_ASSETS_DIR, "Policies", "locomotion", "b2w", "policy_b2w_new_2.pt")

        self.rewards.joint_acc_l2_joint.params = {"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES+WHEEL_JOINT_NAMES)}

        self.terminations.base_contact.params = {"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link", ".*hip", ".*thigh"]), "threshold": 1.0}

        self.events.randomize_low_pass_filter_alpha.params = {
            "alpha_range": (0.1, 0.6),
            "action_term": "velocity_command",
            "per_dimension": True,
            "alpha_range_vx": (0.1, 0.6),
            "alpha_range_vy": (0.1, 0.6),
            "alpha_range_omega": (0.1, 0.6),
        }

        # --- path-aware v2 layer (docs/archive/2026-12-07/agent_doing.md stages B/C) ------------------------------
        # Path pipeline, path categories, seg padding, termination rule, 90 s horizon and the two
        # extra observation terms all live in the shared layer so B2W and Go2W cannot drift apart.
        apply_path_aware_v2(self)

        # --- v1.6 terrain: long stairs + narrow door (2026-12-04) ---------------------------------
        # Same deployment geometry as the Go2W v1.6 task, so a B2W navigation policy is trained on
        # what the robot will meet. Step height is capped at 0.18 m: the B2W v1.6 policy transfers to
        # this geometry (steep-episode SR 0.61 / 0.48 / 0.19 at 15 / 18 / 20 cm, freeze 0.03 on all
        # three), while 0.20+ already costs most of the climb success.
        import copy

        from isaaclab_nav_task.terrains.hf_terrains_maze_cfg import HfMazeTerrainCfg

        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        stairs_cfg = gen.sub_terrains.get("stairs")
        if stairs_cfg is not None:
            stairs_cfg.stair_num_steps = 10
            stairs_cfg.stair_cell_pixels = 30
            stairs_cfg.stair_step_height_min = 0.15
            stairs_cfg.stair_step_height_max = 0.18
            stairs_cfg.stair_side_walls = True
            stairs_cfg.stair_width_m = 1.35
            stairs_cfg.center_clear_half_cells = 0
            stairs_cfg.proportion = 0.25
        gen.sub_terrains["doors"] = HfMazeTerrainCfg(
            proportion=0.1,
            open_probability=0.9,
            grid_size=(15, 15),
            cell_size=2.0,
            add_noise_to_flat=False,
            add_goal=True,
            randomize_wall=False,
            random_wall_ratio=1.0,
            non_maze_terrain=False,
            doors=True,
            door_width_m=1.1,
            door_wall_thickness_m=0.2,
        )
        if "pits" in gen.sub_terrains:
            gen.sub_terrains["pits"].proportion = 0.15
        apply_static_blocker_terrain_env(gen)
        self.scene.terrain.terrain_generator = gen

        if blocker_mode() == "episode_prop":
            # One pre-spawned kinematic cuboid per blocker size class per environment. Each episode
            # picks a class uniformly at reset; inactive classes stay parked 20 m underground. This
            # avoids runtime USD/PhysX rescaling (which invalidates simulation views) while giving
            # the depth ray-caster a correct per-class shared mesh.
            for k, side in enumerate(blocker_size_classes()):
                name = blocker_asset_name(k)
                setattr(
                    self.scene,
                    name,
                    RigidObjectCfg(
                        prim_path="{ENV_REGEX_NS}/" + name,
                        spawn=sim_utils.CuboidCfg(
                            size=(side, side, blocker_height_m(side)),
                            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                                kinematic_enabled=True,
                                disable_gravity=True,
                            ),
                            mass_props=sim_utils.MassPropertiesCfg(mass=20.0),
                            collision_props=sim_utils.CollisionPropertiesCfg(),
                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.15, 0.05)),
                        ),
                        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -20.0)),
                    ),
                )
            # The plain RayCaster only sees `/World/ground`; add the kinematic cubes as extra,
            # transform-tracked targets so the actor's depth observation actually contains them.
            apply_multimesh_blocker_depth_camera(self)

        self.scene.terrain.max_init_terrain_level = 10
        self.scene.terrain.terrain_generator.difficulty_range = [0.5, 1.0]
        self.scene.terrain.terrain_generator.curriculum = False

@configclass
class B2WNavigationEnvCfg_DEV(B2WNavigationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 30
        self.scene.terrain.max_init_terrain_level = 10
        self.scene.terrain.terrain_generator.difficulty_range = [0.5, 1.0]
        self.scene.terrain.terrain_generator.curriculum = False

@configclass
class B2WNavigationEnvCfg_PLAY(B2WNavigationEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 20
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        # Same grid as the clean evaluation (48 tiles, not 2x2): playback has to show the map the
        # eval numbers come from, stairs included - see `EVAL_TERRAIN_ROWS/COLS` in `path_aware.py`.
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = EVAL_TERRAIN_ROWS
            self.scene.terrain.terrain_generator.num_cols = EVAL_TERRAIN_COLS

        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        # Playback keeps the 60 s protocol so results stay comparable with earlier runs; training
        # uses the 90 s horizon (see `B2WNavigationEnvCfg`).
        self.episode_length_s = 60.0
