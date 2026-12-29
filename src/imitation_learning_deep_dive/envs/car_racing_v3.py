"""
CarRacing-v3 environment with a compact 1D ego-frame state observation and
a closed-form pure-pursuit + speed PD oracle.
"""
import math

import numpy as np
import gymnasium as gym

from imitation_learning_deep_dive.envs.base_env import BaseEnv


#############################################
# CONSTANTS & HELPERS
#############################################
ENV_ID = "CarRacing-v3"
TRACK_WIDTH = 40.0 / 6.0  # matches CarRacing's internal TRACK_WIDTH (40 / SCALE)
LOOKAHEAD_OFFSETS = (3, 6, 10, 16)
NEAR_CURVATURE_WINDOW = (3, 10)
FAR_CURVATURE_WINDOW = (10, 22)
SPEED_SCALE = 50.0
ANG_VEL_SCALE = 5.0

# Matches gym.spec("CarRacing-v3").reward_threshold (900)
SUCCESS_RETURN_THRESHOLD = float(gym.spec(ENV_ID).reward_threshold)


def _wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _extract_track_geometry(env) -> tuple[np.ndarray, np.ndarray]:
    """Return centerline coordinates (N, 2) and unit tangent angles (N,) from the track."""
    track = env.unwrapped.track
    xy = np.array([(pt[2], pt[3]) for pt in track], dtype=np.float64)
    deltas = np.roll(xy, -1, axis=0) - xy
    tangents = np.arctan2(deltas[:, 1], deltas[:, 0])
    return xy, tangents


def _extract_obs(env, track_xy: np.ndarray, track_tangents: np.ndarray) -> np.ndarray:
    """
    Extract a 12D ego-frame geometric observation directly from Box2D state.

    Layout:
      [0]    signed lateral offset from centerline (normalized by TRACK_WIDTH; >1 => off-road)
      [1]    heading error relative to nearest track tangent (radians, [-pi, pi])
      [2]    forward speed in car frame (scaled by SPEED_SCALE)
      [3]    lateral slip speed in car frame (scaled by SPEED_SCALE)
      [4]    angular velocity (scaled by ANG_VEL_SCALE)
      [5]    fraction of wheels touching road tiles ([0, 1])
      [6:10] bearing errors to lookahead centerline points at offsets (3, 6, 10, 16)
      [10]   upcoming near track curvature (abs angle change over tiles [3, 10])
      [11]   upcoming far track curvature (abs angle change over tiles [10, 22])
    """
    unwrapped = env.unwrapped
    car = unwrapped.car
    hull = car.hull

    pos = np.array([hull.position.x, hull.position.y], dtype=np.float64)
    vel = np.array([hull.linearVelocity.x, hull.linearVelocity.y], dtype=np.float64)
    car_heading = float(hull.angle + math.pi / 2.0)

    # Nearest centerline point (stateless global search handles spins/reversals cleanly)
    dists_sq = np.sum((track_xy - pos) ** 2, axis=1)
    idx = int(np.argmin(dists_sq))
    n_tiles = len(track_xy)

    seg_angle = float(track_tangents[idx])
    left_normal = np.array([-math.sin(seg_angle), math.cos(seg_angle)], dtype=np.float64)
    lateral_offset = float(np.dot(pos - track_xy[idx], left_normal) / TRACK_WIDTH)
    heading_error = _wrap_angle(seg_angle - car_heading)

    fwd = np.array([math.cos(car_heading), math.sin(car_heading)], dtype=np.float64)
    left = np.array([-math.sin(car_heading), math.cos(car_heading)], dtype=np.float64)
    forward_speed = float(np.dot(vel, fwd) / SPEED_SCALE)
    lateral_speed = float(np.dot(vel, left) / SPEED_SCALE)
    angular_vel = float(hull.angularVelocity / ANG_VEL_SCALE)
    wheels_on_road = float(sum(len(w.tiles) > 0 for w in car.wheels) / len(car.wheels))

    lookahead_bearings = []
    for offset in LOOKAHEAD_OFFSETS:
        target = track_xy[(idx + offset) % n_tiles]
        delta = target - pos
        bearing = math.atan2(delta[1], delta[0])
        lookahead_bearings.append(_wrap_angle(bearing - car_heading))

    near_curv = abs(
        _wrap_angle(
            track_tangents[(idx + NEAR_CURVATURE_WINDOW[1]) % n_tiles]
            - track_tangents[(idx + NEAR_CURVATURE_WINDOW[0]) % n_tiles]
        )
    )
    far_curv = abs(
        _wrap_angle(
            track_tangents[(idx + FAR_CURVATURE_WINDOW[1]) % n_tiles]
            - track_tangents[(idx + FAR_CURVATURE_WINDOW[0]) % n_tiles]
        )
    )

    return np.array(
        [
            lateral_offset,
            heading_error,
            forward_speed,
            lateral_speed,
            angular_vel,
            wheels_on_road,
            *lookahead_bearings,
            near_curv,
            far_curv,
        ],
        dtype=np.float32,
    )


#############################################
# FACTORY FUNCTIONS
#############################################
def make_car_racing_env(render: bool = False):
    """
    Build a continuous CarRacing-v3 environment wrapped to record episode return.
    """
    env = gym.make(
        ENV_ID,
        continuous=True,
        render_mode="rgb_array" if render else None,
    )
    return gym.wrappers.RecordEpisodeStatistics(env)


#############################################
# ORACLE
#############################################
class CarRacingV3Oracle:
    """
    Closed-form pure-pursuit + curvature-aware speed controller over the 12D obs vector.

    Because the oracle is a pure function of the same observation given to BC,
    there is no privileged-information gap between the oracle and the learned policy.
    """

    def __init__(
        self,
        lookahead_gain: float = 1.5,
        near_lookahead_gain: float = 1.2,
        lateral_gain: float = 0.25,
        damping_gain: float = 0.08,
        max_speed: float = 102.0,
        min_speed: float = 36.0,
        curve_slowdown_near: float = 32.0,
        curve_slowdown_far: float = 16.0,
        lookahead_slowdown: float = 20.0,
        slip_slowdown: float = 1.2,
        edge_slowdown: float = 10.0,
        offroad_slowdown: float = 25.0,
        throttle_gain: float = 0.18,
        brake_gain: float = 0.10,
        brake_deadband: float = 2.0,
    ):
        self.lookahead_gain = lookahead_gain
        self.near_lookahead_gain = near_lookahead_gain
        self.lateral_gain = lateral_gain
        self.damping_gain = damping_gain
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.curve_slowdown_near = curve_slowdown_near
        self.curve_slowdown_far = curve_slowdown_far
        self.lookahead_slowdown = lookahead_slowdown
        self.slip_slowdown = slip_slowdown
        self.edge_slowdown = edge_slowdown
        self.offroad_slowdown = offroad_slowdown
        self.throttle_gain = throttle_gain
        self.brake_gain = brake_gain
        self.brake_deadband = brake_deadband

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        lat = float(obs[LATERAL_OFFSET])
        speed = float(obs[FORWARD_SPEED]) * SPEED_SCALE
        lat_speed = float(obs[LATERAL_SPEED]) * SPEED_SCALE
        ang_vel = float(obs[ANGULAR_VEL]) * ANG_VEL_SCALE
        on_road = float(obs[WHEELS_ON_ROAD])
        la0, la1, la2, _ = (float(x) for x in obs[LOOKAHEAD_BEARINGS])
        near_curv = float(obs[NEAR_CURVATURE])
        far_curv = float(obs[FAR_CURVATURE])

        # Positive bearing error => target is to the left; negative steer turns left
        steer = -(
            self.lookahead_gain * la1
            + self.near_lookahead_gain * la0
            - self.lateral_gain * lat
            - self.damping_gain * ang_vel
        )
        steer = float(np.clip(steer, -1.0, 1.0))

        # Reduce target speed ahead of sharp corners, lateral slip, or road edges
        turn_penalty = (
            self.curve_slowdown_near * near_curv
            + self.curve_slowdown_far * far_curv
            + self.lookahead_slowdown * max(abs(la1), abs(la2))
            + self.slip_slowdown * abs(lat_speed)
            + self.edge_slowdown * max(0.0, abs(lat) - 0.6)
        )
        if on_road < 1.0:
            turn_penalty += self.offroad_slowdown
        target_speed = float(np.clip(self.max_speed - turn_penalty, self.min_speed, self.max_speed))
        speed_error = target_speed - speed

        if speed_error >= 0.0:
            gas = float(np.clip(self.throttle_gain * speed_error, 0.0, 1.0))
            if abs(steer) > 0.25:
                gas *= max(0.0, 1.0 - 0.85 * abs(steer))
            brake = 0.0
        elif speed_error < -self.brake_deadband:
            gas = 0.0
            brake = float(np.clip(self.brake_gain * (-speed_error - self.brake_deadband), 0.0, 1.0))
        else:
            gas = 0.0
            brake = 0.0

        return np.array([steer, gas, brake], dtype=np.float32)


#############################################
# OBSERVATION SPACE
#############################################
OBS_DIM = 12

LATERAL_OFFSET = 0
HEADING_ERROR = 1
FORWARD_SPEED = 2
LATERAL_SPEED = 3
ANGULAR_VEL = 4
WHEELS_ON_ROAD = 5
LOOKAHEAD_BEARINGS = slice(6, 10)
NEAR_CURVATURE = 10
FAR_CURVATURE = 11


#############################################
# ACTION SPACE
#############################################
"""
Action space: [steer, gas, brake]
- steer: [-1.0, 1.0] (-1 = full left, +1 = full right)
- gas:   [ 0.0, 1.0]
- brake: [ 0.0, 1.0]
"""
ACT_DIM = 3


def _clip_action(action: np.ndarray) -> np.ndarray:
    """Clip the action to the valid range for continuous CarRacing-v3."""
    action = np.asarray(action, dtype=np.float32).copy()
    action[0] = np.clip(action[0], -1.0, 1.0)
    action[1] = np.clip(action[1], 0.0, 1.0)
    action[2] = np.clip(action[2], 0.0, 1.0)
    return action


#############################################
# ENVIRONMENT CLASS
#############################################
class CarRacingV3Env(BaseEnv):
    def __init__(self, env=None, oracle=None, render: bool = False):
        self.name = "car-racing-v3"
        env = env if env is not None else make_car_racing_env(render=render)
        oracle = oracle if oracle is not None else CarRacingV3Oracle()

        self._track_xy: np.ndarray | None = None
        self._track_tangents: np.ndarray | None = None

        super().__init__(self.name, env, oracle)

    def _get_obs(self) -> np.ndarray:
        assert self._track_xy is not None and self._track_tangents is not None
        return _extract_obs(self.env, self._track_xy, self._track_tangents)

    def _is_success(self, info: dict) -> bool:
        """Return True iff the lap finished and cumulative return exceeded reward_threshold."""
        episode_stats = info.get("episode")
        return bool(
            info.get("lap_finished", False)
            and episode_stats is not None
            and float(episode_stats["r"]) > SUCCESS_RETURN_THRESHOLD
        )

    def reset(self, seed):
        super().reset(seed=seed)
        self._track_xy, self._track_tangents = _extract_track_geometry(self.env)
        return self._get_obs()

    def step(self, action):
        action = _clip_action(action)
        _, reward, terminated, truncated, info = super().step(action)
        next_obs = self._get_obs()
        info = {**info, "success": int(self._is_success(info))}

        return next_obs, reward, terminated, truncated, info
