"""Pure-Python 7-DOF FK & damped least-squares drop-off IK for VLA_Bot extended SO-101 arms.

Kinematic chain (per arm, in `base_footprint` metres):
  base_footprint -> base_link (from robot.yaml, default (0.16, 0.0, 0.55))
  -> shoulder_{r,l}_link   (j0: base_pan)
  -> column_arm_{r,l}_link (j1: shoulder_pan)
  -> upper_arm_{r,l}_link  (j2: shoulder_lift)
  -> lower_arm_{r,l}_link  (j3: elbow_flex)
  -> wrist_{r,l}_link      (j4: wrist_flex)
  -> fingertip             (offset along wrist +x axis)

Verified joint sign mapping (`q_urdf = sign * q_servo + offset_deg`) against
`VLA_Bot_FOR_URDF_V2.urdf` and real calibrated Jetson grasp logs:
  - base_pan:      +1  (+ rotates CW viewed from above = outward right / -y)
  - shoulder_pan:  -1  (+ rotates CW viewed from above = -y)
  - shoulder_lift: -1  (- lifts arm up/back; matches `lift_sign: -1`)
  - elbow_flex:    -1  (same pitch convention as shoulder_lift)
  - wrist_flex:    -1  (same pitch convention; `sh + el + wf = const` keeps gripper level)
  - wrist_roll:    locked to carry pose during upright drop-off
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np
import yaml

BODY_JOINTS: tuple[str, ...] = (
    "base_pan",
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
ALL_JOINTS: tuple[str, ...] = (*BODY_JOINTS, "gripper")
IK_JOINTS: tuple[str, ...] = BODY_JOINTS[:5]  # wrist_roll locked during upright drop-off

# Exact URDF joint origins & axes from VLA_Bot_FOR_URDF_V2.urdf (fallback if XML unavailable).
_FALLBACK_CHAINS: dict[str, list[dict[str, Any]]] = {
    "right": [
        {
            "joint": "base_pan",
            "link": "shoulder_r_link",
            "xyz": (0.0, -0.095, 0.14),
            "rpy": (math.pi, 0.0, 0.0),
            "axis": (0.0, 0.0, 1.0),
        },
        {
            "joint": "shoulder_pan",
            "link": "column_arm_r_link",
            "xyz": (0.15909114, 0.00508172, -0.04380212),
            "rpy": (math.pi, 0.0, 0.0),
            "axis": (0.0, 0.0, 1.0),
        },
        {
            "joint": "shoulder_lift",
            "link": "upper_arm_r_link",
            "xyz": (0.0306, -0.0183, 0.0542),
            "rpy": (math.pi / 2.0, 0.0, 0.0),
            "axis": (0.0, 0.0, 1.0),
        },
        {
            "joint": "elbow_flex",
            "link": "lower_arm_r_link",
            "xyz": (0.02801904, 0.11256524, 0.0),
            "rpy": (0.0, 0.0, 0.0),
            "axis": (0.0, 0.0, 1.0),
        },
        {
            "joint": "wrist_flex",
            "link": "wrist_r_link",
            "xyz": (0.13490269, 0.00512502, 0.0),
            "rpy": (0.0, 0.0, 0.0),
            "axis": (0.0, 0.0, 1.0),
        },
    ],
    "left": [
        {
            "joint": "base_pan",
            "link": "shoulder_l_link",
            "xyz": (0.0, 0.095, 0.14),
            "rpy": (-math.pi, 0.0, 0.0),
            "axis": (0.0, 0.0, 1.0),
        },
        {
            "joint": "shoulder_pan",
            "link": "column_arm_l_link",
            "xyz": (0.15898254, -0.005075, -0.0438),
            "rpy": (math.pi, 0.0, 0.0),
            "axis": (0.0, 0.0, 1.0),
        },
        {
            "joint": "shoulder_lift",
            "link": "upper_arm_l_link",
            "xyz": (0.0306, -0.0183, 0.0542),
            "rpy": (math.pi / 2.0, 0.0, 0.0),
            "axis": (0.0, 0.0, 1.0),
        },
        {
            "joint": "elbow_flex",
            "link": "lower_arm_l_link",
            "xyz": (0.02801905, 0.11256524, 0.0),
            "rpy": (0.0, 0.0, 0.0),
            "axis": (0.0, 0.0, 1.0),
        },
        {
            "joint": "wrist_flex",
            "link": "wrist_l_link",
            "xyz": (0.13490268, 0.00512502, 0.0),
            "rpy": (0.0, 0.0, 0.0),
            "axis": (0.0, 0.0, 1.0),
        },
    ],
}

_URDF_LINK_MAP: dict[str, tuple[str, ...]] = {
    "right": (
        "shoulder_r_link",
        "column_arm_r_link",
        "upper_arm_r_link",
        "lower_arm_r_link",
        "wrist_r_link",
    ),
    "left": (
        "shoulder_l_link",
        "column_arm_l_link",
        "upper_arm_l_link",
        "lower_arm_l_link",
        "wrist_l_link",
    ),
}

DEFAULT_JOINT_SIGNS: dict[str, float] = {
    "base_pan": 1.0,
    "shoulder_pan": -1.0,
    "shoulder_lift": -1.0,
    "elbow_flex": -1.0,
    "wrist_flex": -1.0,
    "wrist_roll": 1.0,
}

DEFAULT_LIMITS_DEG: dict[str, dict[str, tuple[float, float]]] = {
    "right": {
        "base_pan": (-48.0, 48.0),
        "shoulder_pan": (-110.0, 110.0),
        "shoulder_lift": (-102.0, 102.0),
        "elbow_flex": (-94.0, 94.0),
        "wrist_flex": (-99.0, 99.0),
        "wrist_roll": (-175.0, 175.0),
        "gripper": (0.0, 100.0),
    },
    "left": {
        "base_pan": (-46.0, 46.0),
        "shoulder_pan": (-110.0, 110.0),
        "shoulder_lift": (-102.0, 102.0),
        "elbow_flex": (-94.0, 94.0),
        "wrist_flex": (-99.0, 99.0),
        "wrist_roll": (-175.0, 175.0),
        "gripper": (0.0, 100.0),
    },
}

DEFAULT_PREFERRED_BASE_PAN_DEG: dict[str, float] = {
    "right": 34.0,
    "left": -33.0,
}


def _rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return rz @ ry @ rx


def _axis_angle(axis: Sequence[float], theta_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(a))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    a = a / norm
    kx, ky, kz = a
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta_rad) * K + (1.0 - math.cos(theta_rad)) * (K @ K)


def _load_urdf_chains(urdf_path: Path | None) -> dict[str, list[dict[str, Any]]]:
    if urdf_path is None or not urdf_path.is_file():
        return {k: [dict(item) for item in v] for k, v in _FALLBACK_CHAINS.items()}
    root = ET.parse(urdf_path).getroot()
    by_child: dict[str, dict[str, Any]] = {}
    for j in root.findall("joint"):
        child_el = j.find("child")
        orig_el = j.find("origin")
        axis_el = j.find("axis")
        if child_el is None or orig_el is None or axis_el is None:
            continue
        by_child[child_el.attrib["link"]] = {
            "xyz": tuple(float(x) for x in orig_el.attrib.get("xyz", "0 0 0").split()),
            "rpy": tuple(float(x) for x in orig_el.attrib.get("rpy", "0 0 0").split()),
            "axis": tuple(float(x) for x in axis_el.attrib.get("xyz", "0 0 1").split()),
        }
    out: dict[str, list[dict[str, Any]]] = {}
    for side, links in _URDF_LINK_MAP.items():
        if all(lk in by_child for lk in links):
            out[side] = [
                {"joint": jname, "link": lk, **by_child[lk]}
                for jname, lk in zip(IK_JOINTS, links)
            ]
        else:
            out[side] = [dict(item) for item in _FALLBACK_CHAINS[side]]
    return out


@dataclass
class ArmKinematicsConfig:
    base_link_xyz: tuple[float, float, float] = (0.16, 0.0, 0.55)
    # Distance along wrist +x from wrist_flex axis to held object center (~0.135 m jaw fingertips)
    tip_offset_x_m: float = 0.135
    joint_signs: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_JOINT_SIGNS))
    zero_offsets_deg: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            "right": {j: 0.0 for j in BODY_JOINTS},
            "left": {j: 0.0 for j in BODY_JOINTS},
        }
    )
    limits_deg: dict[str, dict[str, tuple[float, float]]] = field(
        default_factory=lambda: {
            side: dict(lims) for side, lims in DEFAULT_LIMITS_DEG.items()
        }
    )
    preferred_base_pan_deg: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_PREFERRED_BASE_PAN_DEG)
    )
    urdf_path: str | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ArmKinematicsConfig":
        p = Path(path).expanduser()
        if not p.is_file():
            return cls()
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        sec = raw.get("kinematics", raw)
        cfg = cls()
        if "base_link_xyz" in sec:
            xyz = sec["base_link_xyz"]
            cfg.base_link_xyz = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        if "tip_offset_x_m" in sec:
            cfg.tip_offset_x_m = float(sec["tip_offset_x_m"])
        if "joint_signs" in sec:
            cfg.joint_signs.update({str(k): float(v) for k, v in (sec["joint_signs"] or {}).items()})
        if "zero_offsets_deg" in sec:
            for side in ("right", "left"):
                sub = (sec["zero_offsets_deg"] or {}).get(side) or {}
                cfg.zero_offsets_deg[side].update({str(k): float(v) for k, v in sub.items()})
        if "limits_deg" in sec:
            for side in ("right", "left"):
                sub = (sec["limits_deg"] or {}).get(side) or {}
                for j, pair in sub.items():
                    cfg.limits_deg[side][str(j)] = (float(pair[0]), float(pair[1]))
        if "preferred_base_pan_deg" in sec:
            for side, val in (sec["preferred_base_pan_deg"] or {}).items():
                cfg.preferred_base_pan_deg[str(side)] = float(val)
        if "urdf_path" in sec and sec["urdf_path"]:
            cfg.urdf_path = str(sec["urdf_path"])
        return cfg


@dataclass(frozen=True)
class FKResult:
    tip_xyz_bf: tuple[float, float, float]
    tip_dir_bf: tuple[float, float, float]
    pitch_deg: float  # elevation angle of fingertip direction (0 = horizontal, -90 = straight down)
    link_xyz_bf: dict[str, tuple[float, float, float]]


@dataclass(frozen=True)
class IKResult:
    success: bool
    arm: str
    joints_deg: dict[str, float]  # keys: base_pan .. wrist_roll (degrees)
    target_xyz_bf: tuple[float, float, float]
    achieved_xyz_bf: tuple[float, float, float]
    pos_error_m: float
    pitch_error_deg: float
    iterations: int
    reason: str = ""

    def to_action_dict(self, gripper_pos: float) -> dict[str, float]:
        out = {f"{j}.pos": round(float(self.joints_deg[j]), 3) for j in BODY_JOINTS}
        out["gripper.pos"] = round(float(gripper_pos), 3)
        return out


@dataclass(frozen=True)
class DropoffWaypoint:
    name: str
    pose: dict[str, float]  # `<joint>.pos` for all 7 joints
    speed_mode: str         # "carry" (gentle) | "empty" (fast ACT-like)
    keep_vertical: bool = False
    pause_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "pose": dict(self.pose),
            "speed_mode": self.speed_mode,
            "keep_vertical": self.keep_vertical,
            "pause_s": float(self.pause_s),
        }


class SO101Kinematics:
    """7-DOF FK & damped least-squares drop-off IK solver for left and right extended SO-101 arms."""

    def __init__(self, config: ArmKinematicsConfig | None = None) -> None:
        self.cfg = config or ArmKinematicsConfig()
        urdf = Path(self.cfg.urdf_path).expanduser() if self.cfg.urdf_path else None
        self._chains = _load_urdf_chains(urdf)
        self._fixed_mats: dict[str, list[np.ndarray]] = {}
        for side, chain in self._chains.items():
            mats = []
            for item in chain:
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = _rpy_to_mat(*item["rpy"])
                T[:3, 3] = item["xyz"]
                mats.append(T)
            self._fixed_mats[side] = mats

    def _to_urdf_rad(self, arm: str, q_servo_5: Sequence[float]) -> list[float]:
        out = []
        offs = self.cfg.zero_offsets_deg[arm]
        for jname, deg in zip(IK_JOINTS, q_servo_5):
            s = self.cfg.joint_signs[jname]
            out.append(math.radians(s * float(deg) + offs.get(jname, 0.0)))
        return out

    def forward_kinematics(self, arm: str, joints_deg: Mapping[str, float] | Sequence[float]) -> FKResult:
        if arm not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
        if isinstance(joints_deg, Mapping):
            q5 = [float(joints_deg.get(j, joints_deg.get(f"{j}.pos", 0.0))) for j in IK_JOINTS]
        else:
            q5 = [float(v) for v in joints_deg[:5]]

        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = self.cfg.base_link_xyz
        links: dict[str, tuple[float, float, float]] = {"base_link": tuple(float(v) for v in T[:3, 3])}

        chain = self._chains[arm]
        fixed = self._fixed_mats[arm]
        q_rad = self._to_urdf_rad(arm, q5)
        for item, Tj, rad in zip(chain, fixed, q_rad):
            Tr = np.eye(4, dtype=np.float64)
            Tr[:3, :3] = _axis_angle(item["axis"], rad)
            T = T @ Tj @ Tr
            links[item["link"]] = tuple(float(v) for v in T[:3, 3])

        tip_dir = T[:3, 0].copy()
        tip_dir /= max(1e-12, float(np.linalg.norm(tip_dir)))
        tip_xyz = T[:3, 3] + tip_dir * float(self.cfg.tip_offset_x_m)
        horiz = math.hypot(float(tip_dir[0]), float(tip_dir[1]))
        pitch_deg = math.degrees(math.atan2(float(tip_dir[2]), horiz))
        return FKResult(
            tip_xyz_bf=(float(tip_xyz[0]), float(tip_xyz[1]), float(tip_xyz[2])),
            tip_dir_bf=(float(tip_dir[0]), float(tip_dir[1]), float(tip_dir[2])),
            pitch_deg=pitch_deg,
            link_xyz_bf=links,
        )

    def _clamp_q5(self, arm: str, q: np.ndarray, margin_deg: float = 2.0) -> np.ndarray:
        lims = self.cfg.limits_deg[arm]
        out = q.copy()
        for i, j in enumerate(IK_JOINTS):
            lo, hi = lims[j]
            out[i] = float(np.clip(out[i], lo + margin_deg, hi - margin_deg))
        return out

    def solve_ik(
        self,
        arm: str,
        target_xyz_bf: Sequence[float],
        *,
        seed_deg: Mapping[str, float] | None = None,
        desired_pitch_deg: float = 0.0,
        pitch_weight: float = 0.12,
        wrist_roll_deg: float | None = None,
        pos_tol_m: float = 0.015,
        pitch_tol_deg: float = 18.0,
        max_iters: int = 80,
        damping: float = 0.035,
    ) -> IKResult:
        """Solve 5-DOF arm IK (base_pan..wrist_flex) for target fingertip XYZ + pitch in base_footprint."""
        if arm not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")

        target = np.asarray(target_xyz_bf, dtype=np.float64).reshape(3)
        pref_bp = float(self.cfg.preferred_base_pan_deg[arm])

        # Build multi-start seeds (operator/carry seed + canonical reaching seeds)
        seeds: list[np.ndarray] = []
        if seed_deg is not None:
            seeds.append(
                np.array(
                    [float(seed_deg.get(j, seed_deg.get(f"{j}.pos", 0.0))) for j in IK_JOINTS],
                    dtype=np.float64,
                )
            )
            if wrist_roll_deg is None:
                wrist_roll_deg = float(seed_deg.get("wrist_roll", seed_deg.get("wrist_roll.pos", 0.0)))
        if wrist_roll_deg is None:
            wrist_roll_deg = 90.0 if arm == "right" else -90.0

        # Canonical forward-reaching seeds (high/mid/low) to avoid local minima from tucked HOME
        seeds.extend(
            [
                np.array([pref_bp, 0.0, -25.0, 15.0, 10.0], dtype=np.float64),
                np.array([pref_bp * 0.5, 0.0, 15.0, -10.0, -5.0], dtype=np.float64),
                np.array([pref_bp, -15.0 if arm == "right" else 15.0, 35.0, 20.0, -45.0], dtype=np.float64),
            ]
        )

        # Posture preference (gentle nullspace pull toward preferred base_pan & centered shoulder_pan)
        q_pref = np.array([pref_bp, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        null_weights = np.array([0.08, 0.03, 0.005, 0.005, 0.005], dtype=np.float64)
        eps_deg = 0.25

        best_q = self._clamp_q5(arm, seeds[0])
        best_fk = self.forward_kinematics(arm, best_q)
        best_cost = float("inf")
        best_iters = 0

        for seed in seeds:
            q = self._clamp_q5(arm, seed)
            for it in range(1, max_iters + 1):
                fk = self.forward_kinematics(arm, q)
                p_err = target - np.asarray(fk.tip_xyz_bf, dtype=np.float64)
                # Pitch error in radians, scaled by pitch_weight (m/rad)
                pitch_err_rad = math.radians(desired_pitch_deg - fk.pitch_deg)
                err = np.array([p_err[0], p_err[1], p_err[2], pitch_weight * pitch_err_rad], dtype=np.float64)

                pos_norm = float(np.linalg.norm(p_err))
                pitch_abs_deg = abs(desired_pitch_deg - fk.pitch_deg)
                cost = pos_norm + 0.001 * pitch_abs_deg + 0.00015 * float(abs(q[0] - pref_bp))
                if cost < best_cost:
                    best_cost = cost
                    best_q = q.copy()
                    best_fk = fk
                    best_iters = it

                if pos_norm <= min(pos_tol_m * 0.4, 0.004) and pitch_abs_deg <= min(pitch_tol_deg * 0.4, 5.0):
                    break

                # Numerical Jacobian (4 x 5) wrt joint angles in RADIANS (well-conditioned with damping)
                J = np.zeros((4, 5), dtype=np.float64)
                eps_rad = math.radians(eps_deg)
                for j_idx in range(5):
                    qp = q.copy()
                    qp[j_idx] += eps_deg
                    fkp = self.forward_kinematics(arm, qp)
                    dp = (np.asarray(fkp.tip_xyz_bf) - np.asarray(fk.tip_xyz_bf)) / eps_rad
                    dpitch = math.radians(fkp.pitch_deg - fk.pitch_deg) / eps_rad
                    J[:3, j_idx] = dp
                    J[3, j_idx] = pitch_weight * dpitch

                # Damped least-squares step (radians) + gentle nullspace posture regularization
                JJt = J @ J.T + (damping * damping) * np.eye(4, dtype=np.float64)
                J_pinv = J.T @ np.linalg.inv(JJt)
                dq_rad = J_pinv @ err
                N = np.eye(5, dtype=np.float64) - J_pinv @ J
                dq_null_rad = N @ (null_weights * np.radians(q_pref - q))
                dq = np.degrees(dq_rad + dq_null_rad)

                # Cap per-iteration step size to keep updates smooth and stable
                max_step = float(np.max(np.abs(dq)))
                if max_step > 12.0:
                    dq *= 12.0 / max_step

                q_next = self._clamp_q5(arm, q + dq)
                if float(np.max(np.abs(q_next - q))) < 1e-3:
                    break
                q = q_next

            if (
                float(np.linalg.norm(target - np.asarray(best_fk.tip_xyz_bf))) <= pos_tol_m * 0.5
                and abs(desired_pitch_deg - best_fk.pitch_deg) <= pitch_tol_deg * 0.5
            ):
                break

        pos_err = float(np.linalg.norm(target - np.asarray(best_fk.tip_xyz_bf)))
        pitch_err = abs(desired_pitch_deg - best_fk.pitch_deg)
        ok = pos_err <= pos_tol_m and pitch_err <= pitch_tol_deg

        # Basic self-collision / forward-of-torso sanity check
        wrist_x = best_fk.link_xyz_bf[self._chains[arm][-1]["link"]][0]
        reason = ""
        if not ok:
            reason = f"target unreachable within tolerances (pos_err={pos_err*100:.1f}cm, pitch_err={pitch_err:.1f}deg)"
        elif wrist_x < self.cfg.base_link_xyz[0] + 0.04:
            ok = False
            reason = f"wrist too close to torso (x={wrist_x:.3f}m)"

        # Also respect wrist_roll limits
        wr_lo, wr_hi = self.cfg.limits_deg[arm]["wrist_roll"]
        wr_clamped = float(np.clip(wrist_roll_deg, wr_lo, wr_hi))
        joints_out = {j: float(best_q[i]) for i, j in enumerate(IK_JOINTS)}
        joints_out["wrist_roll"] = wr_clamped

        return IKResult(
            success=ok,
            arm=arm,
            joints_deg=joints_out,
            target_xyz_bf=(float(target[0]), float(target[1]), float(target[2])),
            achieved_xyz_bf=best_fk.tip_xyz_bf,
            pos_error_m=pos_err,
            pitch_error_deg=pitch_err,
            iterations=best_iters,
            reason=reason,
        )


def plan_dropoff_waypoints(
    kin: SO101Kinematics,
    *,
    arm: str,
    object_class: str,
    receptacle_rim_xyz_bf: Sequence[float],
    carry_pose: Mapping[str, float],
    home_pose: Mapping[str, float],
    grip_hold_pos: float | None = None,
    grip_open_pos: float = 60.0,
    bin_drop_clearance_m: float = 0.14,
    bin_min_drop_z_m: float = 0.62,
    sink_hover_clearance_m: float = 0.14,
    sink_release_clearance_m: float = 0.02,
    sink_min_release_z_m: float = 0.62,
) -> tuple[list[DropoffWaypoint], dict[str, Any]]:
    """Build a safe multi-stage drop-off trajectory in joint space from carry pose to HOME.

    - For `can` -> `trash_bin`: hover above bin opening -> open gripper (drop) -> retract -> HOME.
    - For `cup` / `bowl` -> `sink`: hover above sink rim -> lower gently to release height ->
      open gripper -> retract vertically above rim -> HOME.
    """
    rx, ry, rz = (float(receptacle_rim_xyz_bf[0]), float(receptacle_rim_xyz_bf[1]), float(receptacle_rim_xyz_bf[2]))
    hold_grip = (
        float(grip_hold_pos)
        if grip_hold_pos is not None
        else float(carry_pose.get("gripper.pos", 12.0))
    )
    carry_roll = float(carry_pose.get("wrist_roll.pos", carry_pose.get("wrist_roll", 90.0 if arm == "right" else -90.0)))

    is_gentle_place = object_class in ("cup", "bowl")
    if is_gentle_place:
        z_hover = min(1.06, max(rz + sink_hover_clearance_m, sink_min_release_z_m + 0.10))
        z_release = min(z_hover - 0.04, max(rz + sink_release_clearance_m, sink_min_release_z_m))
        hover_pitch = 0.0
        release_pitch = 0.0
    else:
        z_hover = min(1.04, max(rz + bin_drop_clearance_m, bin_min_drop_z_m))
        z_release = z_hover
        # Allow a slight downward pitch (-15 deg) only if bin is low, while staying upright for high bins
        hover_pitch = -10.0 if z_hover < 0.72 else 0.0
        release_pitch = hover_pitch

    ik_hover = kin.solve_ik(
        arm,
        (rx, ry, z_hover),
        seed_deg=carry_pose,
        desired_pitch_deg=hover_pitch,
        wrist_roll_deg=carry_roll,
    )
    if not ik_hover.success:
        return [], {
            "ok": False,
            "stage": "hover",
            "reason": ik_hover.reason,
            "target_xyz_bf": ik_hover.target_xyz_bf,
            "achieved_xyz_bf": ik_hover.achieved_xyz_bf,
            "pos_error_m": round(ik_hover.pos_error_m, 4),
        }

    hover_pose_hold = ik_hover.to_action_dict(hold_grip)
    waypoints: list[DropoffWaypoint] = [
        DropoffWaypoint(
            name="hover_above_rim",
            pose=hover_pose_hold,
            speed_mode="carry",
            keep_vertical=True,
            pause_s=0.15,
        )
    ]

    if is_gentle_place and abs(z_hover - z_release) >= 0.02:
        ik_release = kin.solve_ik(
            arm,
            (rx, ry, z_release),
            seed_deg=ik_hover.joints_deg,
            desired_pitch_deg=release_pitch,
            wrist_roll_deg=carry_roll,
        )
        if not ik_release.success:
            return [], {
                "ok": False,
                "stage": "release",
                "reason": ik_release.reason,
                "target_xyz_bf": ik_release.target_xyz_bf,
                "achieved_xyz_bf": ik_release.achieved_xyz_bf,
                "pos_error_m": round(ik_release.pos_error_m, 4),
            }
        release_hold = ik_release.to_action_dict(hold_grip)
        release_open = ik_release.to_action_dict(grip_open_pos)
        waypoints.append(
            DropoffWaypoint(
                name="lower_into_sink",
                pose=release_hold,
                speed_mode="carry",
                keep_vertical=True,
                pause_s=0.15,
            )
        )
        waypoints.append(
            DropoffWaypoint(
                name="release_object",
                pose=release_open,
                speed_mode="carry",
                keep_vertical=False,
                pause_s=0.40,
            )
        )
        hover_pose_open = ik_hover.to_action_dict(grip_open_pos)
        waypoints.append(
            DropoffWaypoint(
                name="retract_clear",
                pose=hover_pose_open,
                speed_mode="empty",
                keep_vertical=False,
                pause_s=0.0,
            )
        )
        release_xyz = ik_release.achieved_xyz_bf
        release_err = ik_release.pos_error_m
    else:
        drop_open = ik_hover.to_action_dict(grip_open_pos)
        waypoints.append(
            DropoffWaypoint(
                name="drop_object",
                pose=drop_open,
                speed_mode="carry",
                keep_vertical=False,
                pause_s=0.45,
            )
        )
        release_xyz = ik_hover.achieved_xyz_bf
        release_err = ik_hover.pos_error_m

    home_action = {f"{j}.pos": float(home_pose[f"{j}.pos"]) for j in ALL_JOINTS}
    waypoints.append(
        DropoffWaypoint(
            name="return_home",
            pose=home_action,
            speed_mode="empty",
            keep_vertical=False,
            pause_s=0.0,
        )
    )

    info = {
        "ok": True,
        "arm": arm,
        "object_class": object_class,
        "gentle_place": is_gentle_place,
        "rim_xyz_bf": [round(rx, 4), round(ry, 4), round(rz, 4)],
        "hover_xyz_bf": [round(v, 4) for v in ik_hover.achieved_xyz_bf],
        "hover_pos_err_m": round(ik_hover.pos_error_m, 4),
        "release_xyz_bf": [round(v, 4) for v in release_xyz],
        "release_pos_err_m": round(release_err, 4),
        "num_waypoints": len(waypoints),
    }
    return waypoints, info
