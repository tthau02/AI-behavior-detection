"""Kinematic pose-assisted behavior scoring using tracked person boxes & COCO-17 keypoints."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from tracking.bytetrack import TrackedPerson, are_boxes_interacting
from tracking.detector import Detection

# COCO-17 keypoint indices
NOSE = 0
L_SHOULDER = 5
R_SHOULDER = 6
L_ELBOW = 7
R_ELBOW = 8
L_WRIST = 9
R_WRIST = 10
L_HIP = 11
R_HIP = 12
L_KNEE = 13
R_KNEE = 14
L_ANKLE = 15
R_ANKLE = 16

ShopliftingZone = tuple[float, float, float, float]


@dataclass
class _ZoneWristState:
    reached_at: float
    last_inside_at: float
    tuck_started_at: float | None = None
    concealed_at: float | None = None


@dataclass
class _TrackPoseState:
    history: deque[tuple[float, TrackedPerson, tuple[tuple[float, float, float], ...] | None]]
    fall_streak: int = 0
    strike_streak: int = 0
    last_strike_ts: float = -1e9
    shoplift_streak: int = 0
    last_reach_ts: float = -1e9
    last_conceal_ts: float = -1e9
    reach_center: tuple[float, float] | None = None
    zone_wrists: dict[int, _ZoneWristState] = field(default_factory=dict)


class PoseBehaviorAnalyzer:
    """Estimate fighting, falling & shoplifting kinematic likelihoods from tracked skeletons.

    Designed to complement 3D CNN video classifiers (R3D-18) on wide-angle surveillance
    cameras by detecting rapid arm strikes, sudden falls, and reach-to-conceal sequences.
    """

    def __init__(
        self,
        history_len: int = 12,
        min_kpt_conf: float = 0.35,
        *,
        shoplifting_reach_timeout_sec: float = 3.0,
        shoplifting_evidence_timeout_sec: float = 2.0,
        shoplifting_reach_lookback_sec: float = 0.75,
        shoplifting_min_arm_extension_ratio: float = 0.10,
        shoplifting_min_tuck_sec: float = 0.18,
    ) -> None:
        self.history_len = max(4, int(history_len))
        self.min_kpt_conf = float(min_kpt_conf)
        self.shoplifting_reach_timeout_sec = shoplifting_reach_timeout_sec
        self.shoplifting_evidence_timeout_sec = shoplifting_evidence_timeout_sec
        self.shoplifting_reach_lookback_sec = shoplifting_reach_lookback_sec
        self.shoplifting_min_arm_extension_ratio = shoplifting_min_arm_extension_ratio
        self.shoplifting_min_tuck_sec = shoplifting_min_tuck_sec
        self._states: dict[int, _TrackPoseState] = {}
        self._completed_zone_tucks: dict[tuple[int, int], tuple[float, float]] = {}

    def reset(self) -> None:
        self._states.clear()
        self._completed_zone_tucks.clear()

    def update(
        self,
        timestamp_sec: float,
        tracks: Sequence[TrackedPerson],
        detections: Sequence[Detection],
        *,
        shoplifting_zone: ShopliftingZone | None = None,
        require_shoplifting_zone: bool = False,
    ) -> dict[str, float]:
        """Update track kinematics and return behavior score boosts in [0.0, 0.95]."""
        matched_kpts = self.match_keypoints(tracks, detections, unique=shoplifting_zone is not None)
        active_ids = {t.track_id for t in tracks}
        self._completed_zone_tucks = {
            key: action for key, action in self._completed_zone_tucks.items()
            if timestamp_sec - action[1] <= self.shoplifting_evidence_timeout_sec
        }

        # Prune stale track states
        for stale_id in [tid for tid in self._states if tid not in active_ids]:
            del self._states[stale_id]

        for trk in tracks:
            state = self._states.get(trk.track_id)
            if state is None:
                state = _TrackPoseState(history=deque(maxlen=self.history_len))
                self._states[trk.track_id] = state
            state.history.append((timestamp_sec, trk, matched_kpts.get(trk.track_id)))

        fighting_score = self._score_fighting(tracks)
        falling_score = self._score_falling(tracks)
        shoplifting_score = 0.0
        if shoplifting_zone is not None or not require_shoplifting_zone:
            shoplifting_score = self._score_shoplifting(tracks, fighting_score, shoplifting_zone)
        return {
            "fighting": round(float(fighting_score), 4),
            "falling": round(float(falling_score), 4),
            "shoplifting": round(float(shoplifting_score), 4),
        }

    @staticmethod
    def match_keypoints(
        tracks: Sequence[TrackedPerson],
        detections: Sequence[Detection],
        *,
        unique: bool = False,
    ) -> dict[int, tuple[tuple[float, float, float], ...] | None]:
        kpt_dets = [d for d in detections if d.keypoints is not None]
        if not tracks or not kpt_dets:
            return {}
        out: dict[int, tuple[tuple[float, float, float], ...] | None] = {}
        for trk in tracks:
            tcx, tcy = trk.center
            best_det = None
            best_dist = float("inf")
            limit = max(30.0, 0.5 * trk.diagonal)
            for det in kpt_dets:
                dcx, dcy = det.center
                dist = float(np.hypot(tcx - dcx, tcy - dcy))
                if dist < best_dist and dist <= limit:
                    best_dist = dist
                    best_det = det
            if best_det is not None:
                out[trk.track_id] = best_det.keypoints
        if unique:
            # Drop ambiguous assignments when overlapping tracks selected the same detection.
            counts: dict[int, int] = {}
            for keypoints in out.values():
                counts[id(keypoints)] = counts.get(id(keypoints), 0) + 1
            return {tid: kpts for tid, kpts in out.items() if counts[id(kpts)] == 1}
        return out

    def shoplifting_evidence(self, timestamp_sec: float) -> dict[int, float]:
        """Return one current zone interaction timestamp per candidate track."""
        evidence: dict[int, float] = {}
        for (tid, _), (reached_at, concealed_at) in self._completed_zone_tucks.items():
            if 0 <= timestamp_sec - concealed_at <= self.shoplifting_evidence_timeout_sec:
                evidence[tid] = max(evidence.get(tid, reached_at), reached_at)
        return evidence

    @staticmethod
    def _in_zone(wrist: tuple[float, float], zone: ShopliftingZone) -> bool:
        x1, y1, x2, y2 = zone
        x, y = wrist
        return x1 <= x <= x2 and y1 <= y <= y2

    def _has_reach_extension(
        self, state: _TrackPoseState, wrist_idx: int, shoulder_idx: int,
        timestamp_sec: float, arm_ratio: float,
    ) -> bool:
        for ts, track, points in reversed(list(state.history)[:-1]):
            if timestamp_sec - ts > self.shoplifting_reach_lookback_sec or track.time_since_update != 0:
                break
            wrist = self._valid_point(points, wrist_idx)
            if wrist is None:
                break
            shoulder = self._valid_point(points, shoulder_idx)
            shoulders = self._midpoint(points, L_SHOULDER, R_SHOULDER)
            hips = self._midpoint(points, L_HIP, R_HIP)
            if shoulder is None or shoulders is None or hips is None:
                continue
            previous_scale = max(30.0, float(np.hypot(shoulders[0] - hips[0], shoulders[1] - hips[1])))
            previous_ratio = float(np.hypot(wrist[0] - shoulder[0], wrist[1] - shoulder[1])) / previous_scale
            if arm_ratio - previous_ratio >= self.shoplifting_min_arm_extension_ratio:
                return True
        return False

    def _update_zone_wrist(
        self,
        state: _TrackPoseState,
        wrist_idx: int,
        shoulder_idx: int,
        wrist: tuple[float, float],
        zone: ShopliftingZone,
        timestamp_sec: float,
        arm_ratio: float,
        moving_inward: bool,
        concealment_pose: bool,
    ) -> None:
        evidence = state.zone_wrists.get(wrist_idx)
        prev_ts, _, prev_points = state.history[-2]
        prev_wrist = self._valid_point(prev_points, wrist_idx)
        continuous = prev_wrist is not None and timestamp_sec - prev_ts <= self.shoplifting_reach_lookback_sec
        if not continuous:
            state.zone_wrists.pop(wrist_idx, None)
            return
        key = (state.history[-1][1].track_id, wrist_idx)
        if self._in_zone(wrist, zone) and not concealment_pose:
            if evidence is None or evidence.tuck_started_at is not None:
                if self._has_reach_extension(state, wrist_idx, shoulder_idx, timestamp_sec, arm_ratio):
                    self._completed_zone_tucks.pop(key, None)
                    state.zone_wrists[wrist_idx] = _ZoneWristState(timestamp_sec, timestamp_sec)
                    return
            if evidence is not None and evidence.concealed_at is None:
                evidence.tuck_started_at = None
                evidence.last_inside_at = timestamp_sec
            return
        if evidence is None or evidence.concealed_at is not None:
            return
        if timestamp_sec - evidence.last_inside_at > self.shoplifting_reach_timeout_sec:
            state.zone_wrists.pop(wrist_idx, None)
        elif not concealment_pose:
            evidence.tuck_started_at = None
        elif evidence.tuck_started_at is None and moving_inward:
            evidence.tuck_started_at = timestamp_sec
        elif evidence.tuck_started_at is not None and timestamp_sec - evidence.tuck_started_at >= self.shoplifting_min_tuck_sec:
            evidence.concealed_at = timestamp_sec
            self._completed_zone_tucks[key] = (evidence.reached_at, timestamp_sec)

    def _valid_point(
        self,
        kpts: tuple[tuple[float, float, float], ...] | None,
        idx: int,
    ) -> tuple[float, float] | None:
        if kpts is None or idx >= len(kpts):
            return None
        x, y, c = kpts[idx]
        if c < self.min_kpt_conf or (x <= 0.0 and y <= 0.0):
            return None
        return (x, y)

    def _midpoint(
        self,
        kpts: tuple[tuple[float, float, float], ...] | None,
        idx_a: int,
        idx_b: int,
    ) -> tuple[float, float] | None:
        pa = self._valid_point(kpts, idx_a)
        pb = self._valid_point(kpts, idx_b)
        if pa is not None and pb is not None:
            return (0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]))
        return pa or pb

    @staticmethod
    def _is_extended_strike_arm(
        wrist: tuple[float, float],
        shoulders: tuple[float, float] | None,
        norm_scale: float,
    ) -> bool:
        """True when arm is extended laterally/forward or raised at chest/head height (not hanging near hips)."""
        if shoulders is None:
            return False
        dx = abs(wrist[0] - shoulders[0])
        dy = abs(wrist[1] - shoulders[1])
        reach = float(np.hypot(dx, dy))
        lateral_punch = dx >= 0.24 * norm_scale and dy <= 0.45 * norm_scale
        high_guard_or_hook = wrist[1] <= shoulders[1] + 0.15 * norm_scale and reach >= 0.25 * norm_scale
        return lateral_punch or high_guard_or_hook

    def _wrist_engaging_partner(
        self,
        wrist: tuple[float, float],
        partner: TrackedPerson,
        partner_kpts: tuple[tuple[float, float, float], ...] | None,
    ) -> bool:
        """Check if an extended wrist reaches a nearby person's upper torso/head or wrists."""
        pw = max(partner.width, 30.0)
        ph = max(partner.height, 40.0)
        in_upper_box = (
            (partner.x1 - 0.12 * pw) <= wrist[0] <= (partner.x2 + 0.12 * pw)
            and partner.y1 <= wrist[1] <= (partner.y1 + 0.72 * ph)
        )
        if in_upper_box:
            return True
        if partner_kpts is not None:
            reach_tol = 0.35 * max(pw, ph)
            for p_idx in (NOSE, L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST):
                pt = self._valid_point(partner_kpts, p_idx)
                if pt is not None and float(np.hypot(wrist[0] - pt[0], wrist[1] - pt[1])) <= reach_tol:
                    return True
        return False

    def _score_fighting(self, tracks: Sequence[TrackedPerson]) -> float:
        active_tracks = [t for t in tracks if t.time_since_update <= 1]
        if len(active_tracks) < 2:
            for trk in tracks:
                st = self._states.get(trk.track_id)
                if st is not None:
                    st.strike_streak = 0
            return 0.0
        best_score = 0.0

        # Identify interacting pairs (2+ people physically overlapping or close at compatible scale)
        pair_map: dict[int, list[TrackedPerson]] = {t.track_id: [] for t in active_tracks}
        overlap_partners: set[int] = set()
        for i, a in enumerate(active_tracks):
            box_a = a.as_xyxy()
            for j in range(i + 1, len(active_tracks)):
                b = active_tracks[j]
                box_b = b.as_xyxy()
                if are_boxes_interacting(box_a, box_b, distance_ratio=1.05):
                    pair_map[a.track_id].append(b)
                    pair_map[b.track_id].append(a)
                    if are_boxes_interacting(box_a, box_b, distance_ratio=-1.0, min_overlap_iou=0.04):
                        overlap_partners.add(a.track_id)
                        overlap_partners.add(b.track_id)

        extended_toward_partner: set[int] = set()
        per_track_metrics: dict[int, tuple[float, bool, bool, float]] = {}

        for trk in active_tracks:
            state = self._states.get(trk.track_id)
            partners = pair_map.get(trk.track_id, [])
            if state is None or len(state.history) < 2 or not partners:
                if state is not None and not partners:
                    state.strike_streak = 0
                continue

            ts_prev, _, kpts_prev = state.history[-2]
            ts_curr, trk_curr, kpts_curr = state.history[-1]
            dt = max(0.05, ts_curr - ts_prev)
            norm_scale = max(trk_curr.height, trk_curr.width, 40.0)
            acx = trk_curr.center[0]

            max_wrist_speed = 0.0
            partner_contact = False
            wrist_toward_partner = False
            shoulders_curr = self._midpoint(kpts_curr, L_SHOULDER, R_SHOULDER)

            for wrist_idx in (L_WRIST, R_WRIST):
                w_prev = self._valid_point(kpts_prev, wrist_idx)
                w_curr = self._valid_point(kpts_curr, wrist_idx)
                if w_curr is None:
                    continue

                speed = 0.0
                if w_prev is not None:
                    speed = float(np.hypot(w_curr[0] - w_prev[0], w_curr[1] - w_prev[1])) / (dt * norm_scale)

                wrist_engaged = False
                for partner in partners:
                    p_state = self._states.get(partner.track_id)
                    p_kpts = p_state.history[-1][2] if (p_state and p_state.history) else None
                    if self._wrist_engaging_partner(w_curr, partner, p_kpts):
                        partner_contact = True
                        wrist_engaged = True
                        extended_toward_partner.add(trk.track_id)
                    elif w_prev is not None and self._is_extended_strike_arm(w_curr, shoulders_curr, norm_scale):
                        pcx, pcy = partner.center
                        d_prev = float(np.hypot(w_prev[0] - pcx, w_prev[1] - pcy))
                        d_curr = float(np.hypot(w_curr[0] - pcx, w_curr[1] - pcy))
                        partner_side = (
                            abs(pcx - acx) <= 0.30 * max(trk_curr.width, partner.width, 1.0)
                            or (
                                shoulders_curr is not None
                                and (w_curr[0] - shoulders_curr[0]) * (pcx - acx) >= -0.05 * norm_scale
                            )
                        )
                        if partner_side and d_curr < d_prev - 0.03 * norm_scale:
                            wrist_toward_partner = True
                            wrist_engaged = True
                            extended_toward_partner.add(trk.track_id)

                if wrist_engaged or self._is_extended_strike_arm(w_curr, shoulders_curr, norm_scale):
                    max_wrist_speed = max(max_wrist_speed, speed)

            box_speed = float(np.hypot(trk_curr.vx, trk_curr.vy)) / norm_scale
            per_track_metrics[trk.track_id] = (
                max_wrist_speed,
                partner_contact,
                wrist_toward_partner,
                box_speed,
            )

        for trk in active_tracks:
            metrics = per_track_metrics.get(trk.track_id)
            state = self._states.get(trk.track_id)
            if metrics is None or state is None:
                continue
            max_wrist_speed, partner_contact, wrist_toward_partner, box_speed = metrics
            partners = pair_map.get(trk.track_id, [])
            if not partners:
                continue
            overlapping_partner = trk.track_id in overlap_partners
            mutual_clash = (
                trk.track_id in extended_toward_partner
                and any(p.track_id in extended_toward_partner for p in partners)
            )

            strike_active = (
                (partner_contact and max_wrist_speed >= 0.25)
                or (partner_contact and overlapping_partner and (max_wrist_speed >= 0.15 or box_speed >= 0.18))
                or (wrist_toward_partner and max_wrist_speed >= 0.70)
                or mutual_clash
                or (overlapping_partner and box_speed >= 0.28 and max_wrist_speed == 0.0)
            )
            ts_curr = state.history[-1][0]
            if strike_active:
                if (ts_curr - state.last_strike_ts) <= 2.0:
                    state.strike_streak += 1
                else:
                    state.strike_streak = 1
                state.last_strike_ts = ts_curr
            else:
                if (ts_curr - state.last_strike_ts) > 2.0:
                    state.strike_streak = 0
                continue

            if state.strike_streak >= 2:
                base = 0.83
                bonus = min(
                    0.12,
                    0.03 * (state.strike_streak - 2)
                    + 0.04 * max(0.0, max_wrist_speed - 0.95)
                    + (0.03 if mutual_clash else 0.0),
                )
                best_score = max(best_score, min(0.95, base + bonus))
            else:
                best_score = max(best_score, 0.58)

        return best_score

    def _score_falling(self, tracks: Sequence[TrackedPerson]) -> float:
        best_score = 0.0
        for trk in tracks:
            state = self._states.get(trk.track_id)
            if state is None or len(state.history) < 2:
                continue

            _, _, kpts_curr = state.history[-1]
            shoulders = self._midpoint(kpts_curr, L_SHOULDER, R_SHOULDER)
            hips = self._midpoint(kpts_curr, L_HIP, R_HIP)
            lower_visible = (
                self._midpoint(kpts_curr, L_KNEE, R_KNEE) is not None
                or self._midpoint(kpts_curr, L_ANKLE, R_ANKLE) is not None
            )

            upright_torso = False
            horizontal_torso = False
            if shoulders is not None and hips is not None:
                dx = abs(shoulders[0] - hips[0])
                dy_signed = hips[1] - shoulders[1]
                dy = abs(dy_signed)
                if dy_signed > max(15.0, 0.8 * dx):
                    upright_torso = True
                elif (
                    dx > 1.35 * max(1.0, dy)
                    and lower_visible
                    and trk.width >= 0.90 * max(1.0, trk.height)
                ):
                    horizontal_torso = True

            # Also check sudden vertical center drop relative to box height over recent history
            _, oldest_trk, _ = state.history[0]
            ts_oldest = state.history[0][0]
            ts_curr = state.history[-1][0]
            dt_span = max(0.1, ts_curr - ts_oldest)
            cy_drop = (trk.center[1] - oldest_trk.center[1]) / max(oldest_trk.height, 40.0)
            wide_flat_box = (
                not upright_torso
                and trk.width > 1.45 * max(1.0, trk.height)
                and (cy_drop > 0.40 / dt_span or shoulders is None)
                and lower_visible
            )

            is_fallen = horizontal_torso or wide_flat_box
            if is_fallen:
                state.fall_streak += 1
            else:
                state.fall_streak = max(0, state.fall_streak - 2)
                continue

            if state.fall_streak >= 3:
                best_score = max(best_score, min(0.94, 0.82 + 0.04 * (state.fall_streak - 3)))

        return best_score

    def _score_shoplifting(
        self,
        tracks: Sequence[TrackedPerson],
        fighting_score: float = 0.0,
        zone: ShopliftingZone | None = None,
    ) -> float:
        """Detect reach-out -> jacket/pocket concealment sequences without desk-typing false alarms."""
        if not tracks or (zone is None and fighting_score >= 0.45):
            for trk in tracks:
                st = self._states.get(trk.track_id)
                if st is not None:
                    st.shoplift_streak = 0
                    st.zone_wrists.clear()
            return 0.0

        best_score = 0.0
        for trk in tracks:
            state = self._states.get(trk.track_id)
            if trk.time_since_update > 1 or state is None or len(state.history) < 2:
                if state is not None:
                    state.zone_wrists.clear()
                continue
            if zone is not None and (trk.time_since_update != 0 or state.history[-1][2] is None):
                state.zone_wrists.clear()
                continue

            ts_prev, _, kpts_prev = state.history[-2]
            ts_curr, trk_curr, kpts_curr = state.history[-1]
            dt = max(0.05, ts_curr - ts_prev)
            norm_scale = max(trk_curr.height, trk_curr.width, 40.0)

            l_sh = self._valid_point(kpts_curr, L_SHOULDER)
            r_sh = self._valid_point(kpts_curr, R_SHOULDER)
            l_hip = self._valid_point(kpts_curr, L_HIP)
            r_hip = self._valid_point(kpts_curr, R_HIP)
            sh_mid = self._midpoint(kpts_curr, L_SHOULDER, R_SHOULDER)
            hip_mid = self._midpoint(kpts_curr, L_HIP, R_HIP)
            if sh_mid is None or hip_mid is None:
                state.zone_wrists.clear()
                continue

            xs_torso = [pt[0] for pt in (l_sh, r_sh, l_hip, r_hip) if pt is not None]
            ys_sh = [pt[1] for pt in (l_sh, r_sh) if pt is not None]
            ys_hip = [pt[1] for pt in (l_hip, r_hip) if pt is not None]
            torso_h = max(30.0, float(np.hypot(sh_mid[0] - hip_mid[0], sh_mid[1] - hip_mid[1])))
            torso_min_x = min(xs_torso)
            torso_max_x = max(xs_torso)
            torso_w = max(25.0, torso_max_x - torso_min_x)
            torso_top_y = min(ys_sh) if ys_sh else sh_mid[1]
            torso_bot_y = max(ys_hip) if ys_hip else hip_mid[1]
            chest_cx = 0.5 * (sh_mid[0] + hip_mid[0])
            chest_cy = sh_mid[1] + 0.45 * (hip_mid[1] - sh_mid[1])
            prev_shoulders = self._midpoint(kpts_prev, L_SHOULDER, R_SHOULDER) if zone is not None else None
            prev_hips = self._midpoint(kpts_prev, L_HIP, R_HIP) if zone is not None else None

            arm_triples = (
                (L_WRIST, L_ELBOW, L_SHOULDER, R_SHOULDER, L_HIP),
                (R_WRIST, R_ELBOW, R_SHOULDER, L_SHOULDER, R_HIP),
            )

            max_arm_speed = 0.0
            reach_detected = False
            chest_conceal_arms = 0
            pocket_conceal_arms = 0
            moving_inward = False
            torso_lean = abs(sh_mid[0] - hip_mid[0]) >= 0.22 * torso_h
            standing_posture = trk_curr.height >= 1.35 * max(1.0, trk_curr.width)

            for wr_idx, el_idx, sh_idx, opp_sh_idx, hip_idx in arm_triples:
                wr = self._valid_point(kpts_curr, wr_idx)
                if wr is None:
                    state.zone_wrists.pop(wr_idx, None)
                    continue
                el = self._valid_point(kpts_curr, el_idx)
                sh = self._valid_point(kpts_curr, sh_idx) or sh_mid
                opp_sh = self._valid_point(kpts_curr, opp_sh_idx)
                hip = self._valid_point(kpts_curr, hip_idx) or hip_mid
                w_prev = self._valid_point(kpts_prev, wr_idx)

                speed = 0.0
                wrist_inward = False
                if w_prev is not None:
                    speed = float(np.hypot(wr[0] - w_prev[0], wr[1] - w_prev[1])) / (dt * norm_scale)
                    max_arm_speed = max(max_arm_speed, speed)
                    d_chest_prev = float(np.hypot(w_prev[0] - chest_cx, w_prev[1] - chest_cy))
                    d_chest_curr = float(np.hypot(wr[0] - chest_cx, wr[1] - chest_cy))
                    d_hip_prev = float(np.hypot(w_prev[0] - hip[0], w_prev[1] - hip[1]))
                    d_hip_curr = float(np.hypot(wr[0] - hip[0], wr[1] - hip[1]))
                    if prev_shoulders is not None and prev_hips is not None:
                        prev_chest = (0.5 * (prev_shoulders[0] + prev_hips[0]),
                                      prev_shoulders[1] + 0.45 * (prev_hips[1] - prev_shoulders[1]))
                        prev_hip = self._valid_point(kpts_prev, hip_idx) or prev_hips
                        d_chest_prev = float(np.hypot(w_prev[0] - prev_chest[0], w_prev[1] - prev_chest[1]))
                        d_hip_prev = float(np.hypot(w_prev[0] - prev_hip[0], w_prev[1] - prev_hip[1]))
                    wrist_inward = (
                        d_chest_curr < d_chest_prev - 0.015 * norm_scale
                        or d_hip_curr < d_hip_prev - 0.015 * norm_scale
                    )
                    moving_inward = moving_inward or wrist_inward

                # Phase 1: Reaching outward toward shelf/product height
                if torso_min_x <= wr[0] <= torso_max_x:
                    dx_out = 0.0
                else:
                    dx_out = min(abs(wr[0] - torso_min_x), abs(wr[0] - torso_max_x))
                arm_reach = float(np.hypot(wr[0] - sh[0], wr[1] - sh[1]))
                if (
                    dx_out >= 0.35 * torso_h
                    and arm_reach >= 0.72 * torso_h
                    and (torso_top_y - 0.15 * torso_h) <= wr[1] <= (torso_bot_y + 0.25 * torso_h)
                    and (torso_lean or speed >= 0.10)
                ):
                    reach_detected = True

                # Phase 2A/2B: Deep upper-jacket chest tuck or side pants-pocket tuck
                if el is None:
                    if zone is not None:
                        self._update_zone_wrist(state, wr_idx, sh_idx, wr, zone, ts_curr, arm_reach / torso_h, False, False)
                    continue

                wr_in_chest_x = (torso_min_x + 0.10 * torso_w) <= wr[0] <= (torso_max_x - 0.10 * torso_w)
                wr_in_chest_y = (torso_top_y + 0.14 * torso_h) <= wr[1] <= (torso_top_y + 0.78 * torso_h)
                inward_from_elbow = abs(el[0] - chest_cx) >= abs(wr[0] - chest_cx) + 0.16 * max(
                    torso_w, 0.35 * torso_h
                )
                crossed_to_opposite = opp_sh is not None and (
                    float(np.hypot(wr[0] - opp_sh[0], wr[1] - opp_sh[1]))
                    < float(np.hypot(el[0] - opp_sh[0], el[1] - opp_sh[1])) - 0.18 * max(torso_w, 0.35 * torso_h)
                )
                chest_tuck = wr_in_chest_x and wr_in_chest_y and (inward_from_elbow or crossed_to_opposite)
                if chest_tuck:
                    chest_conceal_arms += 1

                dist_wr_hip = float(np.hypot(wr[0] - hip[0], wr[1] - hip[1]))
                wr_in_pocket_zone = (
                    (sh_mid[1] + 0.34 * torso_h) <= wr[1] <= (torso_bot_y + 0.18 * torso_h)
                    and dist_wr_hip <= 0.62 * torso_h
                )
                elbow_flared_pocket = (
                    abs(el[0] - chest_cx) >= abs(wr[0] - chest_cx) + 0.14 * max(torso_w, 0.35 * torso_h)
                    and el[1] < (wr[1] - 0.06 * torso_h)
                )
                pocket_tuck = wr_in_pocket_zone and elbow_flared_pocket
                if pocket_tuck:
                    pocket_conceal_arms += 1
                if zone is not None:
                    self._update_zone_wrist(
                        state, wr_idx, sh_idx, wr, zone, ts_curr, arm_reach / torso_h,
                        wrist_inward, chest_tuck or pocket_tuck,
                    )

            if zone is not None:
                continue

            if reach_detected:
                state.last_reach_ts = ts_curr
                state.reach_center = trk_curr.center

            recent_reach = (ts_curr - state.last_reach_ts) <= 4.5
            pose_matched = chest_conceal_arms >= 1 or pocket_conceal_arms >= 1
            fast_pocket_tuck = (
                pocket_conceal_arms >= 1
                and standing_posture
                and max_arm_speed >= 0.25
                and moving_inward
            )
            fast_bimanual_jacket = (
                chest_conceal_arms >= 2
                and standing_posture
                and max_arm_speed >= 0.25
                and moving_inward
            )

            # Snatch and flee: person reached out recently, retracted, then accelerates away rapidly
            _, trk_prev, _ = state.history[-2]
            flee_active = False
            if recent_reach and not reach_detected and state.reach_center is not None:
                box_disp = float(
                    np.hypot(
                        trk_curr.center[0] - state.reach_center[0],
                        trk_curr.center[1] - state.reach_center[1],
                    )
                ) / max(trk_curr.width, 40.0)
                step_speed = float(
                    np.hypot(
                        trk_curr.center[0] - trk_prev.center[0],
                        trk_curr.center[1] - trk_prev.center[1],
                    )
                ) / (dt * norm_scale)
                kalman_speed = float(np.hypot(trk_curr.vx, trk_curr.vy)) / norm_scale
                if (step_speed >= 0.35 or kalman_speed >= 0.40) and box_disp >= 0.45:
                    flee_active = True

            conceal_active = (not reach_detected) and (
                (pose_matched and recent_reach)
                or fast_pocket_tuck
                or fast_bimanual_jacket
                or flee_active
            )

            if conceal_active:
                if (ts_curr - state.last_conceal_ts) <= 2.0:
                    state.shoplift_streak += 1
                else:
                    state.shoplift_streak = 1
                state.last_conceal_ts = ts_curr
            else:
                if (ts_curr - state.last_conceal_ts) > 2.0:
                    state.shoplift_streak = 0
                continue

            if state.shoplift_streak >= 2:
                base = 0.82
                bonus = min(
                    0.11,
                    0.03 * (state.shoplift_streak - 2)
                    + (0.04 if recent_reach else 0.0)
                    + (0.03 if ((chest_conceal_arms + pocket_conceal_arms) >= 2 or flee_active) else 0.0),
                )
                best_score = max(best_score, min(0.93, base + bonus))
            else:
                best_score = max(best_score, 0.56)

        return best_score
