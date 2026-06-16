#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from hb_interfaces.msg import BotCmd, BotCmdArray, Pose2D, Poses2D
from linkattacher_msgs.srv import AttachLink, DetachLink
import json
import math
import time
from typing import Tuple, List, Dict, Optional

ARM_TUCKED_BASE, ARM_TUCKED_ELBOW = 45.0, 45.0
ARM_EXTEND_BASE, ARM_EXTEND_ELBOW = 90.0, 90.0
SAFE_APPROACH_DISTANCE = 162.0
MANIP_OFFSET = 100.0
WAYPOINT_REACHED_DIST = 50.0
DOCK_REACHED_DIST = 20.0
ATTACH_RETRY_ANGLES = [10, -30, 50, -70, 90, -110, 130, -150, 170]

ROBOTS = {
    4: {"name": "hb_glacio", "quadrant": "top_left",    "bounds": lambda x, y: x < 1219 and y < 1219, "dock": (864.0, 145.0)},
    0: {"name": "hb_crystal","quadrant": "bottom_left", "bounds": lambda x, y: x < 1219 and y > 1219, "dock": (1218.0, 145.0)},
    2: {"name": "hb_frostbite","quadrant": "top_right", "bounds": lambda x, y: x > 1219 and y < 1219, "dock": (1568.0, 145.0)}
}

DROP_ZONES = {
    "D1": {"color": "red",   "x_min": 1020.0, "x_max": 1410.0, "y_min": 1075.0, "y_max": 1355.0},
    "D2": {"color": "green", "x_min": 675.0,  "x_max": 965.0,  "y_min": 1920.0, "y_max": 2115.0},
    "D3": {"color": "blue",  "x_min": 1470.0, "x_max": 1762.0, "y_min": 1895.0, "y_max": 2090.0}
}

WAYPOINTS = {
    "TLB": (700.0, 1505.0),
    "BLR": (1215.0, 1605.0),
    "TRG": (820.0, 900.0),
    "BRR": (1742.0, 1215.0),
    "BRG": (1280.0, 1700.0),
    "BLB": (1200.0, 1700.0),
    "BLD": (700.0, 1215.0),
    "BRD": (1742.0, 1215.0),
    "BLD2": (700.0, 750.0),
    "BRD2": (1700.0, 750.0),
    "BLD0": (700.0, 1505.0),
    "BRD0": (1742.0, 1505.0)
}

class ZoneManager:
    def __init__(self):
        self.zones: Dict[str, Dict[str, float]] = DROP_ZONES.copy()
        self.centers: Dict[str, Tuple[float, float]] = {}
        self.cardinals: Dict[str, Dict[str, Tuple[float, float]]] = {}
        self.corners: Dict[str, Dict[str, Tuple[float, float]]] = {}
        for zn, rect in self.zones.items():
            cx = (rect["x_min"] + rect["x_max"]) / 2.0
            cy = (rect["y_min"] + rect["y_max"]) / 2.0
            w = rect["x_max"] - rect["x_min"]
            h = rect["y_max"] - rect["y_min"]
            self.centers[zn] = (cx, cy)
            dx = (w + 100.0) / 2.0
            dy = (h + 100.0) / 2.0
            self.cardinals[zn] = {
                "W": (cx - dx, cy),
                "E": (cx + dx, cy),
                "S": (cx, cy - dy),
                "N": (cx, cy + dy)
            }
            self.corners[zn] = {
                "SW": (cx - dx, cy - dy),
                "SE": (cx + dx, cy - dy),
                "NW": (cx - dx, cy + dy),
                "NE": (cx + dx, cy + dy)
            }
        self.zone_occupied_by: Dict[str, Optional[int]] = {zn: None for zn in self.zones}
        self.cardinal_used_for_entry: Dict[str, Dict[str, bool]] = {
            zn: {k: False for k in self.cardinals[zn].keys()} for zn in self.cardinals
        }
        self.zone_cardinal_order: Dict[str, List[str]] = {zn: [] for zn in self.zones}

    @staticmethod
    def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def get_center(self, zone_name: str) -> Tuple[float, float]:
        return self.centers[zone_name]

    def nearest_available_cardinal(self, pos: Tuple[float, float], zone_name: str) -> Tuple[str, Tuple[float, float]]:
        cardinals = self.cardinals[zone_name]
        order = self.zone_cardinal_order[zone_name]
        if zone_name in ["D2", "D3"]:
            for side in ["W", "E"]:
                if not self.cardinal_used_for_entry[zone_name][side]:
                    self.cardinal_used_for_entry[zone_name][side] = True
                    self.zone_cardinal_order[zone_name].append(side)
                    return side, cardinals[side]
            if not self.cardinal_used_for_entry[zone_name]["S"]:
                self.cardinal_used_for_entry[zone_name]["S"] = True
                self.zone_cardinal_order[zone_name].append("S")
                return "S", cardinals["S"]
            lbl, pt = min(cardinals.items(), key=lambda kv: self._dist(pos, kv[1]))
            self.zone_cardinal_order[zone_name].append(lbl)
            return lbl, pt
        if not order:
            label, pt = min(cardinals.items(), key=lambda kv: self._dist(pos, kv[1]))
            self.zone_cardinal_order[zone_name].append(label)
            return label, pt
        first = order[0]
        opposite = {"W": "E", "E": "W", "N": "S", "S": "N"}
        adjacent = {"W": ["N", "S"], "E": ["N", "S"], "N": ["E", "W"], "S": ["E", "W"]}
        if len(order) == 1:
            opp = opposite.get(first)
            if opp and not self.cardinal_used_for_entry[zone_name][opp]:
                self.zone_cardinal_order[zone_name].append(opp)
                return opp, cardinals[opp]
        if len(order) == 2:
            for a in adjacent.get(first, []):
                if not self.cardinal_used_for_entry[zone_name][a]:
                    self.zone_cardinal_order[zone_name].append(a)
                    return a, cardinals[a]
        best_label, best_pt, best_d = None, None, float('inf')
        for lbl, pt in cardinals.items():
            if not self.cardinal_used_for_entry[zone_name][lbl]:
                d = self._dist(pos, pt)
                if d < best_d:
                    best_label, best_pt, best_d = lbl, pt, d
        if best_label:
            self.zone_cardinal_order[zone_name].append(best_label)
            return best_label, best_pt
        label, pt = min(cardinals.items(), key=lambda kv: self._dist(pos, kv[1]))
        self.zone_cardinal_order[zone_name].append(label)
        return label, pt

    def mark_cardinal_used(self, zone_name: str, label: str):
        if label in self.cardinal_used_for_entry[zone_name]:
            self.cardinal_used_for_entry[zone_name][label] = True
        if label not in self.zone_cardinal_order[zone_name]:
            self.zone_cardinal_order[zone_name].append(label)

    def request_entry(self, bot_id: int, zone_name: str) -> bool:
        if self.zone_occupied_by[zone_name] is None:
            self.zone_occupied_by[zone_name] = bot_id
            return True
        return False

    def release_zone(self, bot_id: int, zone_name: str):
        if self.zone_occupied_by.get(zone_name) == bot_id:
            self.zone_occupied_by[zone_name] = None

    def get_exit_corner_after_cardinal(self, zone_name: str, used_cardinal_label: str) -> Tuple[float, float]:
        corners = self.corners[zone_name]
        mapping = {
            "W": ["NW", "SW"],
            "E": ["NE", "SE"],
            "N": ["NW", "NE"],
            "S": ["SW", "SE"]
        }
        candidates = [corners[k] for k in mapping.get(used_cardinal_label, []) if k in corners]
        if not candidates:
            all_c = list(corners.values())
            return min(all_c, key=lambda c: (c[1], c[0]))
        top_miny = min(c[1] for c in candidates)
        top_candidates = [c for c in candidates if c[1] <= top_miny + 1e-6]
        best = min(top_candidates, key=lambda c: (c[0] + c[1]))
        return best

class MultiRobotController(Node):
    def __init__(self):
        super().__init__('multi_robot_controller')
        self.cmd_pub = self.create_publisher(BotCmdArray, '/bot_cmd', 10)
        self.bot_pose_sub = self.create_subscription(Poses2D, '/bot_pose', self.bot_pose_cb, 10)
        self.crate_pose_sub = self.create_subscription(Poses2D, '/crate_pose', self.crate_pose_cb, 10)
        self.zone_mgr = ZoneManager()
        self.attach_cli = self.create_client(AttachLink, '/attach_link')
        self.detach_cli = self.create_client(DetachLink, '/detach_link')
        while not self.attach_cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('[multi_robot_controller] waiting for attach_link service...')
        while not self.detach_cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('[multi_robot_controller] waiting for detach_link service...')
        self.timer = self.create_timer(0.05, self.control_loop)
        self.bot_pose: Dict[int, Optional[Pose2D]] = {4: None, 0: None, 2: None}
        self.crates: Dict[int, Dict] = {}
        self.bot_target_crate: Dict[int, Optional[int]] = {4: None, 0: None, 2: None}
        self.bot_state: Dict[int, str] = {4: "tuck_arm", 0: "tuck_arm", 2: "tuck_arm"}
        self.bot_state_time: Dict[int, float] = {4: time.time(), 0: time.time(), 2: time.time()}
        self.bot_rotation_angle_deg: Dict[int, float] = {4: 0.0, 0: 0.0, 2: 0.0}
        self.bot_rotation_direction: Dict[int, int] = {4: -1, 0: -1, 2: -1}
        self.bot_attached_crate_id: Dict[int, Optional[int]] = {4: None, 0: None, 2: None}
        self.bot_attached_crate_color: Dict[int, Optional[str]] = {4: None, 0: None, 2: None}
        self.bot_current_retry_index: Dict[int, int] = {4: 0, 0: 0, 2: 0}
        self.bot_crates_completed: Dict[int, int] = {4: 0, 0: 0, 2: 0}
        self.abandoned_crates: List[int] = []
        self.crates_being_targeted = set()
        self.bot_drop_point: Dict[int, Optional[Tuple[float, float]]] = {4: None, 0: None, 2: None}
        self.bot_drop_zone: Dict[int, Optional[str]] = {4: None, 0: None, 2: None}
        self.bot_planned_path: Dict[int, List[Tuple[float, float]]] = {4: [], 0: [], 2: []}
        self.bot_current_waypoint_idx: Dict[int, int] = {4: 0, 0: 0, 2: 0}
        self.bots_completed_first_drop: List[int] = []
        self.fourth_crate_bot: Optional[int] = None
        self.get_logger().info("[multi_robot_controller] Initialized")

    def get_crate_color(self, crate_id: int) -> str:
        if crate_id % 3 == 0:
            return "red"
        elif crate_id % 3 == 1:
            return "green"
        else:
            return "blue"

    def get_zone_name_from_color(self, color: str) -> str:
        if color == "red":
            return "D1"
        if color == "green":
            return "D2"
        if color == "blue":
            return "D3"
        return "D1"

    def region_of_point(self, x: float, y: float) -> str:
        mid = 1219.0
        left = x < mid
        top = y < mid
        if left and top:
            return "TL"
        if not left and top:
            return "TR"
        if left and not top:
            return "BL"
        return "BR"

    def docking_path_for_region(self, region: str, dock: Tuple[float, float]) -> List[Tuple[float, float]]:
        BLD0 = WAYPOINTS["BLD0"]
        BRD0 = WAYPOINTS["BRD0"]
        BLD  = WAYPOINTS["BLD"]
        BRD  = WAYPOINTS["BRD"]
        BLD2 = WAYPOINTS["BLD2"]
        BRD2 = WAYPOINTS["BRD2"]
        if region == "TL":
            return [WAYPOINTS["TLB"], dock]
        if region == "TR":
            return [WAYPOINTS["TRG"], dock]
        if region == "BL":
            return [BLD0, BLD, BLD2, dock]
        if region == "BR":
            return [BRD0, BRD, BRD2, dock]
        return [dock]

    def bot_pose_cb(self, msg: Poses2D):
        for pose in msg.poses:
            if pose.id in ROBOTS:
                self.bot_pose[pose.id] = pose

    def crate_pose_cb(self, msg: Poses2D):
        for pose in msg.poses:
            color = self.get_crate_color(pose.id)
            self.crates[pose.id] = {"x": pose.x, "y": pose.y, "color": color, "pose": pose}
            for bot_id, cfg in ROBOTS.items():
                if cfg["bounds"](pose.x, pose.y):
                    if (self.bot_target_crate[bot_id] is None and
                        self.bot_state[bot_id] == "waiting_for_crate" and
                        self.bot_crates_completed[bot_id] == 0 and
                        pose.id not in self.crates_being_targeted):
                        self.bot_target_crate[bot_id] = pose.id
                        self.crates_being_targeted.add(pose.id)
                        self.enter_state(bot_id, "approach", f"[BOT {bot_id}] Assigned crate {pose.id} ({color})")
            if pose.x > 1770 and pose.y > 1219:
                if self.fourth_crate_bot is not None:
                    fb = self.fourth_crate_bot
                    if (self.bot_target_crate[fb] is None and
                        self.bot_state[fb] == "waiting_for_fourth_crate" and
                        pose.id not in self.crates_being_targeted):
                        self.bot_target_crate[fb] = pose.id
                        self.crates_being_targeted.add(pose.id)
                        self.enter_state(fb, "approach", f"[BOT {fb}] Assigned 4th crate {pose.id} ({color})")

    def try_assign_abandoned_crate(self):
        if not self.abandoned_crates:
            return
        free_bots = [bid for bid in [4, 0, 2]
                     if self.bot_state[bid] in ["waiting_for_crate", "mission_complete"]
                     and self.bot_target_crate[bid] is None]
        if not free_bots:
            return
        crate_id = self.abandoned_crates[0]
        if crate_id in self.crates and crate_id not in self.crates_being_targeted:
            bot_id = free_bots[0]
            self.abandoned_crates.pop(0)
            self.bot_target_crate[bot_id] = crate_id
            self.crates_being_targeted.add(crate_id)
            self.get_logger().info(f"[Recovery] Bot {bot_id} assigned abandoned crate {crate_id}")
            self.enter_state(bot_id, "approach", f"[BOT {bot_id}] Rescue {crate_id}")

    def enter_state(self, bot_id: int, new_state: str, msg: Optional[str] = None):
        self.bot_state[bot_id] = new_state
        self.bot_state_time[bot_id] = time.time()
        if msg:
            self.get_logger().info(msg)

    def select_fourth_crate_bot(self):
        if self.fourth_crate_bot is not None:
            return
        if not self.bots_completed_first_drop:
            return
        self.fourth_crate_bot = self.bots_completed_first_drop[0]
        self.get_logger().info(f"[MISSION] Bot {self.fourth_crate_bot} assigned to fetch 4th crate (first finisher)")

    def control_loop(self):
        self.try_assign_abandoned_crate()
        self.select_fourth_crate_bot()
        for bot_id in [4, 0, 2]:
            try:
                self.control_bot(bot_id)
            except Exception as e:
                self.get_logger().error(f"[ERROR] control_bot({bot_id}): {e}")

    def drive_towards(self, bot_id: int, target: Tuple[float, float], speed_scale: float = 1.0):
        pos = self.bot_pose[bot_id]
        if pos is None:
            return
        ex = target[0] - pos.x
        ey = target[1] - pos.y
        th = math.radians(pos.w)
        g = 0.004 * speed_scale
        vx_world = g * ex
        vy_world = g * ey
        vx_world = max(-0.6, min(0.6, vx_world))
        vy_world = max(-0.6, min(0.6, vy_world))
        vxb = vx_world * math.cos(th) + vy_world * math.sin(th)
        vyb = -vx_world * math.sin(th) + vy_world * math.cos(th)
        m1, m2, m3 = self.holonomic_ik(vxb, vyb, 0)
        self.send_cmd(bot_id, m1 * 20, m2 * 20, m3 * 20, ARM_TUCKED_BASE, ARM_TUCKED_ELBOW)

    def control_bot(self, bot_id: int):
        state = self.bot_state[bot_id]
        pos = self.bot_pose[bot_id]
        if state == "tuck_arm":
            if time.time() - self.bot_state_time[bot_id] < 2.0:
                self.send_cmd(bot_id, 0, 0, 0, ARM_TUCKED_BASE, ARM_TUCKED_ELBOW)
            else:
                self.enter_state(bot_id, "waiting_for_crate", f"[BOT {bot_id}] ready")
            return
        if state in ["waiting_for_crate", "waiting_for_fourth_crate", "mission_complete"]:
            self.send_cmd(bot_id, 0, 0, 0, ARM_TUCKED_BASE, ARM_TUCKED_ELBOW)
            return
        if pos is None:
            return
        allowed_zone_name = None
        carried_color = self.bot_attached_crate_color[bot_id]
        if carried_color:
            allowed_zone_name = self.get_zone_name_from_color(carried_color)
        if state == "approach":
            crate_id = self.bot_target_crate[bot_id]
            if crate_id is None or crate_id not in self.crates:
                return
            crate = self.crates[crate_id]
            if crate["x"] < 1219 and crate["y"] < 1219:
                safe_dist = SAFE_APPROACH_DISTANCE + 20
            elif crate["x"] < 1219 and crate["y"] > 1219:
                safe_dist = SAFE_APPROACH_DISTANCE + 20
            elif crate["x"] > 1219 and crate["y"] < 1219:
                safe_dist = SAFE_APPROACH_DISTANCE
            else:
                safe_dist = SAFE_APPROACH_DISTANCE + 10
            ex = crate["x"] - pos.x
            ey = crate["y"] - pos.y
            d = math.hypot(ex, ey)
            if abs(d - safe_dist) < 15:
                self.bot_current_retry_index[bot_id] = 0
                self.enter_state(bot_id, "compute_angle", f"[BOT {bot_id}] reached approach distance ({d:.0f}mm)")
            else:
                self.drive_towards(bot_id, (crate["x"], crate["y"]))
            return
        if state == "compute_angle":
            crate_id = self.bot_target_crate[bot_id]
            if crate_id is None or crate_id not in self.crates:
                return
            crate = self.crates[crate_id]
            bh = math.radians(pos.w)
            mfx = pos.x + MANIP_OFFSET * math.cos(bh)
            mfy = pos.y + MANIP_OFFSET * math.sin(bh)
            mbx = pos.x - MANIP_OFFSET * math.cos(bh)
            mby = pos.y - MANIP_OFFSET * math.sin(bh)
            v1x, v1y = mfx - mbx, mfy - mby
            v2x, v2y = crate["x"] - mbx, crate["y"] - mby
            sd = self.normalize_angle(math.degrees(math.atan2(v1x * v2y - v1y * v2x, v1x * v2x + v1y * v2y)))
            if crate["x"] > 1219 and crate["y"] < 1219:
                sd = self.normalize_angle(sd - 180)
                self.bot_rotation_direction[bot_id] = 1
            elif crate["x"] > 1219 and crate["y"] > 1219:
                sd = self.normalize_angle(sd - 180)
                self.bot_rotation_direction[bot_id] = 1
            else:
                self.bot_rotation_direction[bot_id] = -1
            self.bot_rotation_angle_deg[bot_id] = abs(sd / 1.62)
            self.enter_state(bot_id, "rotate_timed", f"[BOT {bot_id}] rotating {self.bot_rotation_angle_deg[bot_id]:.1f}°")
            return
        if state == "rotate_timed":
            rs = 45.0
            elapsed = time.time() - self.bot_state_time[bot_id]
            om = self.bot_rotation_direction[bot_id] * math.radians(rs)
            tt = abs(self.bot_rotation_angle_deg[bot_id]) / rs if rs != 0 else 0
            if elapsed < tt:
                m1, m2, m3 = self.holonomic_ik(0, 0, om)
                self.send_cmd(bot_id, m1 * 20, m2 * 20, m3 * 20, ARM_TUCKED_BASE, ARM_TUCKED_ELBOW)
            else:
                self.enter_state(bot_id, "extend_arm", f"[BOT {bot_id}] rotate complete")
            return
        if state == "rotate_for_retry":
            rs = 45.0
            elapsed = time.time() - self.bot_state_time[bot_id]
            idx = max(1, self.bot_current_retry_index[bot_id]) - 1
            retry_angle = ATTACH_RETRY_ANGLES[idx] if idx < len(ATTACH_RETRY_ANGLES) else ATTACH_RETRY_ANGLES[-1]
            rotation_needed = abs(retry_angle) / 1.62
            om = -math.radians(rs) if retry_angle > 0 else math.radians(rs)
            tt = rotation_needed / rs if rs != 0 else 0
            if elapsed < tt:
                m1, m2, m3 = self.holonomic_ik(0, 0, om)
                self.send_cmd(bot_id, m1 * 20, m2 * 20, m3 * 20, ARM_TUCKED_BASE, ARM_TUCKED_ELBOW)
            else:
                self.enter_state(bot_id, "extend_arm", f"[BOT {bot_id}] retry rotate done")
            return
        if state == "extend_arm":
            if time.time() - self.bot_state_time[bot_id] < 2.0:
                self.send_cmd(bot_id, 0, 0, 0, ARM_EXTEND_BASE, ARM_EXTEND_ELBOW)
            else:
                self.enter_state(bot_id, "attach_crate", f"[BOT {bot_id}] arm extended")
            return
        if state == "attach_crate":
            crate_id = self.bot_target_crate[bot_id]
            if crate_id is None:
                return
            color = self.get_crate_color(crate_id)
            self.call_attach_link_service(bot_id, color)
            self.enter_state(bot_id, "waiting_for_service", f"[BOT {bot_id}] attaching crate {crate_id}")
            return
        if state == "waiting_for_service":
            self.send_cmd(bot_id, 0, 0, 0, ARM_EXTEND_BASE, ARM_EXTEND_ELBOW)
            return
        if state == "retract_arm":
            if time.time() - self.bot_state_time[bot_id] < 2.0:
                self.send_cmd(bot_id, 0, 0, 0, ARM_TUCKED_BASE, ARM_TUCKED_ELBOW)
                return
            color = self.bot_attached_crate_color[bot_id]
            if color is None:
                self.get_logger().error(f"[BOT {bot_id}] retract_arm but no attached color")
                self.enter_state(bot_id, "go_to_dock", f"[BOT {bot_id}] no crate, docking")
                return
            zone_name = self.get_zone_name_from_color(color)
            card_label, card_pt = self.zone_mgr.nearest_available_cardinal((pos.x, pos.y), zone_name)
            special_waypoint = None
            if bot_id == 2 and color == "green" and self.bot_crates_completed[bot_id] == 0 and bot_id != self.fourth_crate_bot:
                special_waypoint = WAYPOINTS["TRG"]
            elif bot_id == 0 and color == "blue" and self.bot_crates_completed[bot_id] == 0:
                special_waypoint = WAYPOINTS["BLB"]
            elif bot_id == self.fourth_crate_bot and color == "green":
                special_waypoint = WAYPOINTS["BRG"]
            planned_list: List[Tuple[float, float]] = []
            try:
                BC = (1620.0, 1700.0)
                if color == "blue" and zone_name == "D3":
                    is_east_entry = (card_label == "E")
                    if is_east_entry:
                        blue_regions = []
                        for cid, cinfo in self.crates.items():
                            if cinfo["color"] == "blue":
                                blue_regions.append(self.region_of_point(cinfo["x"], cinfo["y"]))
                        has_TR_blue = ("TR" in blue_regions)
                        has_TL_or_BL_blue = ("TL" in blue_regions or "BL" in blue_regions)
                        if has_TR_blue and has_TL_or_BL_blue:
                            planned_list.append(BC)
                            self.get_logger().info(f"[BOT {bot_id}] BC detour applied (TR blue + TL/BL blue, east-entry)")
            except Exception as e:
                self.get_logger().error(f"BC rule error: {e}")
            crate_id = self.bot_attached_crate_id[bot_id]
            if crate_id is not None and crate_id in self.crates:
                original_region = self.region_of_point(self.crates[crate_id]["x"], self.crates[crate_id]["y"])
                if color == "blue" and original_region == "TL":
                    planned_list.append(WAYPOINTS["TLB"])
                    planned_list.append(WAYPOINTS["BRG"])
                    planned_list.append(card_pt)
                    self.get_logger().info(f"[BOT {bot_id}] blue crate from TL -> TLB -> BRG -> cardinal {card_pt}")
                else:
                    if special_waypoint:
                        planned_list.append(special_waypoint)
                        planned_list.append(card_pt)
                        self.get_logger().info(f"[BOT {bot_id}] using special waypoint {special_waypoint} before heading to {zone_name}")
                    else:
                        planned_list.append(card_pt)
            else:
                if special_waypoint:
                    planned_list.append(special_waypoint)
                    planned_list.append(card_pt)
                else:
                    planned_list.append(card_pt)
            self.bot_planned_path[bot_id] = planned_list
            self.bot_current_waypoint_idx[bot_id] = 0
            self.bot_drop_point[bot_id] = card_pt
            self.bot_drop_zone[bot_id] = zone_name
            self.get_logger().info(f"[BOT {bot_id}] planned path to {zone_name} via {self.bot_planned_path[bot_id]}")
            self.enter_state(bot_id, "go_to_entry_point", f"[BOT {bot_id}] going to entry")
            return
        if state == "go_to_entry_point":
            path = self.bot_planned_path[bot_id]
            if not path:
                self.enter_state(bot_id, "go_to_dock", f"[BOT {bot_id}] no path to entry")
                return
            idx = self.bot_current_waypoint_idx[bot_id]
            if idx < len(path):
                target = path[idx]
                dist = math.hypot(target[0] - pos.x, target[1] - pos.y)
                if dist < WAYPOINT_REACHED_DIST:
                    self.bot_current_waypoint_idx[bot_id] += 1
                else:
                    self.drive_towards(bot_id, target)
                return
            else:
                cardinal_pt = self.bot_drop_point[bot_id]
                zone_name = self.bot_drop_zone[bot_id]
                if cardinal_pt is None or zone_name is None:
                    self.enter_state(bot_id, "go_to_dock", f"[BOT {bot_id}] missing drop info")
                    return
                dist = math.hypot(cardinal_pt[0] - pos.x, cardinal_pt[1] - pos.y)
                if dist < WAYPOINT_REACHED_DIST:
                    if self.zone_mgr.request_entry(bot_id, zone_name):
                        for lbl, pt in self.zone_mgr.cardinals[zone_name].items():
                            if abs(pt[0] - cardinal_pt[0]) < 1e-6 and abs(pt[1] - cardinal_pt[1]) < 1e-6:
                                self.zone_mgr.mark_cardinal_used(zone_name, lbl)
                                break
                        self.enter_state(bot_id, "enter_zone", f"[BOT {bot_id}] entering {zone_name}")
                    else:
                        self.enter_state(bot_id, "wait_at_cardinal", f"[BOT {bot_id}] waiting at cardinal for {zone_name}")
                else:
                    self.drive_towards(bot_id, cardinal_pt)
                return
        if state == "wait_at_cardinal":
            self.send_cmd(bot_id, 0, 0, 0, ARM_TUCKED_BASE, ARM_TUCKED_ELBOW)
            zone_name = self.bot_drop_zone[bot_id]
            if zone_name is None:
                self.enter_state(bot_id, "go_to_dock", f"[BOT {bot_id}] lost zone")
                return
            if self.zone_mgr.zone_occupied_by.get(zone_name) is None:
                if self.zone_mgr.request_entry(bot_id, zone_name):
                    self.enter_state(bot_id, "enter_zone", f"[BOT {bot_id}] got entry for {zone_name}")
            return
        if state == "enter_zone":
            zone_name = self.bot_drop_zone[bot_id]
            if zone_name is None:
                self.enter_state(bot_id, "go_to_dock", f"[BOT {bot_id}] lost zone on enter")
                return
            if allowed_zone_name != zone_name:
                center = self.zone_mgr.get_center(zone_name)
                self.bot_planned_path[bot_id] = [center]
                self.bot_current_waypoint_idx[bot_id] = 0
                self.enter_state(bot_id, "go_to_entry_point", f"[BOT {bot_id}] blocked from entering {zone_name}")
                return
            center = self.zone_mgr.get_center(zone_name)
            dist_center = math.hypot(center[0] - pos.x, center[1] - pos.y)
            if dist_center < WAYPOINT_REACHED_DIST:
                self.enter_state(bot_id, "extend_for_detach", f"[BOT {bot_id}] at center {zone_name}")
            else:
                self.drive_towards(bot_id, center)
            return
        if state == "extend_for_detach":
            if time.time() - self.bot_state_time[bot_id] < 2.0:
                self.send_cmd(bot_id, 0, 0, 0, ARM_EXTEND_BASE, ARM_EXTEND_ELBOW)
            else:
                self.enter_state(bot_id, "detach_crate", f"[BOT {bot_id}] detaching")
            return
        if state == "detach_crate":
            self.call_detach_link_service(bot_id)
            self.enter_state(bot_id, "waiting_detach_service", f"[BOT {bot_id}] waiting detach service")
            return
        if state == "waiting_detach_service":
            self.send_cmd(bot_id, 0, 0, 0, ARM_EXTEND_BASE, ARM_EXTEND_ELBOW)
            return
        if state == "retract_after_detach":
            if time.time() - self.bot_state_time[bot_id] < 2.0:
                self.send_cmd(bot_id, 0, 0, 0, ARM_TUCKED_BASE, ARM_TUCKED_ELBOW)
                return
            self.bot_crates_completed[bot_id] += 1
            if bot_id not in self.bots_completed_first_drop:
                self.bots_completed_first_drop.append(bot_id)
                if self.fourth_crate_bot is None:
                    self.fourth_crate_bot = bot_id
                    self.get_logger().info(f"[MISSION] Bot {bot_id} first finisher -> fourth_crate_bot")
            crate_id = self.bot_attached_crate_id[bot_id]
            if crate_id in self.crates_being_targeted:
                self.crates_being_targeted.remove(crate_id)
            zone_name = self.bot_drop_zone[bot_id]
            if zone_name is None:
                self.enter_state(bot_id, "go_to_dock", f"[BOT {bot_id}] missing drop info after detach")
                return
            center = self.zone_mgr.get_center(zone_name)
            zone_name = self.bot_drop_zone[bot_id]
            center = self.zone_mgr.get_center(zone_name)
            if zone_name == "D1":
                best_label = "S"
                cardinal_pt = self.zone_mgr.cardinals["D1"]["S"]
            else:
                vec_x = pos.x - center[0]
                vec_y = pos.y - center[1]
                best_label = None
                best_dot = -float('inf')
                cardinal_pt = None
                for lbl, pt in self.zone_mgr.cardinals[zone_name].items():
                    cvec = (pt[0] - center[0], pt[1] - center[1])
                    dot = cvec[0] * vec_x + cvec[1] * vec_y
                    if dot > best_dot:
                        best_dot = dot
                        best_label = lbl
                        cardinal_pt = pt
            if cardinal_pt is None:
                best_label, cardinal_pt = min(self.zone_mgr.cardinals[zone_name].items(),
                                              key=lambda kv: math.hypot(kv[1][0] - pos.x, kv[1][1] - pos.y))
            planned: List[Tuple[float, float]] = []
            planned.append(cardinal_pt)
            if zone_name in ["D2", "D3"]:
                exit_corner = self.zone_mgr.get_exit_corner_after_cardinal(zone_name, best_label)
                if not planned or planned[-1] != exit_corner:
                    planned.append(exit_corner)
            self.bot_planned_path[bot_id] = planned
            self.bot_current_waypoint_idx[bot_id] = 0
            self.bot_attached_crate_id[bot_id] = None
            self.bot_attached_crate_color[bot_id] = None
            self.bot_target_crate[bot_id] = None
            if bot_id == self.fourth_crate_bot and self.bot_crates_completed[bot_id] == 1:
                self.enter_state(bot_id, "exit_zone", f"[BOT {bot_id}] exiting and will wait for 4th")
            else:
                self.enter_state(bot_id, "exit_zone", f"[BOT {bot_id}] exiting")
            return
        if state == "exit_zone":
            path = self.bot_planned_path[bot_id]
            if not path:
                zone_name = self.bot_drop_zone[bot_id]
                if zone_name:
                    self.zone_mgr.release_zone(bot_id, zone_name)
                if zone_name == "D1":
                    self.bot_planned_path[bot_id] = []
                    self.bot_current_waypoint_idx[bot_id] = 0
                else:
                    self.bot_planned_path[bot_id] = []
                    self.bot_current_waypoint_idx[bot_id] = 0
                self.bot_drop_zone[bot_id] = None
                self.bot_drop_point[bot_id] = None
                if bot_id == self.fourth_crate_bot and self.bot_crates_completed[bot_id] == 1:
                    self.enter_state(bot_id, "waiting_for_fourth_crate",
                                    f"[BOT {bot_id}] waiting for 4th crate")
                else:
                    self.enter_state(bot_id, "go_to_dock",
                                    f"[BOT {bot_id}] heading to dock")
                return
            idx = self.bot_current_waypoint_idx[bot_id]
            if idx < len(path):
                target = path[idx]
                dist = math.hypot(target[0] - pos.x, target[1] - pos.y)
                if dist < WAYPOINT_REACHED_DIST:
                    self.bot_current_waypoint_idx[bot_id] += 1
                else:
                    self.drive_towards(bot_id, target)
                return
            zone_name = self.bot_drop_zone[bot_id]
            if zone_name:
                self.zone_mgr.release_zone(bot_id, zone_name)
            self.bot_drop_zone[bot_id] = None
            self.bot_drop_point[bot_id] = None
            self.bot_planned_path[bot_id] = []
            self.bot_current_waypoint_idx[bot_id] = 0
            if bot_id == self.fourth_crate_bot and self.bot_crates_completed[bot_id] == 1:
                self.enter_state(bot_id, "waiting_for_fourth_crate", f"[BOT {bot_id}] waiting for 4th crate")
            else:
                self.enter_state(bot_id, "go_to_dock", f"[BOT {bot_id}] heading to dock")
            return

        if state == "go_to_dock":

            dock = ROBOTS[bot_id]["dock"]
            region = self.region_of_point(pos.x, pos.y)

            # ----------------------------------------------------
            # 1. If no docking path exists → generate new path
            # ----------------------------------------------------
            if not self.bot_planned_path[bot_id]:

                if region == "BL":
                    self.bot_planned_path[bot_id] = [
                        WAYPOINTS["BLD0"],
                        WAYPOINTS["BLD"],
                        WAYPOINTS["BLD2"],
                        dock
                    ]
                    self.get_logger().info(f"[BOT {bot_id}] BL → BLD0→BLD→BLD2→Dock")

                elif region == "BR":
                    self.bot_planned_path[bot_id] = [
                        WAYPOINTS["BRD0"],
                        WAYPOINTS["BRD"],
                        WAYPOINTS["BRD2"],
                        dock
                    ]
                    self.get_logger().info(f"[BOT {bot_id}] BR → BRD0→BRD→BRD2→Dock")

                elif region == "TL":
                    if bot_id == 0:
                        self.bot_planned_path[bot_id] = [dock]
                        self.get_logger().info(f"[BOT {bot_id}] TL but BOT0 → Direct Dock")
                    elif bot_id == 4:
                        self.bot_planned_path[bot_id] = [
                            WAYPOINTS["BLD2"],
                            dock
                        ]
                    else:
                        self.bot_planned_path[bot_id] = [
                            WAYPOINTS["BRD2"],
                            dock
                        ]
                        self.get_logger().info(f"[BOT {bot_id}] TL → BRD2→Dock")

                elif region == "TR":
                    if bot_id == 0:
                        self.bot_planned_path[bot_id] = [dock]
                        self.get_logger().info(f"[BOT {bot_id}] TR but BOT0 → Direct Dock")
                    elif bot_id == 4:
                        self.bot_planned_path[bot_id] = [
                            WAYPOINTS["BLD2"],
                            dock
                        ]
                    else:
                        self.bot_planned_path[bot_id] = [
                            WAYPOINTS["BRD2"],
                            dock
                        ]
                        self.get_logger().info(f"[BOT {bot_id}] TL → BRD2→Dock")

                self.bot_current_waypoint_idx[bot_id] = 0

            # ----------------------------------------------------
            # 2. Cross-routing — FIXED VERSION
            # ----------------------------------------------------
            bld2 = WAYPOINTS["BLD2"]
            brd2 = WAYPOINTS["BRD2"]

            # BOT 4 → If at BRD2 → go to BLD2 → Dock
            if bot_id == 4:
                dist_to_brd2 = math.hypot(pos.x - brd2[0], pos.y - brd2[1])
                # tighter condition + safety (must NOT be near BLD2)
                if dist_to_brd2 < 30 and math.hypot(pos.x - bld2[0], pos.y - bld2[1]) > 200:
                    self.bot_planned_path[bot_id] = [bld2, dock]
                    self.bot_current_waypoint_idx[bot_id] = 0
                    self.get_logger().info("[BOT 4] Cross-route FIXED: BRD2 → BLD2 → Dock")

                    # force movement to avoid freeze
                    self.drive_towards(bot_id, bld2)
                    return

            # BOT 2 → If at BLD2 → go to BRD2 → Dock
            if bot_id == 2:
                dist_to_bld2 = math.hypot(pos.x - bld2[0], pos.y - bld2[1])
                if dist_to_bld2 < 30 and math.hypot(pos.x - brd2[0], pos.y - brd2[1]) > 200:
                    self.bot_planned_path[bot_id] = [brd2, dock]
                    self.bot_current_waypoint_idx[bot_id] = 0
                    self.get_logger().info("[BOT 2] Cross-route FIXED: BLD2 → BRD2 → Dock")

                    # force movement to avoid freeze
                    self.drive_towards(bot_id, brd2)
                    return

            # ----------------------------------------------------
            # 3. Follow active docking path
            # ----------------------------------------------------
            path = self.bot_planned_path[bot_id]
            idx = self.bot_current_waypoint_idx[bot_id]

            if idx < len(path):
                wp = path[idx]
                dist = math.hypot(wp[0] - pos.x, wp[1] - pos.y)
                if dist < WAYPOINT_REACHED_DIST:
                    self.bot_current_waypoint_idx[bot_id] += 1
                else:
                    self.drive_towards(bot_id, wp)
                return

            # ----------------------------------------------------
            # 4. Final docking approach
            # ----------------------------------------------------
            dx = dock[0] - pos.x
            dy = dock[1] - pos.y
            if math.hypot(dx, dy) < DOCK_REACHED_DIST:
                self.send_cmd(bot_id, 0, 0, 0, ARM_TUCKED_BASE, ARM_TUCKED_ELBOW)
                self.enter_state(bot_id, "mission_complete", f"[BOT {bot_id}] docked")
            else:
                self.drive_towards(bot_id, dock)

            return


    def call_attach_link_service(self, bot_id: int, color: str):
        crate_id = self.bot_target_crate[bot_id]
        if crate_id is None:
            return
        crate_model = f"crate_{color}_{crate_id}"
        crate_link = f"box_link_{crate_id}"
        req = AttachLink.Request()
        req.data = json.dumps({
            "model1_name": ROBOTS[bot_id]["name"],
            "link1_name": "arm_link_2",
            "model2_name": crate_model,
            "link2_name": crate_link
        })
        future = self.attach_cli.call_async(req)
        future.add_done_callback(lambda f, bid=bot_id: self.attach_callback(f, bid))

    def attach_callback(self, future, bot_id: int):
        try:
            response = future.result()
            if response.success:
                crate_id = self.bot_target_crate[bot_id]
                color = self.get_crate_color(crate_id) if crate_id is not None else None
                self.bot_attached_crate_color[bot_id] = color
                self.bot_attached_crate_id[bot_id] = crate_id
                self.get_logger().info(f"[BOT {bot_id}] attached crate {crate_id} ({color})")
                self.enter_state(bot_id, "retract_arm", f"[BOT {bot_id}] retracting with crate")
            else:
                if self.bot_current_retry_index[bot_id] < len(ATTACH_RETRY_ANGLES):
                    self.bot_current_retry_index[bot_id] += 1
                    self.get_logger().info(f"[BOT {bot_id}] attach retry #{self.bot_current_retry_index[bot_id]}")
                    self.enter_state(bot_id, "rotate_for_retry", f"[BOT {bot_id}] rotate for retry")
                else:
                    crate_id = self.bot_target_crate[bot_id]
                    if crate_id in self.crates and self.bot_pose[bot_id]:
                        crate = self.crates[crate_id]
                        pos = self.bot_pose[bot_id]
                        vec_x = crate["x"] - pos.x
                        vec_y = crate["y"] - pos.y
                        length = math.hypot(vec_x, vec_y)
                        if length > 1e-6:
                            move_ratio = 10.0 / length
                            pos.x += vec_x * move_ratio
                            pos.y += vec_y * move_ratio
                            self.bot_pose[bot_id] = pos
                            self.bot_current_retry_index[bot_id] = 0
                            self.get_logger().warning(f"[BOT {bot_id}] moved 10mm closer for retry")
                            self.enter_state(bot_id, "compute_angle", f"[BOT {bot_id}] recompute angle after close move")
                            return
                    crate_id = self.bot_target_crate[bot_id]
                    if crate_id is not None and crate_id not in self.abandoned_crates:
                        self.abandoned_crates.append(crate_id)
                    if crate_id in self.crates_being_targeted:
                        self.crates_being_targeted.remove(crate_id)
                    if crate_id in self.crates:
                        cpose = self.crates[crate_id]
                        if cpose["x"] > 1219 and cpose["y"] > 1219 and bot_id == self.fourth_crate_bot:
                            self.fourth_crate_bot = None
                    self.bot_target_crate[bot_id] = None
                    self.enter_state(bot_id, "go_to_dock", f"[BOT {bot_id}] abandoning crate after attach failure")
        except Exception as e:
            self.get_logger().error(f"[BOT {bot_id}] attach_callback exception: {e}")

    def call_detach_link_service(self, bot_id: int):
        crate_id = self.bot_attached_crate_id[bot_id]
        color = self.bot_attached_crate_color[bot_id]
        if crate_id is None or color is None:
            return
        crate_model = f"crate_{color}_{crate_id}"
        crate_link = f"box_link_{crate_id}"
        req = DetachLink.Request()
        req.data = json.dumps({
            "model1_name": ROBOTS[bot_id]["name"],
            "link1_name": "arm_link_2",
            "model2_name": crate_model,
            "link2_name": crate_link
        })
        future = self.detach_cli.call_async(req)
        future.add_done_callback(lambda f, bid=bot_id: self.detach_callback(f, bid))

    def detach_callback(self, future, bot_id: int):
        try:
            response = future.result()
            if response.success:
                self.get_logger().info(f"[BOT {bot_id}] detached crate")
                crate_id = self.bot_attached_crate_id[bot_id]
                if crate_id in self.crates_being_targeted:
                    self.crates_being_targeted.remove(crate_id)
                self.bot_target_crate[bot_id] = None
                self.bot_attached_crate_id[bot_id] = None
                self.bot_attached_crate_color[bot_id] = None
                self.enter_state(bot_id, "retract_after_detach", f"[BOT {bot_id}] retract after detach")
            else:
                self.get_logger().error(f"[BOT {bot_id}] detach failed")
        except Exception as e:
            self.get_logger().error(f"[BOT {bot_id}] detach_callback exception: {e}")

    def holonomic_ik(self, vx, vy, om):
        r, R, s = 0.185, 0.185, math.sqrt(3)
        vx_c = -vx
        return (
            (1.0 / r) * (0.5 * vx_c + (s / 2.0) * vy + R * om),
            (1.0 / r) * (0.5 * vx_c - (s / 2.0) * vy + R * om),
            (1.0 / r) * (-vx_c + R * om)
        )

    @staticmethod
    def normalize_angle(a: float) -> float:
        while a > 180:
            a -= 360
        while a < -180:
            a += 360
        return a

    def send_cmd(self, bot_id: int, m1, m2, m3, base, elbow):
        msg = BotCmdArray()
        cmd = BotCmd()
        cmd.id = bot_id
        cmd.m1 = float(m1)
        cmd.m2 = float(m2)
        cmd.m3 = float(m3)
        cmd.base = float(base)
        cmd.elbow = float(elbow)
        msg.cmds = [cmd]
        self.cmd_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = MultiRobotController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            try:
                node.destroy_node()
            except Exception:
                pass
        rclpy.shutdown()

if __name__ == "__main__":
    main()
