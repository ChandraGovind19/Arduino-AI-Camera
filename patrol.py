"""
patrol.py — PTZ Patrol Route Manager
Handles waypoint storage, patrol looping, and position control.
Runs as a background thread so Flask stays responsive.
"""

import json
import os
import time
import threading
from datetime import datetime

WAYPOINTS_FILE = os.path.join(os.path.dirname(__file__), "waypoints.json")


def _log(msg: str, level: str = "INFO") -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] [Patrol] {msg}")


# -----------------------------------------------------------------------------
#  Waypoint storage
# -----------------------------------------------------------------------------

def load_waypoints() -> list:
    if not os.path.exists(WAYPOINTS_FILE):
        return []
    with open(WAYPOINTS_FILE, "r") as f:
        return json.load(f)


def save_waypoints(waypoints: list) -> None:
    with open(WAYPOINTS_FILE, "w") as f:
        json.dump(waypoints, f, indent=2)
    _log(f"Saved {len(waypoints)} waypoint(s)")


def add_waypoint(name: str, pan: float, tilt: float,
                 zoom: float, dwell: float = 3.0) -> list:
    waypoints = load_waypoints()
    waypoints.append({
        "name":  name,
        "pan":   round(float(pan),  4),
        "tilt":  round(float(tilt), 4),
        "zoom":  round(float(zoom), 4),
        "dwell": round(float(dwell), 1),
    })
    save_waypoints(waypoints)
    _log(f"Added waypoint '{name}'")
    return waypoints


def remove_waypoint(index: int) -> list:
    waypoints = load_waypoints()
    if index < 0 or index >= len(waypoints):
        raise IndexError(f"No waypoint at index {index}")
    removed = waypoints.pop(index)
    save_waypoints(waypoints)
    _log(f"Removed waypoint '{removed['name']}'")
    return waypoints


def update_waypoint(index: int, **kwargs) -> list:
    waypoints = load_waypoints()
    if index < 0 or index >= len(waypoints):
        raise IndexError(f"No waypoint at index {index}")
    for k, v in kwargs.items():
        if k in ("pan", "tilt", "zoom", "dwell"):
            waypoints[index][k] = round(float(v), 4)
        elif k == "name":
            waypoints[index][k] = str(v)
    save_waypoints(waypoints)
    _log(f"Updated waypoint {index}: {kwargs}")
    return waypoints


# -----------------------------------------------------------------------------
#  Patrol thread
# -----------------------------------------------------------------------------

class PatrolManager:
    def __init__(self, ctrl) -> None:
        self.ctrl    = ctrl
        self._thread = None
        self._stop   = threading.Event()
        self._lock   = threading.Lock()

        self._current_waypoint = ""
        self._current_index    = -1
        self._running          = False
        self._error            = ""

    def start(self) -> bool:
        with self._lock:
            if self._running:
                _log("Already running.", "WARN")
                return False
            waypoints = load_waypoints()
            if not waypoints:
                self._error = "No waypoints defined."
                _log(self._error, "WARN")
                return False
            self._stop.clear()
            self._error   = ""
            self._running = True
            self._thread  = threading.Thread(
                target=self._loop, daemon=True, name="PatrolThread"
            )
            self._thread.start()
            _log("Patrol started.")
            return True

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=10)
        with self._lock:
            self._running = False
        _log("Patrol stopped.")

    def goto_waypoint(self, index: int) -> None:
        if self._running:
            self.stop()
        waypoints = load_waypoints()
        if index < 0 or index >= len(waypoints):
            raise IndexError(f"No waypoint at index {index}")
        self._move_to(waypoints[index], index)

    def status(self) -> dict:
        with self._lock:
            return {
                "running":          self._running,
                "current_waypoint": self._current_waypoint,
                "current_index":    self._current_index,
                "waypoint_count":   len(load_waypoints()),
                "error":            self._error,
            }

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                waypoints = load_waypoints()
                if not waypoints:
                    _log("Waypoint list empty — stopping.", "WARN")
                    break
                for i, wp in enumerate(waypoints):
                    if self._stop.is_set():
                        break
                    self._move_to(wp, i)
                    self._stop.wait(timeout=wp.get("dwell", 3.0))
        except Exception as exc:
            self._error = str(exc)
            _log(f"Patrol error: {exc}", "ERROR")
        finally:
            with self._lock:
                self._running          = False
                self._current_waypoint = ""
                self._current_index    = -1

    def _move_to(self, wp: dict, index: int) -> None:
        with self._lock:
            self._current_waypoint = wp["name"]
            self._current_index    = index
        _log(f"Moving to [{index}] '{wp['name']}' "
             f"pan={wp['pan']} tilt={wp['tilt']} zoom={wp['zoom']}")
        self.ctrl.ptz_move_absolute(
            pan=wp["pan"], tilt=wp["tilt"], zoom=wp["zoom"]
        )
        time.sleep(1.5)