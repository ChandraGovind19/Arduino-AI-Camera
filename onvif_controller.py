"""
onvif_controller.py — ONVIF Camera Controller
Combines all methods from the working Pi version with UNO Q fixes.

Install dependencies:
    pip install onvif-zeep zeep requests wsdiscovery
"""

import os
import sys
import time
import threading
import requests
from datetime import datetime, timezone

try:
    from onvif import ONVIFCamera
    from zeep.exceptions import Fault as ZeepFault
except ImportError:
    sys.exit("Missing dependencies. Run: pip install onvif-zeep zeep requests wsdiscovery")

try:
    from wsdiscovery.discovery import ThreadedWSDiscovery as WSDiscovery
    HAS_DISCOVERY = True
except ImportError:
    HAS_DISCOVERY = False
    print("[WARN] wsdiscovery not found — network discovery disabled.")


# -----------------------------------------------------------------------------
#  Helpers
# -----------------------------------------------------------------------------

def _log(msg: str, level: str = "INFO") -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] {msg}")


def discover_cameras(timeout: int = 8) -> list:
    """
    Use WS-Discovery to find ONVIF devices on the local network.
    Returns a list of dicts with 'xaddrs' and 'types'.
    """
    if not HAS_DISCOVERY:
        _log("wsdiscovery not installed — skipping discovery.", "WARN")
        return []

    _log(f"Starting WS-Discovery (timeout={timeout}s)…")
    wsd = WSDiscovery()
    wsd.start()
    services = wsd.searchServices(timeout=timeout)
    wsd.stop()

    cameras = []
    for svc in services:
        xaddrs = [str(x) for x in svc.getXAddrs()]
        types  = [str(t) for t in svc.getTypes()]
        if any("onvif" in t.lower() or "NetworkVideoTransmitter" in t for t in types):
            cameras.append({"xaddrs": xaddrs, "types": types})
            _log(f"  Found: {xaddrs}")

    _log(f"Discovery complete — {len(cameras)} ONVIF device(s) found.")
    return cameras


# -----------------------------------------------------------------------------
#  Controller
# -----------------------------------------------------------------------------

class ONVIFController:
    """
    High-level wrapper around onvif-zeep for common camera operations.
    All methods match the working Pi version with UNO Q compatibility fixes.
    """

    def __init__(
        self,
        host: str,
        port: int = 80,
        username: str = "admin",
        password: str = "admin",
        wsdl_dir: str = None,
    ) -> None:
        self.host     = host
        self.port     = port
        self.username = username
        self.password = password
        self._lock    = threading.Lock()

        # Locate WSDL files from installed package
        if wsdl_dir is None:
            import onvif as _onvif_pkg
            wsdl_dir = os.path.join(os.path.dirname(_onvif_pkg.__file__), "wsdl")
            if not os.path.isdir(wsdl_dir):
                raise RuntimeError(
                    f"WSDL directory not found at {wsdl_dir}\n"
                    "Run the wget commands in the setup guide to download them."
                )

        _log(f"Connecting to {host}:{port} as '{username}'…")
        self.cam = ONVIFCamera(host, port, username, password, wsdl_dir)

        # Lazy-initialised service handles
        self._media   = None
        self._ptz     = None
        self._imaging = None
        self._device  = None

        # Profile state — always initialised so attribute always exists
        self.profile_token: str  = None
        self.profiles:      list = []

        _log("Connection object created.")

    # ── Service accessors ─────────────────────────────────────────────────────

    @property
    def device(self):
        if self._device is None:
            self._device = self.cam.create_devicemgmt_service()
        return self._device

    @property
    def media(self):
        if self._media is None:
            self._media = self.cam.create_media_service()
        return self._media

    @property
    def ptz(self):
        if self._ptz is None:
            try:
                self._ptz = self.cam.create_ptz_service()
            except Exception as exc:
                _log(f"PTZ service unavailable: {exc}", "WARN")
        return self._ptz

    @property
    def imaging(self):
        if self._imaging is None:
            try:
                self._imaging = self.cam.create_imaging_service()
            except Exception as exc:
                _log(f"Imaging service unavailable: {exc}", "WARN")
        return self._imaging

    # ── Device information ────────────────────────────────────────────────────

    def get_device_info(self) -> dict:
        """Return manufacturer, model, firmware, serial number."""
        info = self.device.GetDeviceInformation()
        result = {
            "manufacturer": str(info.Manufacturer),
            "model":        str(info.Model),
            "firmware":     str(info.FirmwareVersion),
            "serial":       str(info.SerialNumber),
            "hardware_id":  str(info.HardwareId),
        }
        _log(f"Device: {result['manufacturer']} {result['model']} "
             f"(FW {result['firmware']})")
        return result

    def get_capabilities(self):
        """Retrieve the full ONVIF capability tree."""
        caps = self.device.GetCapabilities({"Category": "All"})
        _log("Capabilities retrieved.")
        return caps

    def sync_time(self) -> None:
        """Push the board's current UTC time to the camera."""
        now = datetime.now(timezone.utc)
        time_params = self.device.create_type("SetSystemDateAndTime")
        time_params.DateTimeType    = "Manual"
        time_params.DaylightSavings = False
        time_params.TimeZone        = {"TZ": "UTC"}
        time_params.UTCDateTime     = {
            "Time": {"Hour": now.hour,  "Minute": now.minute, "Second": now.second},
            "Date": {"Year": now.year,  "Month":  now.month,  "Day":    now.day},
        }
        self.device.SetSystemDateAndTime(time_params)
        _log(f"Camera time synced to {now.strftime('%Y-%m-%d %H:%M:%S')} UTC")

    # ── Media / profiles ──────────────────────────────────────────────────────

    def get_profiles(self) -> list:
        """Fetch all media profiles and auto-select the first one."""
        self.profiles = self.media.GetProfiles()
        _log(f"Found {len(self.profiles)} profile(s):")
        for p in self.profiles:
            _log(f"  [{p.token}] {p.Name}")
        if self.profiles and self.profile_token is None:
            self.profile_token = self.profiles[0].token
            _log(f"Auto-selected profile: {self.profile_token}")
        return self.profiles

    def select_profile(self, index: int = 0) -> str:
        """Select a profile by list index; returns its token."""
        if not self.profiles:
            self.get_profiles()
        self.profile_token = self.profiles[index].token
        _log(f"Selected profile [{index}]: {self.profile_token}")
        return self.profile_token

    def get_stream_uri(self, protocol: str = "RTSP") -> str:
        """
        Get the streaming URI for the active profile.
        Credentials are injected into the URI automatically.
        """
        if not self.profile_token:
            self.get_profiles()

        req = self.media.create_type("GetStreamUri")
        req.ProfileToken = self.profile_token
        req.StreamSetup  = {
            "Stream":    "RTP-Unicast",
            "Transport": {"Protocol": protocol},
        }
        resp = self.media.GetStreamUri(req)
        uri  = str(resp.Uri)

        # Inject credentials so OpenCV/ffmpeg can authenticate
        uri = self._inject_credentials(uri)
        _log(f"Stream URI [{protocol}]: {uri}")
        return uri

    def _inject_credentials(self, uri: str) -> str:
        """Inject username:password into an RTSP/HTTP URI if not already present."""
        if self.username and "@" not in uri:
            proto, rest = uri.split("://", 1)
            return f"{proto}://{self.username}:{self.password}@{rest}"
        return uri

    def get_snapshot_uri(self) -> str:
        """Get the JPEG snapshot URI for the active profile."""
        if not self.profile_token:
            self.get_profiles()
        req = self.media.create_type("GetSnapshotUri")
        req.ProfileToken = self.profile_token
        resp = self.media.GetSnapshotUri(req)
        uri  = str(resp.Uri)
        _log(f"Snapshot URI: {uri}")
        return uri

    def capture_snapshot(self, save_path: str = "snapshot.jpg") -> str:
        """Download a JPEG snapshot from the camera and save it to disk."""
        uri = self.get_snapshot_uri()
        _log(f"Downloading snapshot → {save_path}")
        resp = requests.get(
            uri,
            auth=requests.auth.HTTPDigestAuth(self.username, self.password),
            timeout=10,
            stream=True,
        )
        resp.raise_for_status()
        with open(save_path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=8192):
                fh.write(chunk)
        size_kb = os.path.getsize(save_path) / 1024
        _log(f"Snapshot saved: {save_path} ({size_kb:.1f} KB)")
        return os.path.abspath(save_path)

    # ── PTZ control ───────────────────────────────────────────────────────────

    def _require_ptz(self) -> None:
        if self.ptz is None:
            raise RuntimeError("PTZ service is not available on this camera.")
        if not self.profile_token:
            self.get_profiles()

    def ptz_move_continuous(
        self,
        pan: float  = 0.0,
        tilt: float = 0.0,
        zoom: float = 0.0,
        duration: float = 1.0,
    ) -> None:
        """Move continuously for duration seconds then stop."""
        self._require_ptz()
        with self._lock:
            req = self.ptz.create_type("ContinuousMove")
            req.ProfileToken = self.profile_token
            req.Velocity     = {
                "PanTilt": {"x": float(pan),  "y": float(tilt)},
                "Zoom":    {"x": float(zoom)},
            }
            _log(f"PTZ continuous: pan={pan} tilt={tilt} zoom={zoom} for {duration}s")
            self.ptz.ContinuousMove(req)
        time.sleep(duration)
        self.ptz_stop()

    def ptz_move_absolute(
        self,
        pan: float  = 0.0,
        tilt: float = 0.0,
        zoom: float = 0.0,
    ) -> None:
        """Move to an absolute PTZ position (-1.0 to +1.0)."""
        self._require_ptz()
        with self._lock:
            req = self.ptz.create_type("AbsoluteMove")
            req.ProfileToken = self.profile_token
            req.Position     = {
                "PanTilt": {"x": float(pan),  "y": float(tilt)},
                "Zoom":    {"x": float(zoom)},
            }
            req.Speed = {
                "PanTilt": {"x": 0.5, "y": 0.5},
                "Zoom":    {"x": 0.5},
            }
            _log(f"PTZ absolute: pan={pan} tilt={tilt} zoom={zoom}")
            self.ptz.AbsoluteMove(req)

    def ptz_move_relative(
        self,
        pan: float  = 0.0,
        tilt: float = 0.0,
        zoom: float = 0.0,
    ) -> None:
        """Move relative to current position."""
        self._require_ptz()
        with self._lock:
            req = self.ptz.create_type("RelativeMove")
            req.ProfileToken = self.profile_token
            req.Translation  = {
                "PanTilt": {"x": float(pan),  "y": float(tilt)},
                "Zoom":    {"x": float(zoom)},
            }
            req.Speed = {
                "PanTilt": {"x": 0.5, "y": 0.5},
                "Zoom":    {"x": 0.5},
            }
            _log(f"PTZ relative: pan={pan} tilt={tilt} zoom={zoom}")
            self.ptz.RelativeMove(req)

    def ptz_stop(self, pan_tilt: bool = True, zoom: bool = True) -> None:
        """Stop all PTZ movement."""
        self._require_ptz()
        with self._lock:
            req = self.ptz.create_type("Stop")
            req.ProfileToken = self.profile_token
            req.PanTilt      = pan_tilt
            req.Zoom         = zoom
            self.ptz.Stop(req)
        _log("PTZ stopped.")

    def ptz_go_home(self) -> None:
        """Move PTZ to the camera's configured home position."""
        self._require_ptz()
        with self._lock:
            req = self.ptz.create_type("GotoHomePosition")
            req.ProfileToken = self.profile_token
            req.Speed        = {
                "PanTilt": {"x": 0.5, "y": 0.5},
                "Zoom":    {"x": 0.5},
            }
            self.ptz.GotoHomePosition(req)
        _log("PTZ → home position.")

    def ptz_set_home(self) -> None:
        """Save current PTZ position as the home preset."""
        self._require_ptz()
        with self._lock:
            req = self.ptz.create_type("SetHomePosition")
            req.ProfileToken = self.profile_token
            self.ptz.SetHomePosition(req)
        _log("Current PTZ position saved as home.")

    def ptz_get_status(self) -> dict:
        """Return current PTZ position and move status as plain Python types."""
        self._require_ptz()
        with self._lock:
            req = self.ptz.create_type("GetStatus")
            req.ProfileToken = self.profile_token
            status = self.ptz.GetStatus(req)

        pos = status.Position
        # Always cast to plain float — zeep/numpy types break JSON serialisation
        result = {
            "pan":         float(pos.PanTilt.x) if pos.PanTilt else 0.0,
            "tilt":        float(pos.PanTilt.y) if pos.PanTilt else 0.0,
            "zoom":        float(pos.Zoom.x)    if pos.Zoom    else 0.0,
            "move_status": str(status.MoveStatus),
        }
        _log(f"PTZ status: {result}")
        return result

    # ── Preset management ─────────────────────────────────────────────────────

    def ptz_save_preset(self, name: str) -> str:
        """Save current PTZ position as a named preset. Returns preset token."""
        self._require_ptz()
        with self._lock:
            req = self.ptz.create_type("SetPreset")
            req.ProfileToken = self.profile_token
            req.PresetName   = name
            resp  = self.ptz.SetPreset(req)
            token = str(resp.PresetToken)
        _log(f"Preset saved: '{name}' (token={token})")
        return token

    def ptz_goto_preset(self, token: str, speed: float = 0.5) -> None:
        """Move PTZ to a saved preset by token."""
        self._require_ptz()
        with self._lock:
            req = self.ptz.create_type("GotoPreset")
            req.ProfileToken = self.profile_token
            req.PresetToken  = token
            req.Speed        = {
                "PanTilt": {"x": speed, "y": speed},
                "Zoom":    {"x": speed},
            }
            self.ptz.GotoPreset(req)
        _log(f"PTZ → preset {token}")

    def ptz_list_presets(self) -> list:
        """Return all saved PTZ presets."""
        self._require_ptz()
        with self._lock:
            req = self.ptz.create_type("GetPresets")
            req.ProfileToken = self.profile_token
            presets = self.ptz.GetPresets(req)
        result = [{"token": str(p.token), "name": str(p.Name)} for p in presets]
        _log(f"Presets ({len(result)}): {result}")
        return result

    # ── Imaging settings ──────────────────────────────────────────────────────

    def get_imaging_settings(self):
        """Return current imaging settings (brightness, contrast etc.)."""
        if self.imaging is None:
            raise RuntimeError("Imaging service unavailable.")
        if not self.profiles:
            self.get_profiles()
        video_source_token = self.profiles[0].VideoSourceConfiguration.SourceToken
        req = self.imaging.create_type("GetImagingSettings")
        req.VideoSourceToken = video_source_token
        settings = self.imaging.GetImagingSettings(req)
        _log(f"Imaging settings retrieved for source {video_source_token}")
        return settings

    def set_brightness(self, value: float) -> None:
        """Set camera brightness (0–100 typical range)."""
        if self.imaging is None:
            raise RuntimeError("Imaging service unavailable.")
        if not self.profiles:
            self.get_profiles()
        video_source_token = self.profiles[0].VideoSourceConfiguration.SourceToken
        settings = self.get_imaging_settings()
        settings.Brightness = value
        req = self.imaging.create_type("SetImagingSettings")
        req.VideoSourceToken = video_source_token
        req.ImagingSettings  = settings
        req.ForcePersistence = True
        self.imaging.SetImagingSettings(req)
        _log(f"Brightness set to {value}")