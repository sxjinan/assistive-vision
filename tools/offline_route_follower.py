from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROUTE_DIR = PROJECT_ROOT / "assets" / "offline_routes" / "named_routes"
DEFAULT_POIS = PROJECT_ROOT / "assets" / "offline_routes" / "GPS_wgs84.json"
DEFAULT_STATUS_JSON = PROJECT_ROOT / "outputs" / "navigation" / "nav_status.json"
EARTH_RADIUS_M = 6_371_000.0

ROUTE_NAME_OVERRIDES = {
    "jingyuanb_to_dongqu_canteen": "静园B到东区饭堂",
    "jingyuanb_to_tianjie": "静园B到天街",
    "library_to_gongxun": "图书馆到工训楼",
}


@dataclass(frozen=True)
class Poi:
    index: int
    name: str
    lat: float
    lon: float


@dataclass(frozen=True)
class GpsFix:
    lat: float
    lon: float
    source: str
    timestamp: float
    satellites: int | None = None
    hdop: float | None = None


@dataclass(frozen=True)
class Maneuver:
    index: int
    instruction: str
    begin_shape_index: int
    end_shape_index: int
    distance_km: float
    time_sec: float


@dataclass(frozen=True)
class Route:
    route_id: str
    route_name: str
    coordinates: list[list[float]]
    maneuvers: list[Maneuver]
    distance_km: float
    time_sec: float
    start: Poi
    target: Poi
    raw: dict[str, Any]


class NavigationError(RuntimeError):
    pass


def main() -> int:
    args = parse_args()
    route_dir = args.route_dir.expanduser()
    pois = load_pois(args.pois.expanduser())

    if args.list_routes:
        list_routes(route_dir, pois)
        return 0

    route_path = resolve_route_path(args, route_dir)
    route = load_route(route_path, pois)
    print_route_summary(route)

    if args.once:
        fix = initial_fix(args, route)
        remaining_m = None
        off_route_m = None
        if fix:
            nearest_index, off_route_m = nearest_route_vertex(fix, route)
            remaining_m = remaining_route_distance_m(nearest_index, route)
        write_navigation_status(
            args.status_json,
            navigation_status_payload(
                route=route,
                fix=fix,
                distance_to_target_m=remaining_m,
                off_route_m=off_route_m,
                next_maneuver_index=0,
                status="planned",
            ),
        )
        return 0

    navigate_loop(args, route)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Board-local offline route follower using precomputed Valhalla routes.")
    parser.add_argument("--route-id", help="Route JSON stem under --route-dir, for example jingyuanb_to_tianjie.")
    parser.add_argument("--route-json", type=Path, help="Explicit precomputed Valhalla route JSON.")
    parser.add_argument("--route-dir", type=Path, default=DEFAULT_ROUTE_DIR, help="Directory containing precomputed route JSON files.")
    parser.add_argument("--pois", type=Path, default=DEFAULT_POIS, help="POI JSON with WGS84 coordinates.")
    parser.add_argument("--list-routes", action="store_true", help="List available precomputed routes and exit.")
    parser.add_argument("--status-json", type=Path, default=DEFAULT_STATUS_JSON, help="Navigation status JSON consumed by the vision app.")
    parser.add_argument("--once", action="store_true", help="Write one planned status and exit.")
    parser.add_argument("--simulate-route", action="store_true", help="Simulate GPS fixes along the selected route.")
    parser.add_argument("--current-lat", type=float, default=None)
    parser.add_argument("--current-lon", type=float, default=None)
    parser.add_argument("--nmea-file", type=Path, default=None, help="Read one valid GPS fix from an NMEA text file each loop.")
    parser.add_argument("--serial-port", default=None, help="Read live NMEA from GNSS serial port, for example /dev/ttyUSB0.")
    parser.add_argument("--baudrate", type=int, default=9600)
    parser.add_argument("--gps-timeout", type=float, default=5.0)
    parser.add_argument("--min-satellites", type=int, default=3)
    parser.add_argument("--max-hdop", type=float, default=None)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--maneuver-radius-m", type=float, default=25.0)
    parser.add_argument("--arrival-radius-m", type=float, default=20.0)
    parser.add_argument("--off-route-distance-m", type=float, default=60.0)
    parser.add_argument("--tts-cmd", default=None, help="Optional TTS command called as [tts_cmd, text].")
    return parser.parse_args()


def resolve_route_path(args: argparse.Namespace, route_dir: Path) -> Path:
    if args.route_json:
        return args.route_json.expanduser()
    if not args.route_id:
        raise NavigationError("需要指定 --route-id 或 --route-json；可先用 --list-routes 查看可用路线")
    route_id = str(args.route_id).removesuffix(".json")
    return route_dir / f"{route_id}.json"


def list_routes(route_dir: Path, pois: list[Poi]) -> None:
    if not route_dir.exists():
        raise NavigationError(f"路线目录不存在：{route_dir}")
    for path in sorted(route_dir.glob("*.json")):
        route = load_route(path, pois)
        print(
            f"{route.route_id}\t{route.route_name}\t"
            f"{route.start.name} -> {route.target.name}\t"
            f"{route.distance_km:.3f} km\t{route.time_sec:.0f} s"
        )


def load_pois(path: Path) -> list[Poi]:
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    pois: list[Poi] = []
    for index, record in enumerate(records, start=1):
        wgs84 = record.get("wgs84") or {}
        pois.append(Poi(index=index, name=str(record["name"]), lat=float(wgs84["lat"]), lon=float(wgs84["lon"])))
    return pois


def nearest_poi(lat: float, lon: float, pois: list[Poi]) -> Poi:
    if not pois:
        return Poi(index=0, name="未知地点", lat=lat, lon=lon)
    return min(pois, key=lambda item: haversine_m(lat, lon, item.lat, item.lon))


def load_route(path: Path, pois: list[Poi]) -> Route:
    if not path.exists():
        raise NavigationError(f"路线文件不存在：{path}")
    result = json.loads(path.read_text(encoding="utf-8-sig"))
    trip = result.get("trip")
    if not isinstance(trip, dict):
        raise NavigationError(f"路线文件缺少 trip 字段：{path}")
    leg = trip["legs"][0]
    coordinates = decode_valhalla_shape(leg["shape"])
    locations = trip.get("locations") or []
    start_location = locations[0] if locations else {"lat": coordinates[0][1], "lon": coordinates[0][0]}
    target_location = locations[-1] if locations else {"lat": coordinates[-1][1], "lon": coordinates[-1][0]}
    start = nearest_poi(float(start_location["lat"]), float(start_location["lon"]), pois)
    target = nearest_poi(float(target_location["lat"]), float(target_location["lon"]), pois)

    maneuvers: list[Maneuver] = []
    for index, item in enumerate(leg.get("maneuvers", []), start=1):
        instruction = item.get("instruction") or item.get("verbal_pre_transition_instruction") or ""
        maneuvers.append(
            Maneuver(
                index=index,
                instruction=localize_instruction(str(instruction)),
                begin_shape_index=int(item.get("begin_shape_index", 0)),
                end_shape_index=int(item.get("end_shape_index", 0)),
                distance_km=float(item.get("length", 0.0)),
                time_sec=float(item.get("time", 0.0)),
            )
        )

    summary = trip.get("summary", {})
    route_id = path.stem
    return Route(
        route_id=route_id,
        route_name=ROUTE_NAME_OVERRIDES.get(route_id, route_id),
        coordinates=coordinates,
        maneuvers=maneuvers,
        distance_km=float(summary.get("length", 0.0)),
        time_sec=float(summary.get("time", 0.0)),
        start=start,
        target=target,
        raw=result,
    )


def print_route_summary(route: Route) -> None:
    print(f"[navigation] route: {route.route_name}")
    print(f"[navigation] start: {route.start.index}. {route.start.name}")
    print(f"[navigation] target: {route.target.index}. {route.target.name}")
    print(f"[navigation] distance: {route.distance_km:.3f} km")
    print(f"[navigation] time: {route.time_sec:.0f} s")
    for maneuver in route.maneuvers:
        print(f"{maneuver.index:02d}. {maneuver.instruction} ({maneuver.distance_km:.3f} km, {maneuver.time_sec:.0f} s)")


def navigate_loop(args: argparse.Namespace, route: Route) -> None:
    next_maneuver = 0
    if route.maneuvers:
        speak(f"开始导航，目的地 {route.target.name}。{route.maneuvers[0].instruction}", args.tts_cmd)
        next_maneuver = 1

    for fix in live_fix_source(args, route):
        nearest_index, off_route_m = nearest_route_vertex(fix, route)
        remaining_m = remaining_route_distance_m(nearest_index, route)
        last_instruction = ""

        if remaining_m <= args.arrival_radius_m:
            arrived_text = f"已到达目的地 {route.target.name}"
            write_navigation_status(
                args.status_json,
                navigation_status_payload(
                    route=route,
                    fix=fix,
                    distance_to_target_m=remaining_m,
                    off_route_m=off_route_m,
                    next_maneuver_index=len(route.maneuvers),
                    status="arrived",
                    arrived=True,
                    last_instruction=arrived_text,
                ),
            )
            speak(arrived_text, args.tts_cmd)
            return

        if off_route_m > args.off_route_distance_m:
            write_navigation_status(
                args.status_json,
                navigation_status_payload(
                    route=route,
                    fix=fix,
                    distance_to_target_m=remaining_m,
                    off_route_m=off_route_m,
                    next_maneuver_index=next_maneuver,
                    status="off_route",
                    last_instruction="检测到偏离路线，请回到规划路线附近",
                ),
            )
            time.sleep(max(0.0, float(args.poll_interval)))
            continue

        while next_maneuver < len(route.maneuvers):
            maneuver = route.maneuvers[next_maneuver]
            point_index = max(0, min(maneuver.begin_shape_index, len(route.coordinates) - 1))
            lon, lat = route.coordinates[point_index]
            distance_to_maneuver = haversine_m(fix.lat, fix.lon, lat, lon)
            passed_maneuver = nearest_index >= maneuver.begin_shape_index
            if distance_to_maneuver > args.maneuver_radius_m and not passed_maneuver:
                break
            speak(maneuver.instruction, args.tts_cmd)
            last_instruction = maneuver.instruction
            next_maneuver += 1

        route_complete = bool(route.maneuvers) and next_maneuver >= len(route.maneuvers)
        write_navigation_status(
            args.status_json,
            navigation_status_payload(
                route=route,
                fix=fix,
                distance_to_target_m=remaining_m,
                off_route_m=off_route_m,
                next_maneuver_index=next_maneuver,
                status="arrived" if route_complete else "navigating",
                arrived=route_complete,
                last_instruction=last_instruction,
            ),
        )
        if route_complete:
            return
        time.sleep(max(0.0, float(args.poll_interval)))


def live_fix_source(args: argparse.Namespace, route: Route) -> Iterable[GpsFix]:
    if args.simulate_route:
        for lon, lat in route.coordinates:
            yield GpsFix(lat=lat, lon=lon, source="simulate_route", timestamp=time.time())
            time.sleep(max(0.0, float(args.poll_interval)))
        return

    if args.current_lat is not None and args.current_lon is not None:
        yield GpsFix(lat=float(args.current_lat), lon=float(args.current_lon), source="manual", timestamp=time.time())
        return

    if args.nmea_file is not None:
        while True:
            yield read_fix_from_nmea_file(args.nmea_file.expanduser())
            time.sleep(max(0.0, float(args.poll_interval)))

    if args.serial_port:
        while True:
            yield read_fix_from_serial(
                args.serial_port,
                args.baudrate,
                args.gps_timeout,
                args.min_satellites,
                args.max_hdop,
            )
            time.sleep(max(0.0, float(args.poll_interval)))

    raise NavigationError("没有当前位置来源。请使用 --simulate-route、--current-lat/--current-lon、--nmea-file 或 --serial-port")


def initial_fix(args: argparse.Namespace, route: Route) -> GpsFix | None:
    if args.current_lat is not None and args.current_lon is not None:
        return GpsFix(lat=float(args.current_lat), lon=float(args.current_lon), source="manual", timestamp=time.time())
    if args.simulate_route and route.coordinates:
        lon, lat = route.coordinates[0]
        return GpsFix(lat=lat, lon=lon, source="simulate_route", timestamp=time.time())
    if args.nmea_file is not None:
        return read_fix_from_nmea_file(args.nmea_file.expanduser())
    return None


def navigation_status_payload(
    route: Route,
    fix: GpsFix | None,
    distance_to_target_m: float | None,
    off_route_m: float | None,
    next_maneuver_index: int,
    status: str,
    arrived: bool = False,
    last_instruction: str = "",
) -> dict[str, Any]:
    next_maneuver = None
    if 0 <= next_maneuver_index < len(route.maneuvers):
        next_maneuver = route.maneuvers[next_maneuver_index]
    navigation = {
        "enabled": True,
        "status": status,
        "target_name": route.target.name,
        "target_index": int(route.target.index),
        "target_lat": float(route.target.lat),
        "target_lon": float(route.target.lon),
        "remaining_distance_m": optional_number(distance_to_target_m),
        "distance_to_target_m": optional_number(distance_to_target_m),
        "target_distance_m": optional_number(distance_to_target_m),
        "off_route_m": optional_number(off_route_m),
        "has_gps_fix": fix is not None,
        "arrived": bool(arrived),
        "rerouting": False,
        "next_instruction": next_maneuver.instruction if next_maneuver else "",
        "next_maneuver_index": int(next_maneuver.index) if next_maneuver else None,
        "next_maneuver": maneuver_to_dict(next_maneuver),
        "last_instruction": last_instruction,
        "route_id": route.route_id,
        "route_name": route.route_name,
        "route_distance_km": float(route.distance_km),
        "route_time_sec": float(route.time_sec),
        "speech_priority": 5,
        "speech_level": "P3",
        "speech_category": "navigation",
        "engine": "precomputed_route_follower",
    }
    return {
        "timestamp": time.time(),
        "remaining_distance_m": optional_number(distance_to_target_m),
        "distance_to_target_m": optional_number(distance_to_target_m),
        "target_distance_m": optional_number(distance_to_target_m),
        "navigation": navigation,
        "gps": gps_fix_to_dict(fix),
        "route": {
            "id": route.route_id,
            "name": route.route_name,
            "distance_km": float(route.distance_km),
            "time_sec": float(route.time_sec),
            "maneuver_count": len(route.maneuvers),
        },
    }


def write_navigation_status(path: Path, payload: dict[str, Any]) -> None:
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def decode_valhalla_shape(shape: str, precision: int = 6) -> list[list[float]]:
    factor = 10**precision
    lat = 0
    lon = 0
    index = 0
    coordinates: list[list[float]] = []
    while index < len(shape):
        result = 1
        shift = 0
        while True:
            byte = ord(shape[index]) - 63 - 1
            index += 1
            result += byte << shift
            shift += 5
            if byte < 0x1F:
                break
        lat += ~(result >> 1) if result & 1 else result >> 1

        result = 1
        shift = 0
        while True:
            byte = ord(shape[index]) - 63 - 1
            index += 1
            result += byte << shift
            shift += 5
            if byte < 0x1F:
                break
        lon += ~(result >> 1) if result & 1 else result >> 1
        coordinates.append([lon / factor, lat / factor])
    return coordinates


def localize_instruction(text: str) -> str:
    original = text.strip()
    if not original:
        return original
    normalized = original.rstrip(".")
    normalized = normalized.replace("the walkway", "步道").replace("the path", "小路")
    lower = normalized.lower()
    direction_map = {
        "north": "北",
        "south": "南",
        "east": "东",
        "west": "西",
        "northeast": "东北",
        "northwest": "西北",
        "southeast": "东南",
        "southwest": "西南",
    }
    if lower == "you have arrived at your destination":
        return "已到达目的地"
    if lower == "turn left":
        return "左转"
    if lower == "turn right":
        return "右转"
    if lower == "continue":
        return "继续直行"
    match = re.match(r"walk ([a-z]+)$", lower)
    if match:
        direction = direction_map.get(match.group(1), match.group(1))
        return f"向{direction}步行"
    match = re.match(r"turn left onto (.+)$", normalized, flags=re.IGNORECASE)
    if match:
        return f"左转进入 {match.group(1)}"
    match = re.match(r"turn right onto (.+)$", normalized, flags=re.IGNORECASE)
    if match:
        return f"右转进入 {match.group(1)}"
    match = re.match(r"continue onto (.+)$", normalized, flags=re.IGNORECASE)
    if match:
        return f"继续沿 {match.group(1)} 前进"
    return original


def nearest_route_vertex(fix: GpsFix, route: Route) -> tuple[int, float]:
    best_index = 0
    best_distance = float("inf")
    for index, (lon, lat) in enumerate(route.coordinates):
        distance = haversine_m(fix.lat, fix.lon, lat, lon)
        if distance < best_distance:
            best_index = index
            best_distance = distance
    return best_index, best_distance


def distance_to_target_m(fix: GpsFix, route: Route) -> float:
    return haversine_m(fix.lat, fix.lon, route.target.lat, route.target.lon)


def remaining_route_distance_m(nearest_index: int, route: Route) -> float:
    if not route.coordinates:
        return 0.0
    nearest_index = max(0, min(nearest_index, len(route.coordinates) - 1))
    remaining_m = 0.0
    prev_lon, prev_lat = route.coordinates[nearest_index]
    for lon, lat in route.coordinates[nearest_index + 1 :]:
        remaining_m += haversine_m(prev_lat, prev_lon, lat, lon)
        prev_lon, prev_lat = lon, lat
    return remaining_m


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def optional_number(value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return value


def maneuver_to_dict(maneuver: Maneuver | None) -> dict[str, Any] | None:
    if maneuver is None:
        return None
    return {
        "index": int(maneuver.index),
        "instruction": maneuver.instruction,
        "begin_shape_index": int(maneuver.begin_shape_index),
        "end_shape_index": int(maneuver.end_shape_index),
        "distance_km": float(maneuver.distance_km),
        "time_sec": float(maneuver.time_sec),
    }


def gps_fix_to_dict(fix: GpsFix | None) -> dict[str, Any] | None:
    if fix is None:
        return None
    return {
        "lat": float(fix.lat),
        "lon": float(fix.lon),
        "source": fix.source,
        "timestamp": float(fix.timestamp),
        "satellites": fix.satellites,
        "hdop": fix.hdop,
    }


def speak(text: str, tts_cmd: str | None = None) -> None:
    print(f"SPEAK: {text}", flush=True)
    if not tts_cmd:
        return
    subprocess.run([tts_cmd, text], check=False)


def parse_nmea_lat_lon(value: str, hemisphere: str) -> float | None:
    if not value or not hemisphere:
        return None
    try:
        raw = float(value)
    except ValueError:
        return None
    degrees = int(raw // 100)
    minutes = raw - degrees * 100
    result = degrees + minutes / 60.0
    if hemisphere in {"S", "W"}:
        result = -result
    return result


def valid_nmea_checksum(line: str) -> bool:
    line = line.strip()
    if not line.startswith("$") or "*" not in line:
        return False
    body, checksum_text = line[1:].split("*", 1)
    checksum = 0
    for char in body:
        checksum ^= ord(char)
    try:
        expected = int(checksum_text[:2], 16)
    except ValueError:
        return False
    return checksum == expected


def parse_nmea_line(line: str) -> GpsFix | None:
    line = line.strip()
    if not line.startswith("$"):
        return None
    if "*" in line and not valid_nmea_checksum(line):
        return None
    sentence = line[1:].split("*", 1)[0]
    fields = sentence.split(",")
    sentence_type = fields[0][-3:]
    if sentence_type == "RMC" and len(fields) >= 7:
        if fields[2] != "A":
            return None
        lat = parse_nmea_lat_lon(fields[3], fields[4])
        lon = parse_nmea_lat_lon(fields[5], fields[6])
        if lat is None or lon is None:
            return None
        return GpsFix(lat=lat, lon=lon, source=fields[0], timestamp=time.time())
    if sentence_type in {"GGA", "GNS"} and len(fields) >= 7:
        lat = parse_nmea_lat_lon(fields[2], fields[3])
        lon = parse_nmea_lat_lon(fields[4], fields[5])
        if lat is None or lon is None:
            return None
        fix_quality = fields[6]
        if not fix_quality or fix_quality in {"0", "N"}:
            return None
        satellites = None
        hdop = None
        try:
            satellites = int(fields[7]) if len(fields) > 7 and fields[7] else None
        except ValueError:
            satellites = None
        try:
            hdop = float(fields[8]) if len(fields) > 8 and fields[8] else None
        except ValueError:
            hdop = None
        return GpsFix(lat=lat, lon=lon, source=fields[0], timestamp=time.time(), satellites=satellites, hdop=hdop)
    return None


def read_fix_from_nmea_file(path: Path) -> GpsFix:
    for line in path.read_text(encoding="ascii", errors="ignore").splitlines():
        fix = parse_nmea_line(line)
        if fix:
            return fix
    raise NavigationError(f"NMEA 文件中没有有效定位：{path}")


def read_fix_from_serial(port: str, baudrate: int, timeout: float, min_satellites: int, max_hdop: float | None) -> GpsFix:
    try:
        import serial  # type: ignore[import-not-found]
    except ImportError as exc:
        raise NavigationError("读取串口 GPS 需要安装 pyserial：python3 -m pip install pyserial") from exc
    deadline = time.time() + timeout
    with serial.Serial(port=port, baudrate=baudrate, timeout=1) as ser:
        while time.time() < deadline:
            raw = ser.readline()
            if not raw:
                continue
            fix = parse_nmea_line(raw.decode("ascii", errors="ignore"))
            if not fix:
                continue
            if fix.satellites is not None and fix.satellites < min_satellites:
                continue
            if max_hdop is not None and fix.hdop is not None and fix.hdop > max_hdop:
                continue
            return fix
    raise NavigationError(f"在 {timeout:.0f} 秒内没有从 {port} 读取到有效 GPS 定位")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except NavigationError as exc:
        print(f"[navigation] failed: {exc}")
        raise SystemExit(2)
