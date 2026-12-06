"""Read and update pool_snow_ice ACAP parameters on an AXIS P3278-LV via VAPIX."""

from __future__ import annotations

import argparse
import urllib.parse
import urllib.request

APP_NAME = "pool_snow_ice"

PARAM_NAMES: tuple[str, ...] = (
    "RoiX",
    "RoiY",
    "RoiW",
    "RoiH",
    "GridSize",
    "ConfidenceThreshold",
    "MinCoveragePercent",
    "AlertConfirmFrames",
    "ClearConfirmFrames",
    "InferenceIntervalMs",
)


def build_digest_opener(
    host: str,
    user: str,
    password: str,
    scheme: str = "http",
) -> urllib.request.OpenerDirector:
    mgr = urllib.request.HTTPPasswordMgrWithDefaultRealm()
    mgr.add_password(None, f"{scheme}://{host}/", user, password)
    handler = urllib.request.HTTPDigestAuthHandler(mgr)
    return urllib.request.build_opener(handler)


def build_param_update_query(updates: dict[str, int]) -> dict[str, str]:
    params: dict[str, str] = {"action": "update"}
    for key, val in updates.items():
        if key not in PARAM_NAMES:
            raise ValueError(f"Unknown parameter {key!r}; valid names: {', '.join(PARAM_NAMES)}")
        params[f"root.{APP_NAME}.{key}"] = str(int(val))
    return params


def vapix_param_request(
    opener: urllib.request.OpenerDirector,
    host: str,
    query: dict[str, str],
    scheme: str = "http",
) -> str:
    url = f"{scheme}://{host}/axis-cgi/param.cgi?{urllib.parse.urlencode(query)}"
    with opener.open(url, timeout=15) as resp:
        return resp.read().decode("utf-8", errors="replace")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read or update pool_snow_ice AXParameters on an AXIS P3278-LV camera."
    )
    parser.add_argument("--host", required=True, help="Camera IP or hostname")
    parser.add_argument("--scheme", choices=["http", "https"], default="http")
    parser.add_argument("--user", default="root")
    parser.add_argument("--password", required=True)
    parser.add_argument("--get", action="store_true", help="Print current parameters")
    parser.add_argument("--roi-x", type=int, default=None)
    parser.add_argument("--roi-y", type=int, default=None)
    parser.add_argument("--roi-w", type=int, default=None)
    parser.add_argument("--roi-h", type=int, default=None)
    parser.add_argument("--grid-size", type=int, default=None)
    parser.add_argument("--conf-threshold", type=int, default=None)
    parser.add_argument("--min-coverage", type=int, default=None)
    parser.add_argument("--alert-frames", type=int, default=None)
    parser.add_argument("--clear-frames", type=int, default=None)
    parser.add_argument("--interval-ms", type=int, default=None)
    args = parser.parse_args()

    flag_map = {
        "RoiX": args.roi_x,
        "RoiY": args.roi_y,
        "RoiW": args.roi_w,
        "RoiH": args.roi_h,
        "GridSize": args.grid_size,
        "ConfidenceThreshold": args.conf_threshold,
        "MinCoveragePercent": args.min_coverage,
        "AlertConfirmFrames": args.alert_frames,
        "ClearConfirmFrames": args.clear_frames,
        "InferenceIntervalMs": args.interval_ms,
    }
    updates = {k: v for k, v in flag_map.items() if v is not None}

    opener = build_digest_opener(args.host, args.user, args.password, scheme=args.scheme)
    if updates:
        resp = vapix_param_request(
            opener, args.host, build_param_update_query(updates), scheme=args.scheme
        )
        print(resp.strip())

    if args.get or not updates:
        resp = vapix_param_request(
            opener,
            args.host,
            {"action": "list", "group": f"root.{APP_NAME}"},
            scheme=args.scheme,
        )
        print(resp.strip())


if __name__ == "__main__":
    main()
