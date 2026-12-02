"""Helpers for detecting whether configured CycloneDDS robot networking is online."""

import os
import re
import subprocess
import sys
from typing import List, Optional, Set, Tuple
import xml.etree.ElementTree as ET

_IPV4_RE = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})(?:/\d+)?\b")
_VALID_OPERSTATES = {"up", "unknown"}


def _resolve_cyclonedds_xml_path(uri: str) -> str:
    """Extract a local filesystem path from a CYCLONEDDS_URI value."""
    path = uri.strip()
    prefix = "file://"
    if path.startswith(prefix):
        offset = len(prefix)
        path = path[offset:]
    return path


def parse_cyclonedds_xml(uri: str) -> Tuple[List[str], List[str]]:
    """Return configured network interface names and discovery peer IPs from XML."""
    xml_path = _resolve_cyclonedds_xml_path(uri)
    if not xml_path or not os.path.isfile(xml_path):
        return [], []

    tree = ET.parse(xml_path)
    root = tree.getroot()
    interfaces: List[str] = []
    peers: List[str] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag == "NetworkInterface":
            name = elem.attrib.get("name", "").strip()
            if name and name not in interfaces:
                interfaces.append(name)
        elif tag == "Peer":
            address = elem.attrib.get("address", "").strip()
            if address and address not in peers:
                peers.append(address)
    return interfaces, peers


def get_interface_ipv4s(iface: str) -> Tuple[bool, List[str]]:
    """Check whether iface is operationally up and return its assigned IPv4 addresses."""
    operstate_path = os.path.join("/sys/class/net", iface, "operstate")
    try:
        with open(operstate_path, "r", encoding="utf-8") as handle:
            operstate = handle.read().strip().lower()
    except OSError:
        return False, []

    if operstate not in _VALID_OPERSTATES:
        return False, []

    res = subprocess.run(
        ["ip", "-br", "-4", "addr", "show", "dev", iface],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return False, []

    ipv4s = _IPV4_RE.findall(res.stdout)
    return bool(ipv4s), ipv4s


def _is_peer_reachable(peer_ip: str, timeout_sec: float = 0.5) -> bool:
    """Probe a single peer IP with a short ICMP echo request."""
    res = subprocess.run(
        ["ping", "-c", "1", "-W", str(timeout_sec), peer_ip],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return res.returncode == 0


def check_cyclonedds_online(
    uri: Optional[str] = None, ping_timeout_sec: float = 0.5
) -> Tuple[bool, str]:
    """Return (True, '') when CycloneDDS networking is available or unconfigured."""
    target_uri = os.environ.get("CYCLONEDDS_URI", "") if uri is None else uri
    if not target_uri or not target_uri.strip():
        return True, ""

    xml_path = _resolve_cyclonedds_xml_path(target_uri)
    if not os.path.isfile(xml_path):
        return False, f"CycloneDDS config '{xml_path}' not found"

    try:
        interfaces, peers = parse_cyclonedds_xml(target_uri)
    except ET.ParseError as exc:
        return False, f"invalid CycloneDDS config '{xml_path}': {exc}"

    local_ipv4s: Set[str] = {"127.0.0.1"}
    for iface in interfaces:
        up, ipv4s = get_interface_ipv4s(iface)
        if not up:
            return False, f"interface '{iface}' is down/unavailable"
        local_ipv4s.update(ipv4s)

    remote_peers = [peer for peer in peers if peer not in local_ipv4s]
    if remote_peers and not any(
        _is_peer_reachable(peer, timeout_sec=ping_timeout_sec)
        for peer in remote_peers
    ):
        return False, f"no configured robot peer reachable ({', '.join(remote_peers)})"

    return True, ""


def main() -> int:
    """Exit 0 when CycloneDDS is online/unconfigured, or 1 with reason when offline."""
    online, reason = check_cyclonedds_online()
    if online:
        return 0
    print(reason)
    return 1


if __name__ == "__main__":
    sys.exit(main())
