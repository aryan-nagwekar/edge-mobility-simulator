"""Reader for San Francisco Cabspotting files."""
from pathlib import Path


def parse_sf(path: Path) -> list[tuple[int, float, float]]:
    """Read one cab file as chronological (Unix seconds, latitude, longitude)."""
    points = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                latitude, longitude, occupancy, timestamp = line.split()
                if int(occupancy) not in (0, 1):
                    raise ValueError("occupancy must be 0 or 1")
                points.append((int(timestamp), float(latitude), float(longitude)))
            except ValueError as error:
                raise ValueError(f"{path}:{number}: invalid Cabspotting record") from error
    return sorted(points, key=lambda point: point[0])
