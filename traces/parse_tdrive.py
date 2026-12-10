"""Reader for Beijing T-Drive files."""
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path


def parse_tdrive(path: Path) -> list[tuple[int, float, float]]:
    """Read one taxi file as chronological (Unix seconds, latitude, longitude)."""
    points = []
    beijing = timezone(timedelta(hours=8))
    with path.open(encoding="utf-8", newline="") as stream:
        for number, row in enumerate(csv.reader(stream), 1):
            if not row:
                continue
            try:
                cab, timestamp, longitude, latitude = row
                if cab != path.stem:
                    raise ValueError("taxi ID differs from file name")
                time = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S").replace(tzinfo=beijing)
                points.append((int(time.timestamp()), float(latitude), float(longitude)))
            except ValueError as error:
                raise ValueError(f"{path}:{number}: invalid T-Drive record") from error
    return sorted(points, key=lambda point: point[0])
