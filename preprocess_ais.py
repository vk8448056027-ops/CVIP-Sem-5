"""Preprocess AIS position reports and build vessel trajectory products."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


DEFAULT_INPUT = Path(r"C:\Users\Aman\Downloads\ais-2023-02-02.csv")
EARTH_RADIUS_KM = 6371.0088
AIS_MAX_SOG_KNOTS = 102.2
AIS_MAX_COG_DEGREES = 359.9
AIS_MAX_HEADING_DEGREES = 359

ALIASES = {
    "mmsi": {"mmsi"},
    "base_datetime": {"basedatetime", "base_date_time", "timestamp", "datetime"},
    "lat": {"lat", "latitude"},
    "lon": {"lon", "lng", "long", "longitude"},
    "sog": {"sog", "speedoverground"},
    "cog": {"cog", "courseoverground"},
    "heading": {"heading"},
    "vessel_name": {"vesselname", "vessel_name", "shipname"},
    "imo": {"imo", "imonumber"},
}
REQUIRED_FIELDS = ("mmsi", "base_datetime", "lat", "lon")
NUMERIC_FIELDS = (
    "lat",
    "lon",
    "sog",
    "cog",
    "heading",
    "vessel_type",
    "status",
    "length",
    "width",
    "draft",
    "cargo",
)


def _column_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize source headers while retaining unrecognized vessel fields."""
    df = df.copy()
    normalized_aliases = {
        canonical: {_column_key(alias) for alias in aliases}
        for canonical, aliases in ALIASES.items()
    }
    rename: dict[object, str] = {}
    seen: set[str] = set()
    for column in df.columns:
        key = _column_key(column)
        canonical = next(
            (name for name, aliases in normalized_aliases.items() if key in aliases),
            re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_"),
        )
        if canonical in seen:
            raise ValueError(f"Multiple source columns map to {canonical!r}.")
        seen.add(canonical)
        rename[column] = canonical
    df = df.rename(columns=rename)
    missing = [field for field in REQUIRED_FIELDS if field not in df.columns]
    if missing:
        raise ValueError(
            "The AIS file is missing required fields after header normalization: "
            + ", ".join(missing)
            + f". Found columns: {list(df.columns)}"
        )
    return df


def haversine_km(
    lat1: Iterable[float] | float,
    lon1: Iterable[float] | float,
    lat2: Iterable[float] | float,
    lon2: Iterable[float] | float,
) -> np.ndarray:
    """Return great-circle distance in kilometers using the Haversine formula."""
    coordinates = np.broadcast_arrays(
        np.asarray(lat1, dtype=float),
        np.asarray(lon1, dtype=float),
        np.asarray(lat2, dtype=float),
        np.asarray(lon2, dtype=float),
    )
    lat1_rad, lon1_rad, lat2_rad, lon2_rad = np.radians(coordinates)
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def inspect_dataset(input_path: str | Path) -> dict[str, Any]:
    """Inspect a CSV without changing it and return schema and quality facts."""
    raw = pd.read_csv(input_path)
    preview = raw.head(10)
    try:
        normalized = _standardize_columns(raw)
        timestamp_samples = normalized["base_datetime"].head(5).tolist()
    except ValueError:
        timestamp_samples = []
    return {
        "format": Path(input_path).suffix.lower().lstrip("."),
        "dimensions": raw.shape,
        "columns": raw.columns.tolist(),
        "first_10_rows": preview,
        "data_types": raw.dtypes.astype(str).to_dict(),
        "missing_values": raw.isna().sum().to_dict(),
        "duplicate_rows": int(raw.duplicated().sum()),
        "timestamp_samples": timestamp_samples,
    }


def preprocess_ais(
    input_path: str | Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean AIS records, retaining missing observations and questionable jumps."""
    raw = pd.read_csv(input_path)
    report: dict[str, Any] = {
        "input_file": str(input_path),
        "input_format": Path(input_path).suffix.lower().lstrip("."),
        "rows_loaded": int(len(raw)),
        "source_dimensions": tuple(raw.shape),
        "source_columns": raw.columns.tolist(),
        "source_first_10_rows": raw.head(10).to_dict(orient="records"),
        "source_dtypes": raw.dtypes.astype(str).to_dict(),
        "source_missing_values": raw.isna().sum().astype(int).to_dict(),
        "duplicate_rows": int(raw.duplicated().sum()),
        "timestamp_samples": raw["base_date_time"].head(5).tolist()
        if "base_date_time" in raw.columns
        else [],
        "timestamp_format_observed": "%d-%m-%Y %H:%M (inferred from source samples)",
    }
    df = _standardize_columns(raw)
    df = df.drop_duplicates().copy()
    report["duplicate_rows_removed"] = report["duplicate_rows"]

    original_rows = len(raw)
    df["mmsi"] = df["mmsi"].astype("string").str.strip()
    valid_mmsi = df["mmsi"].str.fullmatch(r"\d{9}", na=False) & df[
        "mmsi"
    ].ne("000000000")
    report["invalid_mmsi_rows_removed"] = int((~valid_mmsi).sum())
    df = df.loc[valid_mmsi].copy()

    df["base_datetime"] = pd.to_datetime(
        df["base_datetime"], dayfirst=True, errors="coerce"
    )
    invalid_timestamps = df["base_datetime"].isna()
    report["invalid_timestamp_rows_removed"] = int(invalid_timestamps.sum())
    df = df.loc[~invalid_timestamps].copy()

    for column in NUMERIC_FIELDS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    invalid_lat = ~df["lat"].between(-90, 90)
    invalid_lon = ~df["lon"].between(-180, 180)
    report["invalid_latitude_rows_removed"] = int(invalid_lat.sum())
    report["invalid_longitude_rows_removed"] = int(invalid_lon.sum())
    df = df.loc[~(invalid_lat | invalid_lon)].copy()

    # AIS values outside their defined ranges are marked missing, not row-dropped.
    invalid_sog = df["sog"].notna() & ~df["sog"].between(0, AIS_MAX_SOG_KNOTS)
    invalid_cog = df["cog"].notna() & ~df["cog"].between(0, AIS_MAX_COG_DEGREES)
    invalid_heading = df["heading"].notna() & ~df["heading"].between(
        0, AIS_MAX_HEADING_DEGREES
    )
    report["invalid_sog_values_set_missing"] = int(invalid_sog.sum())
    report["invalid_cog_values_set_missing"] = int(invalid_cog.sum())
    report["invalid_heading_values_set_missing"] = int(invalid_heading.sum())
    df.loc[invalid_sog, "sog"] = np.nan
    df.loc[invalid_cog, "cog"] = np.nan
    df.loc[invalid_heading, "heading"] = np.nan

    missing_flag_columns = []
    for column in NUMERIC_FIELDS:
        if column in df.columns:
            flag = f"{column}_was_missing"
            df[flag] = df[column].isna().astype("int8")
            missing_flag_columns.append(flag)

    for column in ("vessel_name", "imo", "call_sign", "transceiver"):
        if column in df.columns:
            df[column] = df[column].astype("string").str.strip()
            df[column] = df[column].replace("", pd.NA)

    df = df.sort_values(["mmsi", "base_datetime"], kind="stable").reset_index(
        drop=True
    )
    grouped = df.groupby("mmsi", sort=False)
    df["time_diff_seconds"] = grouped["base_datetime"].diff().dt.total_seconds()
    df["time_gap"] = df["time_diff_seconds"].gt(3600).fillna(False)

    previous_lat = grouped["lat"].shift()
    previous_lon = grouped["lon"].shift()
    df["distance_from_previous_km"] = haversine_km(
        previous_lat, previous_lon, df["lat"], df["lon"]
    )
    df.loc[df["time_diff_seconds"].isna(), "distance_from_previous_km"] = np.nan
    elapsed_hours = df["time_diff_seconds"] / 3600
    df["implied_speed_knots"] = (
        df["distance_from_previous_km"] / 1.852 / elapsed_hours
    )
    df["abnormal_jump"] = (
        df["implied_speed_knots"].gt(AIS_MAX_SOG_KNOTS)
        & elapsed_hours.gt(0)
    ).fillna(False)
    df["hour"] = df["base_datetime"].dt.hour.astype("int8")
    df["day_of_week"] = df["base_datetime"].dt.dayofweek.astype("int8")

    if "cog" in df.columns:
        cog_rad = np.deg2rad(df["cog"])
        df["cog_sin"] = np.sin(cog_rad).round(6)
        df["cog_cos"] = np.cos(cog_rad).round(6)
    if "heading" in df.columns:
        heading_rad = np.deg2rad(df["heading"])
        df["heading_sin"] = np.sin(heading_rad).round(6)
        df["heading_cos"] = np.cos(heading_rad).round(6)

    report.update(
        {
            "rows_after_cleaning": int(len(df)),
            "rows_removed_total": int(original_rows - len(df)),
            "vessel_count": int(df["mmsi"].nunique()),
            "time_start": str(df["base_datetime"].min()),
            "time_end": str(df["base_datetime"].max()),
            "cleaned_missing_values": df.isna().sum().astype(int).to_dict(),
            "valid_rows_with_missing_attributes": int(
                df[missing_flag_columns].any(axis=1).sum()
            ),
            "time_gaps_over_1_hour": int(df["time_gap"].sum()),
            "abnormal_jumps_over_102_2_knots": int(df["abnormal_jump"].sum()),
            "sog_over_50_knots_review": int(df["sog"].gt(50).sum()),
            "maximum_observed_sog_knots": (
                float(df["sog"].max()) if df["sog"].notna().any() else None
            ),
            "valid_sog_range_knots": [0, AIS_MAX_SOG_KNOTS],
            "valid_cog_range_degrees": [0, AIS_MAX_COG_DEGREES],
            "valid_heading_range_degrees": [0, AIS_MAX_HEADING_DEGREES],
            "attribution_note": (
                "Filtered vessels are candidates for further analysis only; "
                "proximity does not establish responsibility."
            ),
        }
    )
    report["rows_loaded"] = int(len(raw))
    return df, report


def filter_vessels_near_spill(
    trajectories: pd.DataFrame,
    spill_latitude: float,
    spill_longitude: float,
    spill_timestamp: str | pd.Timestamp,
    radius_km: float = 25.0,
    time_window_hours: float = 24.0,
    source_region: Iterable[tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Select AIS positions near a spill/source region during a configurable window.

    ``source_region`` is an optional iterable of (latitude, longitude) points;
    any point inside ``radius_km`` of at least one source point is retained.
    The spill center is always included as a reference point.
    """
    if radius_km <= 0 or time_window_hours < 0:
        raise ValueError("radius_km must be positive and time_window_hours nonnegative.")
    if not -90 <= spill_latitude <= 90 or not -180 <= spill_longitude <= 180:
        raise ValueError("Spill coordinates are outside valid latitude/longitude ranges.")

    center_time = pd.to_datetime(spill_timestamp, errors="raise")
    start_time = center_time - pd.Timedelta(hours=time_window_hours)
    end_time = center_time + pd.Timedelta(hours=time_window_hours)
    points = [(spill_latitude, spill_longitude)]
    if source_region is not None:
        points.extend((float(lat), float(lon)) for lat, lon in source_region)
    for lat, lon in points:
        if not -90 <= lat <= 90 or not -180 <= lon <= 180:
            raise ValueError(f"Source-region coordinate is invalid: {(lat, lon)}")

    window = trajectories.loc[
        trajectories["base_datetime"].between(start_time, end_time)
    ].copy()
    within_radius = np.zeros(len(window), dtype=bool)
    for lat, lon in points:
        within_radius |= haversine_km(
            window["lat"].to_numpy(),
            window["lon"].to_numpy(),
            lat,
            lon,
        ) <= radius_km
    candidates = window.loc[within_radius].copy()
    candidates["distance_to_spill_km"] = haversine_km(
        candidates["lat"].to_numpy(),
        candidates["lon"].to_numpy(),
        spill_latitude,
        spill_longitude,
    )
    return candidates.sort_values(["mmsi", "base_datetime"], kind="stable")


def _write_geojson(df: pd.DataFrame, output_path: Path) -> int:
    features_written = 0
    with output_path.open("w", encoding="utf-8") as file:
        file.write('{"type":"FeatureCollection","features":[')
        first = True
        for mmsi, vessel in df.groupby("mmsi", sort=False):
            coordinates = vessel[["lon", "lat"]].drop_duplicates().values.tolist()
            if len(coordinates) < 2:
                continue
            feature = {
                "type": "Feature",
                "properties": {"mmsi": str(mmsi)},
                "geometry": {"type": "LineString", "coordinates": coordinates},
            }
            if not first:
                file.write(",")
            json.dump(feature, file, separators=(",", ":"))
            first = False
            features_written += 1
        file.write("]}")
    return features_written


def _save_visualizations(
    df: pd.DataFrame,
    output_dir: Path,
    spill: tuple[float, float, pd.Timestamp] | None = None,
    trajectory_mmsi: str | None = None,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    created: list[str] = []
    points = df if len(df) <= 150_000 else df.sample(150_000, random_state=7)

    fig, axis = plt.subplots(figsize=(11, 7))
    scatter = axis.scatter(
        points["lon"], points["lat"], c=points["sog"], s=2, alpha=0.45,
        cmap="viridis",
    )
    axis.set(title="AIS vessel locations", xlabel="Longitude", ylabel="Latitude")
    fig.colorbar(scatter, ax=axis, label="SOG (knots)")
    fig.tight_layout()
    name = "ais_vessel_locations.png"
    fig.savefig(output_dir / name, dpi=160)
    plt.close(fig)
    created.append(name)

    counts = df.groupby("mmsi").size().nlargest(20).sort_values()
    fig, axis = plt.subplots(figsize=(10, 7))
    counts.plot(kind="barh", ax=axis)
    axis.set(title="AIS records per MMSI (top 20)", xlabel="Record count")
    fig.tight_layout()
    name = "records_per_mmsi.png"
    fig.savefig(output_dir / name, dpi=160)
    plt.close(fig)
    created.append(name)

    fig, axis = plt.subplots(figsize=(9, 5))
    df["sog"].dropna().clip(upper=50).plot.hist(
        bins=50, ax=axis, edgecolor="white"
    )
    axis.set(title="Speed over ground distribution (display capped at 50 knots)",
             xlabel="SOG (knots)", ylabel="AIS record count")
    fig.tight_layout()
    name = "speed_distribution.png"
    fig.savefig(output_dir / name, dpi=160)
    plt.close(fig)
    created.append(name)

    timeline = df.set_index("base_datetime").resample("10min").size()
    fig, axis = plt.subplots(figsize=(12, 5))
    timeline.plot(ax=axis)
    axis.set(title="AIS message volume over time",
             xlabel="Timestamp", ylabel="Records per 10 minutes")
    fig.tight_layout()
    name = "ais_records_over_time.png"
    fig.savefig(output_dir / name, dpi=160)
    plt.close(fig)
    created.append(name)

    if trajectory_mmsi is None:
        trajectory_mmsi = str(df["mmsi"].value_counts().index[0])
    vessel = df.loc[df["mmsi"].astype(str).eq(str(trajectory_mmsi))]
    if not vessel.empty:
        fig, axis = plt.subplots(figsize=(9, 7))
        axis.plot(vessel["lon"], vessel["lat"], linewidth=0.8, alpha=0.8)
        axis.scatter(vessel["lon"], vessel["lat"], s=8)
        axis.set(
            title=f"Vessel trajectory: MMSI {trajectory_mmsi}",
            xlabel="Longitude",
            ylabel="Latitude",
        )
        fig.tight_layout()
        name = "individual_vessel_trajectory.png"
        fig.savefig(output_dir / name, dpi=160)
        plt.close(fig)
        created.append(name)

    if spill is not None:
        spill_lat, spill_lon, spill_time = spill
        fig, axis = plt.subplots(figsize=(9, 7))
        nearby = filter_vessels_near_spill(
            df, spill_lat, spill_lon, spill_time
        )
        if not nearby.empty:
            for _, group in nearby.groupby("mmsi", sort=False):
                axis.plot(group["lon"], group["lat"], linewidth=0.8, alpha=0.65)
        axis.scatter([spill_lon], [spill_lat], marker="*", s=180, color="red",
                     label="Spill location")
        axis.set(title="Vessel movement near spill location",
                 xlabel="Longitude", ylabel="Latitude")
        axis.legend()
        fig.tight_layout()
        name = "vessels_around_spill.png"
        fig.savefig(output_dir / name, dpi=160)
        plt.close(fig)
        created.append(name)

    try:
        import folium
    except ImportError:
        return created

    center = [float(points["lat"].median()), float(points["lon"].median())]
    location_map = folium.Map(location=center, zoom_start=5)
    map_points = points if len(points) <= 20_000 else points.sample(
        20_000, random_state=11
    )
    for row in map_points.itertuples():
        folium.CircleMarker(
            location=[row.lat, row.lon], radius=2, weight=0,
            fill=True, fill_opacity=0.6,
        ).add_to(location_map)
    name = "ais_vessel_locations.html"
    location_map.save(output_dir / name)
    created.append(name)

    if not vessel.empty:
        trajectory_map = folium.Map(
            location=[float(vessel["lat"].mean()), float(vessel["lon"].mean())],
            zoom_start=7,
        )
        folium.PolyLine(vessel[["lat", "lon"]].values.tolist()).add_to(
            trajectory_map
        )
        name = "individual_vessel_trajectory.html"
        trajectory_map.save(output_dir / name)
        created.append(name)
    return created


def run_preprocessing(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    spill_latitude: float | None = None,
    spill_longitude: float | None = None,
    spill_timestamp: str | None = None,
    radius_km: float = 25.0,
    time_window_hours: float = 24.0,
    source_region: Iterable[tuple[float, float]] | None = None,
    trajectory_mmsi: str | None = None,
) -> dict[str, Any]:
    """Create all AIS products; spill candidates are empty until spill inputs exist."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    df, report = preprocess_ais(input_path)
    df.to_csv(output / "cleaned_ais.csv", index=False)
    df.to_csv(output / "vessel_trajectories.csv", index=False)
    has_spill = all(
        value is not None
        for value in (spill_latitude, spill_longitude, spill_timestamp)
    )
    if any(
        value is not None
        for value in (spill_latitude, spill_longitude, spill_timestamp)
    ) and not has_spill:
        raise ValueError(
            "Provide spill latitude, longitude, and timestamp together."
        )
    if has_spill:
        candidates = filter_vessels_near_spill(
            df,
            float(spill_latitude),
            float(spill_longitude),
            str(spill_timestamp),
            radius_km=radius_km,
            time_window_hours=time_window_hours,
            source_region=source_region,
        )
        report["spill_filter"] = {
            "spill_latitude": spill_latitude,
            "spill_longitude": spill_longitude,
            "spill_timestamp": spill_timestamp,
            "radius_km": radius_km,
            "time_window_hours": time_window_hours,
            "candidate_rows": int(len(candidates)),
            "candidate_vessels": int(candidates["mmsi"].nunique()),
        }
    else:
        candidates = df.iloc[0:0].copy()
        report["spill_filter"] = (
            "Not run: supply spill latitude, longitude, and timestamp "
            "to enable candidate filtering."
        )
    candidates.to_csv(output / "filtered_vessels.csv", index=False)
    report["geojson_trajectory_features"] = _write_geojson(
        df, output / "vessel_trajectories.geojson"
    )
    report["visualizations"] = _save_visualizations(
        df,
        output,
        spill=(float(spill_latitude), float(spill_longitude),
               pd.to_datetime(spill_timestamp))
        if has_spill
        else None,
        trajectory_mmsi=trajectory_mmsi,
    )
    try:
        import folium  # noqa: F401
        report["folium_available"] = True
    except ImportError:
        report["folium_available"] = False
        report["visualization_note"] = (
            "Folium is not installed; static PNG visualizations were generated. "
            "Install folium to also generate interactive HTML maps."
        )

    lines = []
    for key, value in report.items():
        if isinstance(value, dict):
            lines.append(f"{key}:")
            lines.extend(f"  {subkey}: {subvalue}" for subkey, subvalue in value.items())
        else:
            lines.append(f"{key}: {value}")
    (output / "ais_preprocessing_report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return report


def _parse_source_region(value: str | None) -> list[tuple[float, float]] | None:
    if value is None:
        return None
    try:
        coordinates = json.loads(value)
        return [(float(lat), float(lon)) for lat, lon in coordinates]
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise argparse.ArgumentTypeError(
            "Source region must be JSON like [[latitude, longitude], ...]."
        ) from error


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "ais_output"
    )
    parser.add_argument("--spill-lat", type=float)
    parser.add_argument("--spill-lon", type=float)
    parser.add_argument("--spill-time")
    parser.add_argument("--radius-km", type=float, default=25.0)
    parser.add_argument("--time-window-hours", type=float, default=24.0)
    parser.add_argument("--source-region", type=_parse_source_region)
    parser.add_argument("--trajectory-mmsi")
    args = parser.parse_args(argv)
    summary = run_preprocessing(
        args.input,
        args.output_dir,
        spill_latitude=args.spill_lat,
        spill_longitude=args.spill_lon,
        spill_timestamp=args.spill_time,
        radius_km=args.radius_km,
        time_window_hours=args.time_window_hours,
        source_region=args.source_region,
        trajectory_mmsi=args.trajectory_mmsi,
    )
    print(f"Processed {summary['rows_after_cleaning']:,} AIS rows.")
    print(f"Outputs: {args.output_dir.resolve()}")
    if not summary["folium_available"]:
        print(summary["visualization_note"], file=sys.stderr)


if __name__ == "__main__":
    main()
