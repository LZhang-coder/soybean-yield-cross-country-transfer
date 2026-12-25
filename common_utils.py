# -*- coding: utf-8 -*-
from pathlib import Path
from datetime import datetime
import json, re, warnings
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
from pyproj import Transformer

DATE_PATTERNS = [
    re.compile(r"(?<!\d)(20\d{2})[-_]?([01]\d)[-_]?([0-3]\d)(?!\d)")
]

def parse_date_from_name(name: str):
    for pat in DATE_PATTERNS:
        m = pat.search(name)
        if m:
            try:
                return pd.Timestamp(
                    year=int(m.group(1)),
                    month=int(m.group(2)),
                    day=int(m.group(3))
                )
            except ValueError:
                pass
    return None

def parse_metadata_date(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    s = str(value).strip()
    for fmt in ("%d.%m.%Y", "%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d"):
        try:
            return pd.Timestamp(datetime.strptime(s, fmt))
        except ValueError:
            continue
    return pd.to_datetime(s, errors="coerce", dayfirst=True)

def load_metadata(field_dir: Path):
    files = sorted(field_dir.glob("metadata*.json"))
    if not files:
        files = sorted(field_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No metadata json: {field_dir}")
    with open(files[0], "r", encoding="utf-8") as f:
        return json.load(f)

def iter_field_dirs(raw_root: Path):
    for country_dir in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        for field_dir in sorted(p for p in country_dir.iterdir() if p.is_dir()):
            try:
                meta = load_metadata(field_dir)
            except Exception:
                continue
            yield country_dir.name, field_dir, meta

def find_single_tif(folder: Path, keywords=None):
    files = sorted(list(folder.glob("*.tif")) + list(folder.glob("*.tiff")))
    if keywords:
        ks = [k.lower() for k in keywords]
        hits = [p for p in files if any(k in p.name.lower() for k in ks)]
        if hits:
            return hits[0]
    if not files:
        raise FileNotFoundError(f"No tif in {folder}")
    if len(files) > 1 and not keywords:
        warnings.warn(
            f"Multiple tif files in {folder}; using {files[0].name}"
        )
    return files[0]

def find_yield_tif(field_dir: Path):
    folder = field_dir / "yield_masks"
    files = sorted(list(folder.glob("*.tif")) + list(folder.glob("*.tiff")))
    if not files:
        raise FileNotFoundError(f"No yield tif in {folder}")

    # 优先使用清洗后的最终 yield map，避免误选其它辅助 mask。
    preferred = [
        "mean_scaled_yield_masked_regional_statistical_outlier.tif",
        "mean_scaled_yield_masked_regional_statistical_outlier.tiff",
    ]
    by_name = {p.name.lower(): p for p in files}
    for name in preferred:
        if name.lower() in by_name:
            return by_name[name.lower()]

    # 如果名称不同，则优先包含 statistical_outlier / mean_scaled_yield 的文件。
    for key in ("statistical_outlier", "mean_scaled_yield", "yield_masked"):
        hits = [p for p in files if key in p.name.lower()]
        if len(hits) == 1:
            return hits[0]

    if len(files) > 1:
        warnings.warn(
            f"Multiple yield tif files in {folder}; cannot uniquely identify final "
            f"yield map, using {files[0].name}"
        )
    return files[0]

def _masked_to_float(arr):
    """
    关键修复：
    不能对 uint8/uint16 masked array 直接 filled(np.nan)。
    必须先转 float，再填 NaN。
    """
    if np.ma.isMaskedArray(arr):
        return arr.astype("float32").filled(np.nan)
    return np.asarray(arr, dtype="float32")

def valid_yield_pixels(yield_tif: Path):
    with rasterio.open(yield_tif) as src:
        arr = _masked_to_float(src.read(1, masked=True))
        dmask = src.dataset_mask() > 0
        vals = np.asarray(arr, dtype="float32")
        valid = dmask & np.isfinite(vals)
        if src.nodata is not None and np.isfinite(src.nodata):
            valid &= vals != float(src.nodata)
        rows, cols = np.where(valid)
        y = vals[rows, cols]
        profile = src.profile.copy()
        transform = src.transform
        crs = src.crs
    return (
        rows.astype(np.int32),
        cols.astype(np.int32),
        y.astype(np.float32),
        profile,
        transform,
        crs,
    )

def xy_lonlat(rows, cols, transform, crs):
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")
    xs = np.asarray(xs, dtype="float64")
    ys = np.asarray(ys, dtype="float64")
    if crs is None:
        return xs, ys, np.full_like(xs, np.nan), np.full_like(ys, np.nan)
    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(xs, ys)
    return xs, ys, np.asarray(lon), np.asarray(lat)

def grids_match(src, dst_profile):
    return (
        src.crs == dst_profile.get("crs")
        and src.width == dst_profile["width"]
        and src.height == dst_profile["height"]
        and np.allclose(
            tuple(src.transform),
            tuple(dst_profile["transform"]),
            atol=1e-9
        )
    )

def read_band_to_grid(
    tif: Path,
    band: int,
    dst_profile: dict,
    resampling=Resampling.bilinear,
    apply_scale_offset=True
):
    with rasterio.open(tif) as src:
        # 关键修复：先 float，再 filled(np.nan)
        src_arr = _masked_to_float(src.read(band, masked=True))

        if apply_scale_offset:
            scale = 1.0
            offset = 0.0
            try:
                if (
                    src.scales
                    and len(src.scales) >= band
                    and src.scales[band - 1] not in (None, 0)
                ):
                    scale = float(src.scales[band - 1])
                if (
                    src.offsets
                    and len(src.offsets) >= band
                    and src.offsets[band - 1] is not None
                ):
                    offset = float(src.offsets[band - 1])
            except Exception:
                pass
            src_arr = src_arr * scale + offset

        if grids_match(src, dst_profile):
            return src_arr.astype("float32", copy=False)

        dst = np.full(
            (dst_profile["height"], dst_profile["width"]),
            np.nan,
            dtype="float32"
        )

        reproject(
            source=src_arr,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=dst_profile["transform"],
            dst_crs=dst_profile["crs"],
            dst_nodata=np.nan,
            resampling=resampling,
        )
        return dst

def build_dst_profile(yield_tif: Path):
    with rasterio.open(yield_tif) as src:
        p = src.profile.copy()
        p.update(dtype="float32", count=1, nodata=np.nan)
        p["transform"] = src.transform
        p["crs"] = src.crs
    return p

def safe_divide(a, b):
    a = np.asarray(a, dtype="float32")
    b = np.asarray(b, dtype="float32")
    out = np.full_like(a, np.nan, dtype="float32")
    mask = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > 1e-8)
    out[mask] = a[mask] / b[mask]
    return out

def save_feature_names(path: Path, names):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(list(names), f, ensure_ascii=False, indent=2)

def write_flat_csv_gz(
    npy_path: Path,
    sample_index_path: Path,
    flat_feature_names,
    out_path: Path,
    preview_path=None,
    chunk_rows=20000
):
    X = np.load(npy_path, mmap_mode="r")
    idx = pd.read_parquet(sample_index_path)
    if len(idx) != X.shape[0]:
        raise ValueError(
            f"Sample count mismatch: index={len(idx)} vs array={X.shape[0]}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    first = True
    preview_parts = []
    preview_n = 0

    for s in range(0, X.shape[0], chunk_rows):
        e = min(s + chunk_rows, X.shape[0])
        arr = np.asarray(X[s:e]).reshape(e - s, -1)
        df = pd.DataFrame(arr, columns=flat_feature_names)
        df.insert(0, "sample_id", idx.iloc[s:e]["sample_id"].to_numpy())
        df.to_csv(
            out_path,
            mode="wt" if first else "at",
            header=first,
            index=False,
            compression="gzip"
        )
        first = False

        if preview_path is not None and preview_n < 1000:
            take = min(1000 - preview_n, len(df))
            preview_parts.append(df.head(take))
            preview_n += take

    if preview_path is not None and preview_parts:
        pd.concat(preview_parts, ignore_index=True).to_csv(
            preview_path, index=False
        )

def locate_field_dir(raw_root: Path, country: str, field_id: str):
    p = raw_root / country / field_id
    if p.exists():
        return p
    hits = list((raw_root / country).glob(f"*{field_id}*"))
    if len(hits) == 1:
        return hits[0]
    raise FileNotFoundError(f"Cannot locate field folder: {country}/{field_id}")

