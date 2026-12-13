"""Resumable country-selective downloader for the official RDD2022 Figshare archive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
import zipfile
import zlib

FIGSHARE_ARTICLE_URL = "https://api.figshare.com/v2/articles/21431547"
FIGSHARE_ARCHIVE_URL = "https://ndownloader.figshare.com/files/38030910"
FIGSHARE_ARCHIVE_SIZE_FALLBACK = 13_264_172_619
DEFAULT_COUNTRIES = ["Czech", "China_MotorBike", "India"]
ALL_COUNTRIES = [
    "China_Drone",
    "China_MotorBike",
    "Czech",
    "India",
    "Japan",
    "Norway",
    "United_States",
]
CHUNK_SIZE = 16 * 1024 * 1024  # 16 MB per Range request (each completes well within 10s R2 URL TTL)


def fetch_range(url: str, start: int, end: int, retries: int = 5) -> bytes:
    """Fetch a byte range via curl.exe following fresh Figshare->R2 redirects."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            proc = subprocess.run(
                [
                    "curl.exe",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--retry-delay",
                    "2",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    "120",
                    "--range",
                    f"{start}-{end}",
                    url,
                ],
                capture_output=True,
                check=True,
            )
            expected = end - start + 1
            if len(proc.stdout) != expected:
                raise RuntimeError(
                    f"Range {start}-{end} returned {len(proc.stdout)} bytes, expected {expected}"
                )
            return proc.stdout
        except Exception as exc:
            last_err = exc
            time.sleep(min(2**attempt, 16))
    raise RuntimeError(f"Failed range {start}-{end} after {retries} attempts: {last_err}")


def fetch_article_metadata() -> dict:
    """Query Figshare API v2 for dataset metadata and supplementary files."""
    req = urllib.request.Request(FIGSHARE_ARTICLE_URL, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.load(resp)


def download_supplementary_files(meta: dict, dest_dir: Path) -> None:
    """Download small supplementary metadata files from Figshare."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for item in meta.get("files", []):
        name = item["name"]
        if name.endswith(".zip") or name.startswith("File_List"):
            continue
        target = dest_dir / name
        if target.exists() and target.stat().st_size == item.get("size", -1):
            continue
        subprocess.run(
            ["curl.exe", "-fsSL", "-o", str(target), item["download_url"]],
            check=True,
        )


def parse_zip64_extra(extra: bytes, uncomp_size: int, comp_size: int, local_offset: int) -> tuple[int, int, int]:
    """Decode ZIP64 extended information extra field if 32-bit fields overflow."""
    pos = 0
    while pos + 4 <= len(extra):
        header_id, data_size = struct.unpack("<HH", extra[pos : pos + 4])
        payload = extra[pos + 4 : pos + 4 + data_size]
        if header_id == 0x0001:
            idx = 0
            if uncomp_size == 0xFFFFFFFF:
                uncomp_size = struct.unpack("<Q", payload[idx : idx + 8])[0]
                idx += 8
            if comp_size == 0xFFFFFFFF:
                comp_size = struct.unpack("<Q", payload[idx : idx + 8])[0]
                idx += 8
            if local_offset == 0xFFFFFFFF:
                local_offset = struct.unpack("<Q", payload[idx : idx + 8])[0]
                idx += 8
            return uncomp_size, comp_size, local_offset
        pos += 4 + data_size
    return uncomp_size, comp_size, local_offset


def inspect_remote_zip_entries(url: str, total_size: int) -> dict[str, dict]:
    """Read ZIP64 Central Directory from the remote archive without downloading it whole."""
    tail_len = min(65536, total_size)
    tail = fetch_range(url, total_size - tail_len, total_size - 1)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos == -1:
        raise RuntimeError("Could not locate ZIP End of Central Directory.")

    cd_size, cd_offset = struct.unpack("<II", tail[eocd_pos + 12 : eocd_pos + 20])
    if cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
        z64_loc = tail.rfind(b"PK\x06\x07")
        if z64_loc == -1:
            raise RuntimeError("ZIP64 indicator set, but ZIP64 EOCD Locator missing.")
        z64_eocd_offset = struct.unpack("<Q", tail[z64_loc + 8 : z64_loc + 16])[0]
        z64_eocd = fetch_range(url, z64_eocd_offset, z64_eocd_offset + 55)
        if z64_eocd[:4] != b"PK\x06\x06":
            raise RuntimeError("Invalid ZIP64 EOCD signature.")
        cd_size, cd_offset = struct.unpack("<QQ", z64_eocd[40:56])

    cd_bytes = fetch_range(url, cd_offset, cd_offset + cd_size - 1)
    entries: dict[str, dict] = {}
    pos = 0
    while pos < len(cd_bytes):
        if cd_bytes[pos : pos + 4] != b"PK\x01\x02":
            break
        (
            comp_method,
            _mtime,
            _mdate,
            crc32_val,
            comp_size,
            uncomp_size,
            name_len,
            extra_len,
            comm_len,
            _disk_no,
            _int_attr,
            _ext_attr,
            local_offset,
        ) = struct.unpack("<HHHIIIHHHHHII", cd_bytes[pos + 10 : pos + 46])
        name = cd_bytes[pos + 46 : pos + 46 + name_len].decode("utf-8")
        extra = cd_bytes[pos + 46 + name_len : pos + 46 + name_len + extra_len]
        uncomp_size, comp_size, local_offset = parse_zip64_extra(
            extra, uncomp_size, comp_size, local_offset
        )

        # Read 30-byte Local File Header to compute exact payload offset.
        lfh = fetch_range(url, local_offset, local_offset + 29)
        if lfh[:4] != b"PK\x03\x04":
            raise RuntimeError(f"Invalid Local File Header for {name} at {local_offset}")
        lfh_name_len, lfh_extra_len = struct.unpack("<HH", lfh[26:30])
        data_offset = local_offset + 30 + lfh_name_len + lfh_extra_len

        entries[name] = {
            "name": name,
            "compression_method": comp_method,
            "crc32": crc32_val,
            "comp_size": comp_size,
            "uncomp_size": uncomp_size,
            "data_offset": data_offset,
        }
        pos += 46 + name_len + extra_len + comm_len
    return entries


def verify_zip_file(zip_path: Path, expected_size: int | None = None, expected_crc32: int | None = None) -> bool:
    """Verify zip size, optional CRC32, and inner member integrity via testzip()."""
    if not zip_path.exists():
        return False
    if expected_size is not None and zip_path.stat().st_size != expected_size:
        return False
    if expected_crc32 is not None:
        crc = 0
        with zip_path.open("rb") as fh:
            while chunk := fh.read(4 * 1024 * 1024):
                crc = zlib.crc32(chunk, crc)
        if (crc & 0xFFFFFFFF) != expected_crc32:
            return False
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad_member = zf.testzip()
        return bad_member is None
    except zipfile.BadZipFile:
        return False


def download_entry_resumable(url: str, entry: dict, dest_zip: Path) -> None:
    """Download a stored ZIP member via sequential Range chunks with resume support."""
    if entry["compression_method"] != 0:
        raise RuntimeError(
            f"Expected uncompressed (method=0) entry for {entry['name']}, got {entry['compression_method']}"
        )

    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    total = entry["comp_size"]
    if verify_zip_file(dest_zip, expected_size=total, expected_crc32=entry["crc32"]):
        print(f"[skip] {dest_zip.name} already verified ({total / 1e6:.2f} MB)")
        return

    part_path = dest_zip.with_suffix(".zip.part")
    downloaded = part_path.stat().st_size if part_path.exists() else 0
    if downloaded > total:
        part_path.unlink()
        downloaded = 0

    mode = "ab" if downloaded > 0 else "wb"
    t0 = time.time()
    start_bytes = downloaded
    print(
        f"[download] {entry['name']} -> {dest_zip.name} "
        f"(resume={downloaded / 1e6:.2f} / {total / 1e6:.2f} MB)"
    )

    with part_path.open(mode) as fh:
        while downloaded < total:
            chunk_len = min(CHUNK_SIZE, total - downloaded)
            r_start = entry["data_offset"] + downloaded
            r_end = r_start + chunk_len - 1
            data = fetch_range(url, r_start, r_end)
            fh.write(data)
            fh.flush()
            downloaded += len(data)
            elapsed = max(time.time() - t0, 1e-3)
            speed_mb = ((downloaded - start_bytes) / 1e6) / elapsed
            pct = (downloaded / total) * 100.0
            print(
                f"  {dest_zip.name}: {downloaded / 1e6:.1f}/{total / 1e6:.1f} MB "
                f"({pct:.1f}%, {speed_mb:.2f} MB/s)",
                flush=True,
            )

    if not verify_zip_file(part_path, expected_size=total, expected_crc32=entry["crc32"]):
        raise RuntimeError(f"CRC32 or ZIP integrity check failed for {part_path}")

    if dest_zip.exists():
        dest_zip.unlink()
    part_path.rename(dest_zip)
    print(f"[ok] Verified {dest_zip.name} (CRC32=0x{entry['crc32']:08x})")


def extract_country_zip(zip_path: Path, raw_root: Path, country: str) -> Path:
    """Extract country zip cleanly under raw_root/RDD2022/<country>."""
    rdd_dir = raw_root / "RDD2022"
    country_dir = rdd_dir / country
    train_images = country_dir / "train" / "images"
    if train_images.exists() and any(train_images.iterdir()):
        print(f"[skip] {country_dir} already extracted")
        return country_dir

    rdd_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        first_parts = [p for p in (names[0].lstrip("./").split("/") if names else []) if p]
        first_top = first_parts[0] if first_parts else ""
        target_parent = raw_root if first_top == "RDD2022" else rdd_dir
        print(f"[extract] {zip_path.name} ({len(names)} files) -> {target_parent}")
        zf.extractall(target_parent)

    if not train_images.exists():
        raise RuntimeError(f"Extraction finished but missing {train_images}")
    return country_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Download RDD2022 country archives from Figshare.")
    parser.add_argument(
        "--countries",
        nargs="+",
        default=DEFAULT_COUNTRIES,
        help="Countries to download (or 'all'). Default: Czech China_MotorBike India",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--keep-zips", action="store_true", default=True)
    args = parser.parse_args()

    countries = ALL_COUNTRIES if "all" in args.countries else args.countries
    unknown = [c for c in countries if c not in ALL_COUNTRIES]
    if unknown:
        print(f"Unsupported countries: {unknown}. Allowed: {ALL_COUNTRIES}", file=sys.stderr)
        return 1

    free_gb = shutil.disk_usage(args.output_dir.resolve().anchor or ".").free / (1024**3)
    print(f"Disk free on target drive: {free_gb:.2f} GB")

    archive_size = FIGSHARE_ARCHIVE_SIZE_FALLBACK
    try:
        meta = fetch_article_metadata()
        for f in meta.get("files", []):
            if f["id"] == 38030910:
                archive_size = int(f["size"])
        download_supplementary_files(meta, args.output_dir / "RDD2022")
    except Exception as exc:
        print(f"[warn] Figshare metadata query fallback ({exc}); using known archive size {archive_size}")

    entries = inspect_remote_zip_entries(FIGSHARE_ARCHIVE_URL, archive_size)
    zips_dir = args.output_dir / "zips"
    for country in countries:
        member_name = f"RDD2022/{country}.zip"
        if member_name not in entries:
            raise RuntimeError(f"Missing {member_name} in remote archive")
        zip_path = zips_dir / f"{country}.zip"
        download_entry_resumable(FIGSHARE_ARCHIVE_URL, entries[member_name], zip_path)
        extract_country_zip(zip_path, args.output_dir, country)

    print("RDD2022 download and extraction complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
