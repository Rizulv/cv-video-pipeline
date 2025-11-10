#!/usr/bin/env python3
import sys, os
import zipfile

def make_zip(tray_id, channel_start, channel_end, side, video_path, meta_path, out_dir="."):
    # zero-pad channels
    cstr = f"c{int(channel_start):03d}-{int(channel_end):03d}"
    base = f"tray{tray_id}_{cstr}_{side}"
    zip_name = f"{base}.zip"
    zip_path = os.path.join(out_dir, zip_name)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(video_path,    arcname=os.path.basename(video_path))
        z.write(meta_path,     arcname=os.path.basename(meta_path))
    print(f"Created {zip_path}")

if __name__ == "__main__":
    # Example usage:
    #   python package_tray.py 488 4 6 front \
    #         tray488_c004-006_front.mp4 \
    #         tray488_c004-006_front_metadata.json
    if len(sys.argv) != 7:
        print("Usage: package_tray.py TRAY_ID CH_START CH_END SIDE VIDEO_FILE METADATA_JSON")
        sys.exit(1)

    _, tray_id, ch_start, ch_end, side, vid, meta = sys.argv
    make_zip(tray_id, ch_start, ch_end, side, vid, meta)
