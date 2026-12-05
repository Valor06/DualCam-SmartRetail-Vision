"""Stream-extract a large zip archive member by member (constant memory).

Usage: python tools/stream_unzip.py <archive.zip> <dest_dir>
"""
import os
import shutil
import sys
import time
import zipfile


def main(src, dst):
    os.makedirs(dst, exist_ok=True)
    dst_abs = os.path.abspath(dst)
    with zipfile.ZipFile(src) as zf:
        members = zf.infolist()
        total = sum(m.file_size for m in members)
        done, t0 = 0, time.time()
        for i, m in enumerate(members, 1):
            target = os.path.abspath(os.path.join(dst, m.filename))
            if not target.startswith(dst_abs + os.sep) and target != dst_abs:
                print(f"skip unsafe path: {m.filename}", flush=True)
                continue
            if m.is_dir():
                os.makedirs(target, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                if not (os.path.exists(target) and os.path.getsize(target) == m.file_size):
                    with zf.open(m) as fin, open(target, "wb") as fout:
                        shutil.copyfileobj(fin, fout, 4 * 1024 * 1024)
            done += m.file_size
            if i % 2000 == 0 or i == len(members):
                pct = 100 * done / max(total, 1)
                print(f"[{i}/{len(members)}] {pct:.1f}% {done / 2**30:.2f}/{total / 2**30:.2f} GiB "
                      f"{time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
