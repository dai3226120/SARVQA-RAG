# -*- coding: utf-8 -*-
"""把本机的 SAR-GPT.pth 推到目标机（SFTP，带进度与断点续传）

本机→目标机实测约 0.7MB/s（经跳板机），543MB 约 13 分钟。
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as R  # noqa: E402

SRC = r"C:\BaiduNetdiskDownload\SAR-GPT.pth"
DST = "/sarvqa/models/SAR-GPT.pth"


def main():
    size = os.path.getsize(SRC)
    print(f"源文件: {SRC} ({size/1e6:.1f}MB)", flush=True)
    cli = R.target_client()
    sftp = cli.open_sftp()
    try:
        try:
            remote_size = sftp.stat(DST).st_size
        except IOError:
            remote_size = 0
        if remote_size == size:
            print(f"[skip] 目标机已有同样大小文件 ({remote_size}B)")
            return 0
        mode = "ab" if remote_size else "wb"
        print(f"续传起点: {remote_size}B，模式 {mode}", flush=True)

        t0 = time.time()
        with open(SRC, "rb") as f, sftp.open(DST, mode) as rf:
            f.seek(remote_size)
            sent = remote_size
            chunk = 1024 * 512
            last = time.time()
            while True:
                data = f.read(chunk)
                if not data:
                    break
                rf.write(data)
                sent += len(data)
                if time.time() - last >= 20:
                    el = time.time() - t0
                    spd = (sent - remote_size) / el / 1e6 if el else 0
                    print(f"  进度 {sent/1e6:.0f}/{size/1e6:.0f}MB  速度 {spd:.2f}MB/s", flush=True)
                    last = time.time()
        got = sftp.stat(DST).st_size
        ok = got == size
        print(f"{'✅' if ok else '❌'} 传输完成: 目标 {got}B / 源 {size}B，用时 {(time.time()-t0)/60:.1f} 分钟")
        return 0 if ok else 1
    finally:
        sftp.close()
        try:
            cli.close()
            cli._jump.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
