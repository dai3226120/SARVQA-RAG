# -*- coding: utf-8 -*-
"""按 HF 缓存布局手工落盘模型（绕开 huggingface_hub 1.x 对 hf-mirror 的响应头校验）

背景：huggingface_hub 1.29 会校验 `Distant resource does not seem to be on huggingface.co`，
hf-mirror 的响应头不满足 → 报 FileMetadataError/LocalEntryNotFoundError。
而直接用 urllib/curl 访问 hf-mirror 是通的，故手工下载并摆成缓存布局：
    ~/.cache/huggingface/hub/models--<org>--<name>/
        refs/main          内容 = commit hash
        snapshots/<hash>/  实际文件
离线（HF_HUB_OFFLINE=1）时 sentence-transformers / transformers 会直接读 snapshots/<hash>。

用法: python fetch_hf_model.py <repo_id> [文件1 文件2 ...]
"""
import json
import os
import sys
import time
import urllib.request

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")

DEFAULT_FILES = [
    "config.json", "config_sentence_transformers.json", "modules.json",
    "sentence_bert_config.json", "special_tokens_map.json", "tokenizer.json",
    "tokenizer_config.json", "vocab.txt", "model.safetensors", "pytorch_model.bin",
    "1_Pooling/config.json",
]


def get_json(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    repo = sys.argv[1]
    files = sys.argv[2:] or DEFAULT_FILES

    info = get_json(f"{ENDPOINT}/api/models/{repo}")
    sha = info.get("sha") or info.get("lastModified")
    if not sha:
        print(f"[ERROR] 取不到 {repo} 的 commit sha")
        return 1
    print(f"repo={repo}  sha={sha}")

    dst = os.path.join(CACHE, "models--" + repo.replace("/", "--"))
    snap = os.path.join(dst, "snapshots", sha)
    os.makedirs(snap, exist_ok=True)
    os.makedirs(os.path.join(dst, "refs"), exist_ok=True)

    ok = miss = 0
    for f in files:
        out = os.path.join(snap, f)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out) and os.path.getsize(out) > 0:
            ok += 1
            continue
        url = f"{ENDPOINT}/{repo}/resolve/main/{f}"
        try:
            t0 = time.time()
            with urllib.request.urlopen(url, timeout=120) as r, open(out, "wb") as w:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    w.write(chunk)
            print(f"  ✓ {f} ({os.path.getsize(out)/1024:.0f}KB, {time.time()-t0:.1f}s)")
            ok += 1
        except Exception as e:
            if os.path.exists(out):
                os.remove(out)
            print(f"  - {f} 跳过（{type(e).__name__}）")
            miss += 1

    with open(os.path.join(dst, "refs", "main"), "w") as f:
        f.write(sha)
    print(f"完成：{ok} 个文件就位，{miss} 个不存在（正常，多数 repo 只有其中一套权重）")
    print(f"缓存目录: {snap}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
