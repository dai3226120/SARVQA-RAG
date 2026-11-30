# -*- coding: utf-8 -*-
"""换嵌入模型后的索引修复（2026-09-20）

`agent/data/rebuild_vector_stores.py` 有两个覆盖不到的坑：

1. **聚类中心集合维度没变**：它只 clear_and_rebuild 切片/知识/日志三个集合，
   `sar_cluster_centers` 仍是 bge-m3 时代的 1024 维 schema →
   持久化时报 `Collection expecting embedding with dimension of 1024, got 384`，
   静默降级为"中心没存下来"（隶属度检索会退化成每次重算或直接失效）。
2. **知识库重切分口径变了**：它从 `agent/data/*.md` 重新切分，而手上只有
   `wiki_*`（过滤版），重切出 8183 条 ≠ 旧库的 10683 条。

本脚本改为：
  A. 删掉 `sar_cluster_centers` 集合（让它在下次写入时以新维度重建），并从切片重算中心
  B. **从旧库备份里逐条读原始文档**，用新嵌入模型原样重嵌入知识库 → 条数与内容与旧库一致

用法:
    HF_HUB_OFFLINE=1 python archive/tmp-scripts/sarvqa/fix_indexes_after_embed_swap.py \
        [--backup agent/chroma_db.bak_bge-m3_20260920]
"""
import argparse
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "benchmark"))
sys.path.insert(0, os.path.join(_ROOT, "agent"))
os.chdir(_ROOT)

import chromadb  # noqa: E402

from rag.core.config import rag_config  # noqa: E402
from model.factory import huggingface_embed_model  # noqa: E402


def reembed_collection_from_backup(backup_path: str, name: str) -> int:
    """把备份库里 name 集合的文档/元数据原样搬到当前库，用新模型重新嵌入"""
    old = chromadb.PersistentClient(path=backup_path)
    new = chromadb.PersistentClient(path=rag_config.persist_directory)

    src = old.get_or_create_collection(name)
    n = src.count()
    print(f"[{name}] 备份库 {n} 条")

    try:
        new.delete_collection(name)
    except Exception:
        pass
    dst = new.create_collection(name)   # 新建后维度随首次写入确定

    got = src.get(include=["documents", "metadatas"], limit=n)
    ids, docs, metas = got["ids"], got["documents"], got["metadatas"]
    print(f"[{name}] 读回 {len(ids)} 条，开始重嵌入…")
    B = 500
    for i in range(0, len(ids), B):
        embs = huggingface_embed_model.embed_documents(docs[i:i + B])
        dst.add(ids=ids[i:i + B], documents=docs[i:i + B], metadatas=metas[i:i + B],
                embeddings=[list(map(float, e)) for e in embs])
        print(f"   {min(i + B, len(ids))}/{len(ids)}", end="\r", flush=True)
    print()
    print(f"[{name}] ✅ 完成，当前库 {dst.count()} 条")
    return dst.count()


def reset_cluster_centers():
    """删掉旧维度（1024）的中心集合，让后续写入以新维度重建"""
    new = chromadb.PersistentClient(path=rag_config.persist_directory)
    name = rag_config.cluster_centers_collection_name
    try:
        c = new.get_collection(name)
        print(f"[{name}] 现有 {c.count()} 条（旧维度），删除以便按新维度重建")
    except Exception:
        print(f"[{name}] 不存在，跳过")
    try:
        new.delete_collection(name)
        print(f"[{name}] 已删除")
    except Exception as e:
        print(f"[{name}] 删除失败（可忽略）: {e}")


def recompute_centers():
    """从切片重建类别中心（此时集合维度已随新模型）"""
    from rag.core.exact_index import ExactVectorIndex
    from rag.stores.slice_store import SliceStore

    store = SliceStore()
    index = ExactVectorIndex(
        collection=store.collection._collection,
        persist_directory=rag_config.persist_directory,
        collection_name=rag_config.slices_collection_name,
        embedding_fn=huggingface_embed_model,
    )
    md5_path = rag_config.slice_csv_path
    from utils.file_handler import get_file_md5_hex
    md5 = get_file_md5_hex(md5_path) if os.path.exists(md5_path) else None
    centers, uniq = index.refresh_cluster_centers(source_md5=md5)
    print(f"[centers] ✅ 重算并持久化 {len(uniq)} 个类别中心")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup", default="agent/chroma_db.bak_bge-m3_20260920")
    ap.add_argument("--only", default="all", choices=["all", "centers", "knowledge"])
    args = ap.parse_args()

    if args.only in ("all", "centers"):
        print("=" * 70)
        print("A. 修复聚类中心（旧维度 schema）")
        print("=" * 70)
        reset_cluster_centers()
        recompute_centers()

    if args.only in ("all", "knowledge"):
        print("=" * 70)
        print("B. 知识库按备份原样重嵌入")
        print("=" * 70)
        if not os.path.isdir(args.backup):
            print(f"[ERROR] 备份不存在: {args.backup}")
            return 1
        reembed_collection_from_backup(args.backup, "agent")

    print("\n完成。建议再用下面的命令核对三库规模：")
    print("  python -c \"import chromadb;from rag.core.config import rag_config as r;"
          "c=chromadb.PersistentClient(path=r.persist_directory);"
          "print([(x.name,x.count()) for x in c.list_collections()])\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
