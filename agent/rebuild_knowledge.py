"""
临时脚本：重建知识库（知识库语料已从 wiki 换为 SAR 领域论文）

步骤：
1. 删除 Chroma 中旧的知识库 collection（仅 rag_config.collection_name，不动 slices）
2. 运行 KnowledgeBuilder 重新入库 agent/data 下的语料（当前为 pdf_text_v2.txt）
"""
import os
import shutil
import sys
import time

# Windows 下 pyarrow(pandas 间接依赖) 先加载会导致 ortools DLL 加载失败(WinError 127)。
# 必须先于 pandas 导入 k_means_constrained，让 ortools 扩展 DLL 先进入进程。
import k_means_constrained  # noqa: F401

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
for p in (current_dir, root_dir):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rag.core.config import rag_config
from rag.stores.knowledge_store import KnowledgeStore
from rag.builders.knowledge_builder import KnowledgeBuilder

COLLECTION = rag_config.collection_name


def main():
    # 1. 删除旧知识库 collection
    store = KnowledgeStore()
    before = store.count()
    print(f"删除前 knowledge collection 文档数: {before}")
    client = store._collection._client
    client.delete_collection(COLLECTION)
    print(f"✅ 已删除 collection: {COLLECTION}")

    # 2. 重置 MD5 记录（先备份再删除）
    #    ⚠️ 加这一步的原因：KnowledgeBuilder.load_document 对每个语料文件先查
    #    md5_store.is_registered()，命中即 continue 跳过。本脚本不重置该登记表，
    #    因此语料只要先前入过库，删除 collection 后会被**全部跳过** → 重建得到空库。
    #    对齐 agent/data/rebuild_vector_stores.py 的既有做法。
    if os.path.exists(rag_config.md5_store_path):
        backup = rag_config.md5_store_path + f"_backup_{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.copy(rag_config.md5_store_path, backup)
        print(f"MD5 记录已备份: {backup}")
        os.remove(rag_config.md5_store_path)

    # 3. 重建
    builder = KnowledgeBuilder()
    builder.load_document(export_csv_path="agent/knowledge_chunks.csv")

    # 4. 统计并**校验**结果
    #    ⚠️ 仅打印文档数会让"重建出 0 条"静默通过（退出码 0）——而删除步骤已不可逆，
    #    知识库就此消失。0 条一律视为失败并非零退出。
    new_store = KnowledgeStore()
    after = new_store.count()
    print(f"\n重建后 knowledge collection 文档数: {after}")
    if after == 0:
        print(
            f"❌ 重建后文档数为 0（删除前为 {before}）——知识库已清空且未能重建。\n"
            f"   请检查语料路径与 MD5 记录备份后重试；如需回滚，恢复步骤 2 备份的 md5 文件。",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"✅ 重建完成: {before} → {after}")


if __name__ == "__main__":
    main()
