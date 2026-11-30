"""
RAG 子系统统一配置管理
将原散落在 rag_rsfit_builder.py Config 类 + chroma.yml 中的 RAG 相关参数集中管理
"""
import os

from dataclasses import dataclass, field
from utils.config_handler import chroma_conf
from utils.path_tool import get_abs_path


@dataclass
class RagConfig:
    """RAG 子系统配置，集中管理路径与参数"""

    # ── 通用知识库 ──
    collection_name: str = chroma_conf.get("collection_name", "agent")
    persist_directory: str = get_abs_path(chroma_conf.get("persist_diretory", "agent/chroma_db"))
    data_path: str = get_abs_path(chroma_conf.get("data_path", "agent/data"))

    # ── 检索参数 ──
    k: int = int(chroma_conf.get("k", 1))
    slice_k: int = int(chroma_conf.get("slice_k", 50))
    # 知识库（阶段0）检索：返回条数 + 相关性阈值（低于阈值的结果不注入上下文）
    knowledge_retrieve_k: int = int(chroma_conf.get("knowledge_retrieve_k", 5))
    knowledge_relevance_threshold: float = float(
        chroma_conf.get("knowledge_relevance_threshold", 0.20)
    )
    # membership_k: 已弃用，隶属度检索固定取全量库 top-1（见 degree_calculator）
    # top_p: 已弃用，检索多少就送多少，切片检索固定保留全部 slice_k 条

    # ── 隶属度权重 ──
    w1: float = float(chroma_conf.get("w1", 0.9))
    w2: float = float(chroma_conf.get("w2", 0.1))
    bleu_weight: float = float(chroma_conf.get("bleu_weight", 0.75))
    overlap_weight: float = float(chroma_conf.get("overlap_weight", 0.25))

    # ── 切分参数 ──
    chunk_size: int = int(chroma_conf.get("chunk_size", 500))
    chunk_overlap: int = int(chroma_conf.get("chunk_overlap", 50))
    separators: list = field(default_factory=lambda: chroma_conf.get("separators", ["\n\n", "\n", " ", ""]))

    # ── 聚类参数 ──
    n_clusters: int = int(chroma_conf.get("clustering", {}).get("n_clusters", 50))
    slice_size: int = int(chroma_conf.get("clustering", {}).get("slice_size", 5))

    # ── 贴合度参数 ──
    fit_threshold: float = float(chroma_conf.get("retrieval", {}).get("fit_threshold", 0.5))
    # 类别中心 Softmax 温度系数 τ（隶属度检索算法用，越小分布越尖锐）
    temperature: float = float(chroma_conf.get("retrieval", {}).get("temperature", 0.02))
    enable_rag_context: bool = bool(chroma_conf.get("retrieval", {}).get("enable_rag_context", True))

    # ── 方案 a：按数据集限定可检索的切片簇范围 ──
    # 切片库混合了 SAR-TEXT（聚类 0~49）与 JL1（50~54）；若共用全库，JL1 任务会大量
    # 检索到 SAR 切片，使「模态差异」与「语料不匹配」两个变量混淆。见 chroma.yml 注释。
    _dataset_cluster_range: dict = field(
        default_factory=lambda: chroma_conf.get("retrieval", {}).get("dataset_cluster_range", {}) or {})

    @property
    def dataset_tag(self) -> str:
        """当前评测的数据集标签（与 benchmark/main_eval.py 的 DATASET_TAG 同源）。"""
        return os.environ.get("DATASET_TAG", "val")

    def allowed_clusters(self):
        """当前数据集**允许检索的类别 id 集合**；返回 None 表示不限制（全量，等价改前行为）。"""
        rng = self._dataset_cluster_range.get(self.dataset_tag)
        if not rng:
            return None
        try:
            lo, hi = int(rng[0]), int(rng[1])
        except Exception:  # noqa: BLE001
            return None
        return set(range(lo, hi + 1))

    # ── 向量库集合名 ──
    @property
    def knowledge_collection_name(self) -> str:
        """知识库集合名按数据集隔离（2026-10-11）：
        jl1* → agent_jl1（现有 3 语料 + 光学变化检测新语料）；其余 → 原 agent 集合（SAR-TEXT 口径不变）。
        实验用显式覆盖：环境变量 KNOWLEDGE_COLLECTION=<名>（A/B 隔离新旧语料时用）。"""
        ov = (os.environ.get("KNOWLEDGE_COLLECTION") or "").strip()
        if ov:
            return ov
        return "agent_jl1" if self.dataset_tag.lower().startswith("jl1") else self.collection_name

    slices_collection_name: str = chroma_conf.get("collections", {}).get("slices", "sar_slices_collection")
    # 类别中心持久化集合（隶属度检索算法用；切片库重建时才重算写回）
    cluster_centers_collection_name: str = chroma_conf.get("collections", {}).get("cluster_centers", "sar_cluster_centers")

    # ── MD5 记录文件 ──
    md5_store_path: str = get_abs_path(chroma_conf.get("md5_hex_store", "agent/md5.text"))
    md5_log_store_path: str = get_abs_path(chroma_conf.get("md5_log_store", "agent/md5_log.text"))

    # ── 知识库文件类型 ──
    allow_knowledge_file_type: list = field(
        default_factory=lambda: chroma_conf.get("allow_knowledge_file_type", ["txt", "pdf", "md"])
    )

    # ── 日志向量库 ──
    log_collection_name: str = "rag_test_logs"

    # ── 日志库语义去重与容量控制 ──
    dedup_sim_threshold: float = float(chroma_conf.get("dedup", {}).get("sim_threshold", 0.92))
    dedup_pre_filter: float = float(chroma_conf.get("dedup", {}).get("pre_filter", 0.80))
    dedup_max_log_records: int = int(chroma_conf.get("dedup", {}).get("max_log_records", 0))

    # ── VLM Agent 类型 ──
    vlm_agent_type: str = chroma_conf.get("vlm_agent_type", "doubao")

    # ── 测试配置 ──
    test_nrows: int = 50000
    base_image_dir: str = r"C:\dataset\SAR-TEXT"

    # ── 日志文件 ──
    log_name: str = "rag_feedback_logs.csv"
    error_log_name: str = "rag_error_logs.csv"

    # ── SAR 数据路径 ──
    sar_csv_path: str = get_abs_path("agent/data/SAR-VQA-180375.csv")

    @property
    def slice_csv_path(self) -> str:
        return get_abs_path(f"{self.data_path}/sar_slices.csv")

    @property
    def log_path(self) -> str:
        return get_abs_path(f"{self.data_path}/{self.log_name}")

    @property
    def pending_log_path(self) -> str:
        return get_abs_path(f"{self.data_path}/pending_records.csv")

    @property
    def error_log_path(self) -> str:
        return get_abs_path(f"{self.data_path}/{self.error_log_name}")


# 全局配置实例
rag_config = RagConfig()
