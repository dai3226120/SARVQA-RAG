import os
import hashlib
#rag资料处理
from IPython.utils import encoding
from utils.logger_handler import logger
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader,TextLoader

def get_file_md5_hex(filepath:str):#获取文件的md5值十六进制字符串
    if not os.path.exists(filepath):
        logger.error(f"[md5计算] 文件{filepath} 不存在")
        return
    if not os.path.isfile(filepath):
        # ⚠️ 原来这里只记日志不返回，会继续往下 open() —— 对一个目录/特殊文件
        # open 必然抛异常，最终落到 except 里报一个与真实原因无关的错。
        logger.error(f"[md5计算] 路径{filepath}不是文件")
        return None

    md5_obj = hashlib.md5()
    chunk_size = 4096
    try:
        with open(filepath,"rb") as f: #bixuerjinzhiduqu必须二进制读取
            while chunk := f.read(chunk_size):
              md5_obj.update(chunk)

            """
               chunk = f.read(chunk_size)
               while chunk :
                 md5_obj.update(chunk)
                 chunk = f.read(chunk_size)
            """
            md5_hex = md5_obj.hexdigest()
            return md5_hex
    except Exception as e:
        # ⚠️ 原写法 `logger.error(f"...", {str(e)})` 是错的：f-string 里没有占位符，
        # 却把 {str(e)} 作为 %-格式化参数传进去 → logging 做 msg % args 时抛
        # TypeError: not all arguments converted during string formatting，
        # 该异常被 logging 自身吞掉并打到 stderr，**真实异常信息随之丢失**。
        # 这里把异常插进消息本身（也可用 logger.exception 保留堆栈）。
        logger.error(f"计算文件{filepath}md5计算失败: {e}")
        return None


def listdir_with_allowed_type(path:str,allowed_types:tuple[str]):#查看是否是可以处理的文件
    files = []

    if not os.path.isdir(path):
        # ⚠️ 原实现返回 `allowed_types`（如 ('.pdf',)）—— 出错路径却返回了扩展名元组。
        # 调用方会把它当文件路径列表去迭代/加载，尝试打开名为 ".pdf" 的文件。
        # 出错就返回空元组，与成功路径的返回类型保持一致。
        logger.error(f"[listdir_with_allowed_type] {path}不是文件夹")
        return ()
    for f in os.listdir(path):
        if f.endswith(allowed_types):
            files.append(os.path.join(path,f))
    return tuple(files)#转成元祖不允许改变


def pdf_loader(filepath:str,passwd=None)-> list[Document] :
    return PyPDFLoader(filepath,passwd).load()
    
def txt_loader(filepath: str)-> list[Document] :
    return TextLoader(filepath, encoding="utf-8").load()
  

def md_loader(filepath: str) -> list[Document]:
    """
    加载 Markdown 文件（.md）
    兼容中文、UTF-8 编码，和 txt 加载逻辑一致
    """
    return TextLoader(filepath, encoding="utf-8").load()