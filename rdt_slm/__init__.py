"""
文件作用：把 rdt_slm 目录声明为 Python 包。
外部脚本可以通过 from rdt_slm import RDTConfig, RDTLanguageModel 直接导入核心类。
"""

from .config import RDTConfig
from .model import RDTLanguageModel

__all__ = ["RDTConfig", "RDTLanguageModel"]
