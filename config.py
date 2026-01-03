import os
from typing import Optional
from dotenv import load_dotenv
from federal_common.config import Config as CommonConfig

# 加载环境变量
load_dotenv()

class Config(CommonConfig):
    """联邦学习系统服务端配置管理，继承自通用配置"""
    
    # 路径配置
    MODEL_SAVE_PATH: str = os.getenv("SERVER_MODEL_SAVE_PATH", "./aggregated_models")
    DATA_PATH: str = os.getenv("SERVER_DATA_PATH", "./data")
    
    # 调试配置
    DEBUG_MODE: bool = os.getenv("SERVER_DEBUG_MODE", "False").lower() == "true"
    
    @classmethod
    def get_ws_url(cls, client_id: str) -> str:
        """获取WebSocket连接URL"""
        return f"ws://{cls.SERVER_HOST}:{cls.SERVER_PORT}/ws/{client_id}"