"""
联邦学习系统服务端客户端管理模块
负责管理连接的客户端及其状态
"""
import asyncio
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import numpy as np


@dataclass
class ClientInfo:
    """客户端信息"""
    client_id: str
    ws: Any = None
    data_fingerprint: str = ""
    state_centers: Optional[np.ndarray] = None      # 状态聚类中心 [K_s, dim]
    action_centers: Optional[np.ndarray] = None     # 动作聚类中心 [K_a, dim]
    data_counts: List[int] = None                   # 各状态类别数据量
    last_heartbeat: datetime = datetime.now()
    status: str = "connected"  # connected, training, completed, offline


@dataclass
class TrainingRound:
    """训练轮次信息"""
    round_id: int
    selected_clients: List[str]
    model_version: str
    start_time: datetime
    updates_received: Dict[str, Dict] = None        # client_id -> {state_updates, decision_update}


class ClientManager:
    """客户端管理器，负责管理连接的客户端"""
    
    def __init__(self, heartbeat_interval: int = 30, client_timeout: int = 60, logger: Any = None):
        self.clients: Dict[str, ClientInfo] = {}
        self.training_rounds: List[TrainingRound] = []
        self.current_round: Optional[TrainingRound] = None
        self.is_training = False
        
        self.heartbeat_interval = heartbeat_interval  # 心跳检测间隔（秒）
        self.client_timeout = client_timeout          # 客户端超时时间（秒）
        
        self.logger = logger
        
        # 启动心跳检测任务
        self.heartbeat_task = None
    
    def add_client(self, client_id: str, ws: Any, data_fingerprint: str = "") -> ClientInfo:
        """添加客户端"""
        client_info = ClientInfo(
            client_id=client_id,
            ws=ws,
            data_fingerprint=data_fingerprint
        )
        self.clients[client_id] = client_info
        if self.logger:
            self.logger.medium(f"客户端 {client_id} 已添加到管理器")
        return client_info
    
    def remove_client(self, client_id: str):
        """移除客户端"""
        if client_id in self.clients:
            del self.clients[client_id]
            if self.logger:
                self.logger.medium(f"客户端 {client_id} 已从管理器移除")
    
    def get_client(self, client_id: str) -> Optional[ClientInfo]:
        """获取客户端信息"""
        return self.clients.get(client_id)
    
    def update_client_status(self, client_id: str, status: str):
        """更新客户端状态"""
        client_info = self.get_client(client_id)
        if client_info:
            client_info.status = status
            client_info.last_heartbeat = datetime.now()
    
    def get_qualified_clients(self) -> List[ClientInfo]:
        """获取符合条件的客户端（在线且未超时）"""
        current_time = datetime.now()
        qualified_clients = []
        
        for client_id, client_info in self.clients.items():
            time_diff = (current_time - client_info.last_heartbeat).total_seconds()
            # 对于正在训练的客户端，延长超时时间
            timeout_threshold = self.client_timeout
            if client_info.status in ["training", "waiting_for_ready", "ready"]:
                # 训练中的客户端使用更长的超时时间
                timeout_threshold = self.client_timeout * 3  # 3倍超时时间
            
            if time_diff <= timeout_threshold and client_info.status != "offline":
                qualified_clients.append(client_info)
            else:
                # 标记客户端为离线
                client_info.status = "offline"
                if self.logger:
                    self.logger.medium(f"客户端 {client_id} 已超时，标记为离线")
        
        return qualified_clients
    
    def get_client_prototype_info(self) -> Dict[str, Dict[str, Any]]:
        """获取所有客户端的原型信息"""
        prototype_info = {}
        
        for client_id, client_info in self.clients.items():
            if client_info.state_centers is not None and client_info.action_centers is not None:
                prototype_info[client_id] = {
                    "state_count": len(client_info.state_centers),
                    "action_count": len(client_info.action_centers),
                    "data_fingerprint": client_info.data_fingerprint
                }
        
        return prototype_info
    
    async def _heartbeat_monitor(self):
        """心跳监控协程"""
        while True:
            try:
                current_time = datetime.now()
                
                # 检查客户端超时
                for client_id, client_info in list(self.clients.items()):
                    time_diff = (current_time - client_info.last_heartbeat).total_seconds()
                    # 对于正在训练的客户端，延长超时时间
                    timeout_threshold = self.client_timeout
                    if client_info.status in ["training", "waiting_for_ready", "ready"]:
                        # 训练中的客户端使用更长的超时时间
                        timeout_threshold = self.client_timeout * 3  # 3倍超时时间
                    
                    if time_diff > timeout_threshold:
                        self.logger.warning(f"客户端 {client_id} 超时，从管理器中移除")
                        self.remove_client(client_id)
                
                await asyncio.sleep(self.heartbeat_interval)
            except Exception as e:
                self.logger.error(f"心跳监控过程中发生错误: {e}")
                await asyncio.sleep(self.heartbeat_interval)
    
    def start_heartbeat_monitoring(self):
        """启动心跳监控"""
        if self.heartbeat_task is None or self.heartbeat_task.done():
            self.heartbeat_task = asyncio.create_task(self._heartbeat_monitor())
    
    def cleanup(self):
        """清理资源"""
        if self.heartbeat_task and not self.heartbeat_task.done():
            self.heartbeat_task.cancel()