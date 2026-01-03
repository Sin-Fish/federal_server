"""
基于分层联邦聚类的个性化行为预测系统 - 服务器端
核心功能：WebSocket通信、双聚类、联邦训练管理
"""
import asyncio
import json
import hashlib
import logging
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from collections import defaultdict

import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from websockets.server import serve, WebSocketServerProtocol
from websockets.exceptions import ConnectionClosedOK

# 导入自定义模块
try:
    from federal_common.protocol import (
        RegisterMessage, 
        StatusUpdateMessage, 
        DataSubmissionMessage, 
        ClientPrototypesMessage, 
        ModelUpdateMessage
    )
    from federal_server.config import Config
    from federal_server.client_manager import ClientManager, ClientInfo, TrainingRound
    from federal_server.model_aggregator import ModelAggregator, AggregationResult
    from federal_common.util.logger import get_logger
except ImportError as e:
    print(f"导入模块失败: {e}")
    # 临时定义，确保代码可运行
    class EmbeddingModel:
        def get_dimension(self): return 384
    class PredictionLSTM(nn.Module):
        def __init__(self, input_dim, output_dim): super().__init__()
    class DecisionLSTM(nn.Module):
        def __init__(self, input_dim, output_dim): super().__init>()


class FederatedClusteringServer:
    def __init__(self, host: str = Config.SERVER_HOST, port: int = Config.SERVER_PORT):
        self.host = host
        self.port = port
        
        # 初始化日志
        self.logger = get_logger("FedClusterServer")
        
        # 客户端管理器
        self.client_manager = ClientManager(
            heartbeat_interval=Config.WS_HEARTBEAT_INTERVAL,
            client_timeout=Config.WS_TIMEOUT,
            logger=self.logger
        )
        
        self.browser_keywords = ["chrome", "firefox", "edge", "safari", "opera"]
        
        # 聚类参数
        self.global_state_prototypes: Optional[np.ndarray] = None  # [N, dim]
        self.global_action_prototypes: Optional[np.ndarray] = None # [M, dim]
        self.N = 5  # 全局状态原型数（可调整）
        self.M = 50 # 全局动作原型数（可调整）
        
        # 模型管理
        self.embedding_model = self._load_embedding_model()
        self.embedding_dim = self.embedding_model.get_dimension()
        self.prediction_models: Optional[List] = None    # N个预测模型
        self.decision_model: Optional = None             # 1个决策模型
        self.model_version = "v0"
        
        # 训练管理
        self.max_rounds = 10
        
        # 模型聚合器
        self.model_aggregator = ModelAggregator(self.logger)
        
        # 初始化
        self._initialize_system()

    def _load_embedding_model(self):
        """加载嵌入模型"""
        # 这里应该加载实际的嵌入模型
        # 临时使用随机生成的模型
        class EmbeddingModel:
            def get_dimension(self): return Config.EMBEDDING_DIM
        
        model = EmbeddingModel()
        self.logger.medium(f"嵌入模型加载完成，维度: {model.get_dimension()}")
        return model

    def _initialize_system(self):
        """初始化系统"""
        # 初始化全局原型
        self.global_state_prototypes = np.random.randn(self.N, self.embedding_dim).astype(np.float32)
        self.global_action_prototypes = np.random.randn(self.M, self.embedding_dim).astype(np.float32)
        
        self.logger.medium("系统初始化完成")

    async def register_client(self, websocket: WebSocketServerProtocol, message_data: Dict):
        """注册新客户端"""
        try:
            msg = RegisterMessage(**message_data)
            
            # 添加客户端到管理器
            client_info = self.client_manager.add_client(
                msg.client_id, 
                websocket, 
                msg.data_fingerprint or ""
            )
            
            self.logger.medium(f"客户端 {msg.client_id} 注册成功")
            
            # 发送确认消息
            response = {
                "type": "registration_confirmed",
                "client_id": msg.client_id,
                "status": "success"
            }
            await websocket.send(json.dumps(response))
        except Exception as e:
            self.logger.error(f"注册客户端失败: {e}")
            response = {
                "type": "registration_confirmed",
                "client_id": msg.get("client_id", "unknown"),
                "status": "failed",
                "error": str(e)
            }
            await websocket.send(json.dumps(response))

    async def handle_client_prototypes(self, message_data: Dict):
        """处理客户端原型数据"""
        try:
            msg = ClientPrototypesMessage(**message_data)
            
            # 获取客户端信息
            client_info = self.client_manager.get_client(msg.client_id)
            if not client_info:
                self.logger.error(f"未找到客户端: {msg.client_id}")
                return
            
            # 更新客户端原型数据
            if msg.prototypes:
                client_info.state_centers = np.array(msg.prototypes)
            
            self.logger.medium(f"接收到客户端 {msg.client_id} 的原型数据")
        except Exception as e:
            self.logger.error(f"处理客户端原型数据失败: {e}")

    async def handle_model_update(self, message_data: Dict):
        """处理模型更新"""
        try:
            msg = ModelUpdateMessage(**message_data)
            
            self.logger.medium(f"接收到客户端 {msg.client_id} 的模型更新，原型ID: {msg.prototype_id}")
            
            # 这里可以存储模型更新以供聚合
            if self.client_manager.current_round and msg.client_id in self.client_manager.current_round.selected_clients:
                if self.client_manager.current_round.updates_received is None:
                    self.client_manager.current_round.updates_received = {}
                
                self.client_manager.current_round.updates_received[msg.client_id] = {
                    "model_weights": msg.model_weights,
                    "accuracy": msg.accuracy,
                    "loss": msg.loss,
                    "prototype_id": msg.prototype_id
                }
        except Exception as e:
            self.logger.error(f"处理模型更新失败: {e}")

    async def start_federated_training(self):
        """开始联邦训练"""
        self.logger.medium("开始联邦训练过程")
        
        for round_num in range(self.max_rounds):
            self.logger.medium(f"开始第 {round_num + 1} 轮联邦训练")
            
            # 选择参与训练的客户端
            qualified_clients = self.client_manager.get_qualified_clients()
            if not qualified_clients:
                self.logger.warning("没有符合条件的客户端参与训练")
                break
            
            selected_client_ids = [c.client_id for c in qualified_clients[:5]]  # 选择前5个客户端
            
            # 创建训练轮次
            training_round = TrainingRound(
                round_id=round_num,
                selected_clients=selected_client_ids,
                model_version=self.model_version,
                start_time=datetime.now()
            )
            self.client_manager.current_round = training_round
            
            # 发送全局原型给选中的客户端
            for client_id in selected_client_ids:
                client_info = self.client_manager.get_client(client_id)
                if client_info and client_info.ws:
                    try:
                        message = {
                            "type": "request_model_update",
                            "global_prototypes": self.global_state_prototypes.tolist() if self.global_state_prototypes is not None else [],
                            "round_id": round_num
                        }
                        await client_info.ws.send(json.dumps(message))
                    except Exception as e:
                        self.logger.error(f"发送消息给客户端 {client_id} 失败: {e}")
            
            # 等待收集足够的更新
            await self._wait_for_model_updates()
            
            # 聚合模型更新
            await self._aggregate_model_updates()
            
            self.logger.medium(f"第 {round_num + 1} 轮联邦训练完成")
        
        self.logger.medium("联邦训练过程完成")

    async def _wait_for_model_updates(self):
        """等待模型更新"""
        # 等待一定时间收集更新
        await asyncio.sleep(30)  # 等待30秒

    async def _aggregate_model_updates(self):
        """聚合模型更新"""
        if not self.client_manager.current_round or not self.client_manager.current_round.updates_received:
            self.logger.warning("没有收到模型更新进行聚合")
            return
        
        # 提取所有客户端的权重和指标
        all_weights = []
        all_sample_counts = []
        all_metrics = []
        
        for client_id, update_data in self.client_manager.current_round.updates_received.items():
            if update_data["model_weights"]:
                all_weights.append(update_data["model_weights"])
                # 假设每个客户端有相同的数据量
                all_sample_counts.append(100)  # 模拟数据量
                all_metrics.append({
                    "accuracy": update_data["accuracy"],
                    "loss": update_data["loss"]
                })
        
        if all_weights:
            # 聚合权重
            aggregated_weights = self.model_aggregator.aggregate_weights(all_weights, all_sample_counts)
            
            # 聚合指标
            aggregated_metrics = self.model_aggregator.aggregate_metrics(all_metrics, all_sample_counts)
            
            self.logger.medium(f"聚合了 {len(all_weights)} 个客户端的更新，指标: {aggregated_metrics}")
            
            # 更新全局原型
            self._update_global_prototypes(aggregated_weights)
        else:
            self.logger.warning("没有有效的模型更新用于聚合")

    def _update_global_prototypes(self, aggregated_weights: Dict):
        """更新全局原型"""
        # 这里应该使用聚合后的权重更新全局模型
        # 简化实现：随机更新原型
        self.global_state_prototypes = np.random.randn(self.N, self.embedding_dim).astype(np.float32)
        self.logger.medium("全局原型已更新")

    async def handle_client_message(self, websocket: WebSocketServerProtocol, message: str):
        """处理客户端消息"""
        try:
            message_data = json.loads(message)
            msg_type = message_data.get("type")
            
            if msg_type == "register_client":
                await self.register_client(websocket, message_data)
            elif msg_type == "send_local_prototypes":
                await self.handle_client_prototypes(message_data)
            elif msg_type == "model_update":
                await self.handle_model_update(message_data)
            elif msg_type == "status_update":
                # 更新客户端状态
                msg = StatusUpdateMessage(**message_data)
                self.client_manager.update_client_status(msg.client_id, msg.status)
                self.logger.shallow(f"客户端 {msg.client_id} 状态更新为: {msg.status}")
            else:
                self.logger.warning(f"未知消息类型: {msg_type}")
        except json.JSONDecodeError:
            self.logger.error("解析客户端消息失败")
        except Exception as e:
            self.logger.error(f"处理客户端消息时出错: {e}")

    async def handle_client_connection(self, websocket: WebSocketServerProtocol):
        """处理客户端连接"""
        self.logger.medium("新客户端连接")
        
        try:
            async for message in websocket:
                await self.handle_client_message(websocket, message)
        except ConnectionClosedOK:
            self.logger.medium("客户端连接正常关闭")
        except Exception as e:
            self.logger.error(f"处理客户端连接时出错: {e}")
        finally:
            # 连接断开时清理
            pass

    async def run(self):
        """运行服务器"""
        self.logger.medium(f"启动联邦学习服务器，地址: {self.host}:{self.port}")
        
        # 启动心跳监控
        self.client_manager.start_heartbeat_monitoring()
        
        # 启动训练任务
        training_task = asyncio.create_task(self.start_federated_training())
        
        # 启动WebSocket服务器
        async with serve(self.handle_client_connection, self.host, self.port) as server:
            self.logger.medium(f"WebSocket服务器已启动，监听 {self.host}:{self.port}")
            
            # 等待服务器和训练任务
            await server.wait_closed()
            await training_task

    def stop(self):
        """停止服务器"""
        self.logger.medium("停止服务器")
        self.client_manager.cleanup()


# 主程序入口
if __name__ == "__main__":
    server = FederatedClusteringServer()
    
    try:
        asyncio.run(server.run())
    except KeyboardInterrupt:
        print("服务器被用户中断")
        server.stop()
