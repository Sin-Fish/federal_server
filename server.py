"""
基于分层联邦聚类的个性化行为预测系统 - 服务器端
核心功能：WebSocket通信、双聚类、联邦训练管理
"""
import asyncio
import json
import hashlib
import logging
from dataclasses import dataclass, asdict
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

# 导入自定义模块（需要你实现）
try:
    from models.embedding_model import EmbeddingModel
    from models.lstm_models import PredictionLSTM, DecisionLSTM
    from utils.clustering import adaptive_clustering
    from utils.data_processor import generate_data_fingerprint
except ImportError:
    # 临时定义，确保代码可运行
    class EmbeddingModel:
        def get_dimension(self): return 384
    class PredictionLSTM(nn.Module):
        def __init__(self, input_dim, output_dim): super().__init__()
    class DecisionLSTM(nn.Module):
        def __init__(self, input_dim, output_dim): super().__init__()

# ==================== 配置与数据结构 ====================
@dataclass
class ClientInfo:
    """客户端信息"""
    client_id: str
    ws: Optional[WebSocketServerProtocol] = None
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

class FederatedClusteringServer:
    def __init__(self, host="0.0.0.0", port=8765):
        self.host = host
        self.port = port
        
        # 客户端管理
        self.clients: Dict[str, ClientInfo] = {}
        self.browser_keywords = ["chrome", "firefox", "edge", "safari", "opera"]
        
        # 聚类参数
        self.global_state_prototypes: Optional[np.ndarray] = None  # [N, dim]
        self.global_action_prototypes: Optional[np.ndarray] = None # [M, dim]
        self.N = 5  # 全局状态原型数（可调整）
        self.M = 50 # 全局动作原型数（可调整）
        
        # 模型管理
        self.embedding_model = self._load_embedding_model()
        self.embedding_dim = self.embedding_model.get_dimension()
        self.prediction_models: Optional[List[PredictionLSTM]] = None    # N个预测模型
        self.decision_model: Optional[DecisionLSTM] = None               # 1个决策模型
        self.model_version = "v0"
        
        # 训练管理
        self.training_rounds: List[TrainingRound] = []
        self.current_round: Optional[TrainingRound] = None
        self.is_training = False
        self.max_rounds = 10
        
        # 心跳检测
        self.heartbeat_interval = 30  # 秒
        self.client_timeout = 60      # 秒
        
        # 初始化日志
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger("FedClusterServer")

    def _load_embedding_model(self) -> EmbeddingModel:
        """加载嵌入模型"""
        model = EmbeddingModel()
        self.logger.info(f"嵌入模型加载完成，维度: {model.get_dimension()}")
        return model

    def _initialize_global_models(self):
        """初始化全局模型"""
        # LSTM预测模型：N个，每个输出M个动作的概率
        self.prediction_models = [
            PredictionLSTM(
                input_dim=self.embedding_dim * 2,  # 状态+动作的嵌入拼接
                output_dim=self.M
            )
            for _ in range(self.N)
        ]
        
        # 决策模型：1个，输出N个状态的概率
        self.decision_model = DecisionLSTM(
            input_dim=self.embedding_dim,
            output_dim=self.N
        )
        
        self.logger.info(f"初始化了 {self.N} 个预测模型和 1 个决策模型")
        self.logger.info(f"预测模型输出维度: {self.M}，决策模型输出维度: {self.N}")

    def _get_model_hash(self, model: nn.Module) -> str:
        """计算模型权重哈希"""
        state_dict = model.state_dict()
        # 转换为可哈希的字节串
        bytes_data = b"".join(
            tensor.cpu().numpy().tobytes() 
            for tensor in state_dict.values()
        )
        return hashlib.sha256(bytes_data).hexdigest()[:16]

    def _perform_state_clustering(self, all_state_centers: np.ndarray):
        """执行状态聚类（生成N个全局状态原型）"""
        self.logger.info(f"开始状态聚类，输入中心数: {len(all_state_centers)}")
        
        # 使用KMeans聚类到N个簇
        kmeans = KMeans(n_clusters=self.N, random_state=42, n_init=10)
        kmeans.fit(all_state_centers)
        
        self.global_state_prototypes = kmeans.cluster_centers_
        self.logger.info(f"状态聚类完成，生成 {len(self.global_state_prototypes)} 个全局状态原型")

    def _perform_action_clustering(self, all_action_centers: List[np.ndarray]):
        """执行动作聚类（生成M个全局动作原型）"""
        self.logger.info(f"开始动作聚类，输入中心数: {len(all_action_centers)}")
        
        # 将所有动作中心合并
        combined_centers = np.vstack(all_action_centers)
        
        # 使用DBSCAN处理混合特征（浏览器精细数据+非浏览器简化数据）
        scaler = StandardScaler()
        scaled_centers = scaler.fit_transform(combined_centers)
        
        dbscan = DBSCAN(eps=0.5, min_samples=2, metric='euclidean')
        labels = dbscan.fit_predict(scaled_centers)
        
        # 提取核心簇（排除噪声点-1）
        unique_labels = set(labels) - {-1}
        self.global_action_prototypes = []
        
        for label in unique_labels:
            cluster_points = combined_centers[labels == label]
            # 取簇内点的均值作为原型
            prototype = cluster_points.mean(axis=0)
            self.global_action_prototypes.append(prototype)
        
        # 如果原型数不足，补充一些中心点
        if len(self.global_action_prototypes) < self.M:
            # 使用KMeans补充到M个
            kmeans = KMeans(n_clusters=self.M, random_state=42)
            kmeans.fit(combined_centers)
            self.global_action_prototypes = kmeans.cluster_centers_
        
        self.global_action_prototypes = np.array(self.global_action_prototypes[:self.M])
        self.M = len(self.global_action_prototypes)  # 更新实际M值
        self.logger.info(f"动作聚类完成，生成 {self.M} 个全局动作原型")

    def _perform_federated_clustering(self):
        """执行联邦双聚类"""
        # 收集所有客户端的聚类中心
        all_state_centers = []
        all_action_centers = []
        
        for client in self.clients.values():
            if client.state_centers is not None:
                all_state_centers.append(client.state_centers)
            if client.action_centers is not None:
                all_action_centers.append(client.action_centers)
        
        if not all_state_centers or not all_action_centers:
            self.logger.error("没有足够的聚类中心进行联邦聚类")
            return False
        
        # 合并所有中心
        all_state_centers = np.vstack(all_state_centers)
        # all_action_centers已经是列表的列表
        
        # 执行双聚类
        self._perform_state_clustering(all_state_centers)
        self._perform_action_clustering(all_action_centers)
        
        return True

    def _aggregate_model_updates(self, round_updates: Dict[str, Dict]) -> Tuple[List[Dict], Dict]:
        """聚合模型更新（加权联邦平均）"""
        # 初始化聚合容器
        state_updates_agg = [defaultdict(list) for _ in range(self.N)]
        decision_updates_agg = defaultdict(list)
        total_state_weights = [0] * self.N
        total_decision_weight = 0
        
        # 收集所有更新
        for client_id, updates in round_updates.items():
            client = self.clients.get(client_id)
            if not client or client.data_counts is None:
                continue
                
            # 对于每个状态模型，用数据量加权
            for i in range(self.N):
                if i < len(client.data_counts) and client.data_counts[i] > 0:
                    if f"state_{i}" in updates:
                        weight = client.data_counts[i]
                        # 收集该模型的各层更新
                        for param_name, param_update in updates[f"state_{i}"].items():
                            state_updates_agg[i][param_name].append(param_update * weight)
                        total_state_weights[i] += weight
            
            # 决策模型用总数据量加权
            if "decision" in updates:
                total_data = sum(client.data_counts)
                if total_data > 0:
                    for param_name, param_update in updates["decision"].items():
                        decision_updates_agg[param_name].append(param_update * total_data)
                    total_decision_weight += total_data
        
        # 计算加权平均
        aggregated_state_updates = []
        for i in range(self.N):
            if total_state_weights[i] > 0:
                client_updates = {}
                for param_name, updates_list in state_updates_agg[i].items():
                    # 加权平均
                    weighted_sum = sum(updates_list)
                    client_updates[param_name] = weighted_sum / total_state_weights[i]
                aggregated_state_updates.append(client_updates)
            else:
                aggregated_state_updates.append({})
        
        aggregated_decision_update = {}
        if total_decision_weight > 0:
            for param_name, updates_list in decision_updates_agg.items():
                weighted_sum = sum(updates_list)
                aggregated_decision_update[param_name] = weighted_sum / total_decision_weight
        
        return aggregated_state_updates, aggregated_decision_update

    def _update_global_models(self, state_updates: List[Dict], decision_update: Dict):
        """应用聚合后的更新到全局模型"""
        # 更新预测模型
        for i in range(self.N):
            if state_updates[i]:
                model = self.prediction_models[i]
                state_dict = model.state_dict()
                for param_name, update in state_updates[i].items():
                    if param_name in state_dict:
                        state_dict[param_name] += torch.from_numpy(update.astype(np.float32))
                model.load_state_dict(state_dict)
        
        # 更新决策模型
        if decision_update:
            state_dict = self.decision_model.state_dict()
            for param_name, update in decision_update.items():
                if param_name in state_dict:
                    state_dict[param_name] += torch.from_numpy(update.astype(np.float32))
            self.decision_model.load_state_dict(state_dict)
        
        # 更新模型版本
        version_num = int(self.model_version[1:]) + 1
        self.model_version = f"v{version_num}"
        self.logger.info(f"全局模型已更新到版本: {self.model_version}")

    async def handle_client_registration(self, websocket: WebSocketServerProtocol, message: Dict):
        """处理客户端报到"""
        client_id = message.get("client_id")
        data_fingerprint = message.get("data_fingerprint")
        
        if not client_id:
            await websocket.send(json.dumps({"type": "error", "message": "缺少client_id"}))
            return
        
        # 检查是否为新客户端
        if client_id in self.clients:
            client = self.clients[client_id]
            client.ws = websocket
            client.last_heartbeat = datetime.now()
            client.status = "connected"
            
            # 如果数据指纹变化，需要重新聚类
            if client.data_fingerprint != data_fingerprint:
                client.data_fingerprint = data_fingerprint
                client.state_centers = None
                client.action_centers = None
                self.logger.info(f"客户端 {client_id} 数据已更新，需要重新聚类")
        else:
            # 新客户端
            client = ClientInfo(
                client_id=client_id,
                ws=websocket,
                data_fingerprint=data_fingerprint,
                last_heartbeat=datetime.now()
            )
            self.clients[client_id] = client
            self.logger.info(f"新客户端报到: {client_id}")
        
        # 发送嵌入模型信息
        response = {
            "type": "registration_response",
            "embedding_model_hash": "emb_v1_sha256",  # 实际应从模型计算
            "embedding_dim": self.embedding_dim,
            "browser_keywords": self.browser_keywords,
            "status": "registered"
        }
        await websocket.send(json.dumps(response))

    async def handle_cluster_upload(self, websocket: WebSocketServerProtocol, message: Dict):
        """处理客户端上传的聚类中心"""
        client_id = message.get("client_id")
        state_centers = np.array(message.get("state_centers", []))
        action_centers = np.array(message.get("action_centers", []))
        
        if client_id not in self.clients:
            await websocket.send(json.dumps({"type": "error", "message": "客户端未注册"}))
            return
        
        client = self.clients[client_id]
        client.state_centers = state_centers
        client.action_centers = action_centers
        
        self.logger.info(f"收到客户端 {client_id} 的聚类中心: "
                        f"状态中心 {len(state_centers)} 个, "
                        f"动作中心 {len(action_centers)} 个")
        
        # 确认接收
        await websocket.send(json.dumps({
            "type": "cluster_upload_response",
            "status": "received",
            "message": "聚类中心已接收"
        }))

    async def handle_heartbeat(self, websocket: WebSocketServerProtocol, message: Dict):
        """处理客户端心跳"""
        client_id = message.get("client_id")
        if client_id in self.clients:
            self.clients[client_id].last_heartbeat = datetime.now()
            
            # 可选：返回服务器状态
            await websocket.send(json.dumps({
                "type": "heartbeat_response",
                "timestamp": datetime.now().isoformat(),
                "training_status": self.is_training,
                "connected_clients": len(self.clients)
            }))

    async def handle_training_start(self, websocket: WebSocketServerProtocol, message: Dict):
        """处理训练开始指令"""
        if self.is_training:
            await websocket.send(json.dumps({
                "type": "error",
                "message": "训练正在进行中"
            }))
            return
        
        self.logger.info("收到训练开始指令")
        
        # 1. 执行联邦双聚类
        success = self._perform_federated_clustering()
        if not success:
            await websocket.send(json.dumps({
                "type": "error",
                "message": "联邦聚类失败，检查客户端数据"
            }))
            return
        
        # 2. 初始化全局模型（如果尚未初始化）
        if self.prediction_models is None:
            self._initialize_global_models()
        
        # 3. 准备训练就位指令
        training_info = {
            "type": "training_ready",
            "model_version": self.model_version,
            "state_prototypes": self.global_state_prototypes.tolist(),
            "action_prototypes": self.global_action_prototypes.tolist(),
            "N": self.N,
            "M": self.M,
            "embedding_dim": self.embedding_dim,
            "round": 0,
            "max_rounds": self.max_rounds
        }
        
        # 4. 广播给所有客户端
        broadcast_tasks = []
        for client in self.clients.values():
            if client.ws and client.status == "connected":
                # 为每个客户端添加模型哈希
                client_info = training_info.copy()
                client_info["prediction_model_hashes"] = [
                    self._get_model_hash(model) for model in self.prediction_models
                ]
                client_info["decision_model_hash"] = self._get_model_hash(self.decision_model)
                
                broadcast_tasks.append(
                    client.ws.send(json.dumps(client_info))
                )
        
        if broadcast_tasks:
            await asyncio.gather(*broadcast_tasks, return_exceptions=True)
        
        self.logger.info(f"已向 {len(broadcast_tasks)} 个客户端发送训练就位指令")
        
        # 5. 开始第一轮训练
        await self.start_training_round(0)

    async def start_training_round(self, round_id: int):
        """开始新一轮训练"""
        self.is_training = True
        self.current_round = TrainingRound(
            round_id=round_id,
            selected_clients=[],
            model_version=self.model_version,
            start_time=datetime.now(),
            updates_received={}
        )
        
        # 选择客户端（这里简单选择所有在线的）
        selected_clients = []
        for client_id, client in self.clients.items():
            if client.ws and client.status == "connected":
                selected_clients.append(client_id)
                client.status = "training"
        
        if not selected_clients:
            self.logger.warning("没有在线的客户端可供训练")
            self.is_training = False
            return
        
        self.current_round.selected_clients = selected_clients
        
        # 向选中的客户端发送模型
        self.logger.info(f"开始第 {round_id} 轮训练，选中客户端: {selected_clients}")
        
        for client_id in selected_clients:
            client = self.clients[client_id]
            if client.ws:
                try:
                    # 发送模型分发指令（实际模型中，这里应发送模型权重或下载链接）
                    await client.ws.send(json.dumps({
                        "type": "model_distribution",
                        "round": round_id,
                        "model_version": self.model_version,
                        "action": "download_and_train"
                    }))
                except Exception as e:
                    self.logger.error(f"向客户端 {client_id} 发送模型失败: {e}")
                    client.status = "offline"

    async def handle_model_update(self, websocket: WebSocketServerProtocol, message: Dict):
        """处理客户端上传的模型更新"""
        client_id = message.get("client_id")
        round_id = message.get("round")
        updates = message.get("updates", {})
        data_counts = message.get("data_counts", [])
        
        if (not self.current_round or 
            self.current_round.round_id != round_id or
            client_id not in self.current_round.selected_clients):
            await websocket.send(json.dumps({
                "type": "error",
                "message": "无效的训练轮次或客户端"
            }))
            return
        
        # 记录更新
        self.current_round.updates_received[client_id] = updates
        
        # 更新客户端数据量信息
        if client_id in self.clients:
            self.clients[client_id].data_counts = data_counts
            self.clients[client_id].status = "completed"
        
        self.logger.info(f"收到客户端 {client_id} 第 {round_id} 轮的模型更新")
        
        # 确认接收
        await websocket.send(json.dumps({
            "type": "update_received",
            "round": round_id,
            "status": "success"
        }))
        
        # 检查是否所有客户端都已完成
        if len(self.current_round.updates_received) == len(self.current_round.selected_clients):
            self.logger.info(f"第 {round_id} 轮所有客户端更新已收集，开始聚合")
            await self.aggregate_and_proceed(round_id)

    async def aggregate_and_proceed(self, round_id: int):
        """聚合更新并进入下一轮或结束"""
        # 聚合模型更新
        state_updates, decision_update = self._aggregate_model_updates(
            self.current_round.updates_received
        )
        
        # 更新全局模型
        self._update_global_models(state_updates, decision_update)
        
        # 保存训练轮次记录
        self.training_rounds.append(self.current_round)
        
        # 检查是否继续下一轮
        if round_id + 1 < self.max_rounds:
            # 开始下一轮
            await self.start_training_round(round_id + 1)
        else:
            # 训练结束
            self.is_training = False
            self.logger.info(f"联邦训练完成，共 {round_id + 1} 轮")
            
            # 通知所有客户端训练完成
            completion_msg = json.dumps({
                "type": "training_complete",
                "total_rounds": round_id + 1,
                "final_version": self.model_version,
                "message": "联邦训练已成功完成"
            })
            
            broadcast_tasks = []
            for client in self.clients.values():
                if client.ws:
                    broadcast_tasks.append(client.ws.send(completion_msg))
            
            if broadcast_tasks:
                await asyncio.gather(*broadcast_tasks, return_exceptions=True)

    async def handle_client_message(self, websocket: WebSocketServerProtocol, message: str):
        """处理客户端消息"""
        try:
            data = json.loads(message)
            msg_type = data.get("type")
            
            handlers = {
                "registration": self.handle_client_registration,
                "cluster_upload": self.handle_cluster_upload,
                "heartbeat": self.handle_heartbeat,
                "start_training": self.handle_training_start,
                "model_update": self.handle_model_update,
                # 可以添加更多消息类型处理器
            }
            
            if msg_type in handlers:
                await handlers[msg_type](websocket, data)
            else:
                self.logger.warning(f"未知的消息类型: {msg_type}")
                await websocket.send(json.dumps({
                    "type": "error",
                    "message": f"未知的消息类型: {msg_type}"
                }))
                
        except json.JSONDecodeError:
            self.logger.error("收到无效的JSON消息")
        except Exception as e:
            self.logger.error(f"处理消息时出错: {e}", exc_info=True)

    async def client_handler(self, websocket: WebSocketServerProtocol):
        """客户端连接处理器"""
        client_id = None
        
        try:
            async for message in websocket:
                await self.handle_client_message(websocket, message)
                
        except ConnectionClosedOK:
            self.logger.info(f"客户端连接正常关闭: {client_id}")
        except Exception as e:
            self.logger.error(f"客户端处理器异常: {e}")
        finally:
            # 清理客户端状态
            if client_id and client_id in self.clients:
                self.clients[client_id].ws = None
                self.clients[client_id].status = "offline"
                self.logger.info(f"客户端 {client_id} 已断开")

    async def heartbeat_checker(self):
        """定期检查客户端心跳"""
        while True:
            await asyncio.sleep(self.heartbeat_interval)
            now = datetime.now()
            
            for client_id, client in list(self.clients.items()):
                time_diff = (now - client.last_heartbeat).total_seconds()
                
                if time_diff > self.client_timeout:
                    self.logger.warning(f"客户端 {client_id} 心跳超时，标记为离线")
                    client.status = "offline"
                    if client.ws:
                        try:
                            await client.ws.close()
                        except:
                            pass
                    client.ws = None

    async def run(self):
        """运行服务器"""
        self.logger.info(f"启动联邦聚类服务器在 {self.host}:{self.port}")
        
        # 启动心跳检查任务
        heartbeat_task = asyncio.create_task(self.heartbeat_checker())
        
        # 启动WebSocket服务器
        async with serve(
            self.client_handler,
            self.host,
            self.port,
            ping_interval=20,
            ping_timeout=40
        ):
            self.logger.info("服务器已启动，等待客户端连接...")
            await asyncio.Future()  # 永久运行

def main():
    """主函数"""
    server = FederatedClusteringServer(host="0.0.0.0", port=8765)
    
    try:
        asyncio.run(server.run())
    except KeyboardInterrupt:
        print("\n服务器正在关闭...")
    except Exception as e:
        logging.error(f"服务器运行异常: {e}")

if __name__ == "__main__":
    main()