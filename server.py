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
from pathlib import Path
import argparse

import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from websockets.server import serve, WebSocketServerProtocol
from websockets.exceptions import ConnectionClosedOK

# 导入自定义模块 - 使用本地副本
from federal_common.protocol import (
    RegisterMessage, 
    StatusUpdateMessage, 
    DataSubmissionMessage, 
    ClientPrototypesMessage, 
    ModelUpdateMessage,
    ReadyConfirmationMessage
)
from config.config import Config
from client_manager.client_manager import ClientManager, ClientInfo, TrainingRound
from model_aggregator.model_aggregator import ModelAggregator, AggregationResult
from federal_common.util.logger import get_logger, LoggerManager
from federal_common.model.base_models import PredictionLSTM, DecisionLSTM


class FederatedClusteringServer:
    def __init__(self, host="0.0.0.0", port=8765):
        self.host = host
        self.port = port
        
        # 初始化日志
        self.logger = get_logger("FedClusterServer")
        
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
        self.client_timeout = 300      # 秒 (5分钟)
        
        # 初始化客户端管理器，设置更长的超时时间
        self.client_manager = ClientManager(
            heartbeat_interval=self.heartbeat_interval,
            client_timeout=self.client_timeout,
            logger=self.logger
        )
        
        # 初始化
        self._initialize_system()
        
        # 标志位，用于控制是否开始训练
        self.training_started = False
        self.training_task = None

    def _load_embedding_model(self):
        """加载嵌入模型"""
        # 这里应该加载实际的嵌入模型
        # 临时使用随机生成的模型
        class EmbeddingModel:
            def get_dimension(self): return 384  # 使用固定的维度值
        
        model = EmbeddingModel()
        self.logger.medium(f"嵌入模型加载完成，维度: {model.get_dimension()}")
        return model

    def _initialize_system(self):
        """初始化系统"""
        # 初始化全局原型
        self.global_state_prototypes = np.random.randn(self.N, self.embedding_dim).astype(np.float32)
        self.global_action_prototypes = np.random.randn(self.M, self.embedding_dim).astype(np.float32)
        
        # 初始化全局模型
        self._initialize_global_models()
        
        self.logger.medium("系统初始化完成")

    def _initialize_global_models(self):
        """初始化全局模型：N个预测模型和1个决策模型"""
        from federal_common.model.base_models import PredictionLSTM, DecisionLSTM
        self.logger.medium(f"初始化全局模型：{self.N}个预测模型，1个决策模型")
        
        # 初始化N个预测模型（每个对应一个全局状态原型）
        self.prediction_models = []
        for i in range(self.N):
            # 每个预测模型输入是行为序列上下文，输出是M个离散动作的概率分布
            model = PredictionLSTM(input_dim=self.embedding_dim, output_dim=self.M, hidden_dim=128, num_layers=2)
            self.prediction_models.append(model)
            self.logger.medium(f"已创建预测模型 {i+1}/{self.N}")
        
        # 初始化1个决策模型（输入是短期行为序列，输出是N个状态的概率分布）
        self.decision_model = DecisionLSTM(input_dim=self.embedding_dim, output_dim=self.N, hidden_dim=128, num_layers=2)
        self.logger.medium("已创建决策模型")
        self.logger.medium(f"全局模型初始化完成：{len(self.prediction_models)}个预测模型，1个决策模型")

    async def register_client(self, websocket: WebSocketServerProtocol, message_data: Dict):
        """注册新客户端"""
        try:
            # 直接从字典创建RegisterMessage对象，而不是尝试从message_data获取
            msg = RegisterMessage(
                client_id=message_data.get('client_id'),
                data_fingerprint=message_data.get('data_fingerprint'),
                sample_count=message_data.get('sample_count'),
                embedding_version=message_data.get('embedding_version')
            )
            
            # 添加客户端到管理器，但暂时标记为未完成注册
            client_info = self.client_manager.add_client(
                msg.client_id, 
                websocket, 
                msg.data_fingerprint or ""
            )
            
            # 发送确认消息，表示已接收注册请求
            response = {
                "type": "registration_received",
                "client_id": msg.client_id,
                "status": "pending",  # 等待原型数据
                "message": "请发送本地原型数据以完成注册"
            }
            await websocket.send(json.dumps(response))
            
            self.logger.medium(f"客户端 {msg.client_id} 注册请求已接收，等待原型数据")
        except Exception as e:
            self.logger.error(f"处理客户端注册请求失败: {e}")
            response = {
                "type": "registration_confirmed",
                "client_id": message_data.get("client_id", "unknown"),
                "status": "failed",
                "error": str(e)
            }
            await websocket.send(json.dumps(response))

    async def handle_client_prototypes(self, message_data: Dict):
        """处理客户端原型数据，完成注册"""
        try:
            # 直接从字典创建ClientPrototypesMessage对象
            msg = ClientPrototypesMessage(
                client_id=message_data.get('client_id'),
                state_prototypes=message_data.get('state_prototypes'),
                action_prototypes=message_data.get('action_prototypes')
            )
            
            # 获取客户端信息
            client_info = self.client_manager.get_client(msg.client_id)
            if not client_info:
                self.logger.error(f"未找到客户端: {msg.client_id}")
                return
            
            # 更新客户端原型数据
            if msg.state_prototypes:
                client_info.state_centers = np.array(msg.state_prototypes)
            
            if msg.action_prototypes:
                client_info.action_centers = np.array(msg.action_prototypes)
            
            # 发送注册完成确认
            response = {
                "type": "registration_confirmed",
                "client_id": msg.client_id,
                "status": "success",
                "message": "客户端注册成功"
            }
            if client_info.ws:
                await client_info.ws.send(json.dumps(response))
            
            self.logger.medium(f"客户端 {msg.client_id} 注册完成，已提交状态和动作原型数据")
        except Exception as e:
            self.logger.error(f"处理客户端原型数据失败: {e}")
            response = {
                "type": "registration_confirmed",
                "client_id": message_data.get("client_id", "unknown"),
                "status": "failed",
                "error": str(e)
            }
            # 尝试发送给客户端
            client_info = self.client_manager.get_client(message_data.get("client_id", "unknown"))
            if client_info and client_info.ws:
                try:
                    await client_info.ws.send(json.dumps(response))
                except Exception:
                    pass

    async def handle_model_update(self, message_data: Dict):
        """处理模型更新"""
        client_id = message_data.get('client_id', 'unknown')
        prototype_id = message_data.get('prototype_id', 'unknown')
        
        self.logger.deep(f"开始处理模型更新消息: 客户端={client_id}, 原型ID={prototype_id}")
        
        try:
            # 获取客户端信息用于连接状态检查
            client_info = self.client_manager.get_client(client_id)
            if not client_info:
                self.logger.warning(f"无法找到客户端信息: {client_id}")
                return
                
            # 检查客户端连接状态
            if not client_info.ws:
                self.logger.warning(f"客户端 {client_id} 的WebSocket连接已断开，无法处理模型更新")
                return
                
            # 验证消息数据完整性
            required_fields = ['client_id', 'prototype_id', 'model_weights']
            missing_fields = [field for field in required_fields if field not in message_data]
            if missing_fields:
                raise ValueError(f"模型更新消息缺少必要字段: {missing_fields}")
            
            # 直接从字典创建ModelUpdateMessage对象
            msg = ModelUpdateMessage(
                client_id=message_data.get('client_id'),
                prototype_id=message_data.get('prototype_id'),
                model_weights=message_data.get('model_weights'),
                accuracy=message_data.get('accuracy'),
                loss=message_data.get('loss')
            )
            
            # 记录接收到的更新信息
            self.logger.medium(f"接收到客户端 {msg.client_id} 的模型更新，原型ID: {msg.prototype_id}")
            self.logger.deep(f"模型更新详情 - 准确率: {msg.accuracy}, 损失: {msg.loss}")
            
            # 验证模型权重数据
            if not msg.model_weights or not isinstance(msg.model_weights, dict):
                raise ValueError(f"客户端 {msg.client_id} 提供的模型权重无效")
            
            # 更新客户端状态为已完成
            self.client_manager.update_client_status(msg.client_id, "completed")
            
            # 获取客户端信息用于后续处理
            client_info = self.client_manager.get_client(msg.client_id)
            if not client_info:
                self.logger.warning(f"无法找到客户端 {msg.client_id} 的信息")
                return
            
            # 处理模型更新存储
            current_round = self.client_manager.current_round
            
            # 检查是否在当前训练轮次中
            if current_round and msg.client_id in current_round.selected_clients:
                self.logger.info(f"客户端 {msg.client_id} 属于当前训练轮次 {current_round.round_id}")
                
                # 初始化更新接收字典
                if current_round.updates_received is None:
                    current_round.updates_received = {}
                    self.logger.deep("初始化当前轮次的更新接收字典")
                
                # 初始化该客户端的更新记录
                if msg.client_id not in current_round.updates_received:
                    self.logger.deep(f"为客户端 {msg.client_id} 初始化更新记录")
                    current_round.updates_received[msg.client_id] = {
                        "prediction_updates": {},
                        "decision_update": None,
                        "client_sample_counts": {}
                    }
                
                # 存储模型更新
                update_record = current_round.updates_received[msg.client_id]
                
                if msg.prototype_id == -1:  # 决策模型更新
                    # 验证决策模型更新
                    if not msg.model_weights:
                        self.logger.warning(f"客户端 {msg.client_id} 的决策模型更新缺少权重数据")
                        return
                    
                    update_record["decision_update"] = {
                        "model_weights": msg.model_weights,
                        "accuracy": msg.accuracy,
                        "loss": msg.loss,
                        "timestamp": datetime.now().isoformat()
                    }
                    
                    self.logger.info(f"客户端 {msg.client_id} 的决策模型更新已记录")
                    self.logger.deep(f"决策模型更新已记录，权重键数量: {len(msg.model_weights)}, "
                                   f"准确率: {msg.accuracy:.4f}, 损失: {msg.loss:.4f}")
                else:  # 预测模型更新
                    # 验证预测模型更新
                    if not msg.model_weights:
                        self.logger.warning(f"客户端 {msg.client_id} 的预测模型 {msg.prototype_id} 缺少权重数据")
                        return
                    
                    # 确保原型ID在有效范围内
                    if msg.prototype_id < 0 or (self.prediction_models and msg.prototype_id >= len(self.prediction_models)):
                        self.logger.warning(f"客户端 {msg.client_id} 的预测模型原型ID {msg.prototype_id} 超出范围")
                        return
                    
                    update_record["prediction_updates"][msg.prototype_id] = {
                        "model_weights": msg.model_weights,
                        "accuracy": msg.accuracy,
                        "loss": msg.loss,
                        "timestamp": datetime.now().isoformat()
                    }
                    
                    self.logger.info(f"客户端 {msg.client_id} 的预测模型 {msg.prototype_id} 更新已记录")
                    self.logger.deep(f"预测模型 {msg.prototype_id} 更新已记录，权重键数量: {len(msg.model_weights)}, "
                                   f"准确率: {msg.accuracy:.4f}, 损失: {msg.loss:.4f}")
            else:
                # 处理不在当前轮次中的客户端更新
                self.logger.warning(f"客户端 {msg.client_id} 不在当前训练轮次中或当前轮次不存在")
                
                # 检查客户端是否已注册
                if msg.client_id not in self.client_manager.clients:
                    self.logger.error(f"客户端 {msg.client_id} 未注册，拒绝模型更新")
                    return
                
                # 创建或使用现有训练轮次
                if current_round is None:
                    self.logger.info(f"创建新的训练轮次来处理客户端 {msg.client_id} 的更新")
                    self.client_manager.current_round = TrainingRound(
                        round_id=0,
                        selected_clients=[msg.client_id],
                        model_version=self.model_version,
                        start_time=datetime.now()
                    )
                    current_round = self.client_manager.current_round
                
                # 初始化更新接收字典
                if current_round.updates_received is None:
                    current_round.updates_received = {}
                    self.logger.deep("初始化新轮次的更新接收字典")
                
                # 初始化该客户端的更新记录
                if msg.client_id not in current_round.updates_received:
                    self.logger.deep(f"为不在当前轮次中的客户端 {msg.client_id} 初始化更新记录")
                    current_round.updates_received[msg.client_id] = {
                        "prediction_updates": {},
                        "decision_update": None,
                        "client_sample_counts": {}
                    }
                
                # 存储更新
                update_record = current_round.updates_received[msg.client_id]
                
                if msg.prototype_id == -1:  # 决策模型更新
                    update_record["decision_update"] = {
                        "model_weights": msg.model_weights,
                        "accuracy": msg.accuracy,
                        "loss": msg.loss,
                        "timestamp": datetime.now().isoformat()
                    }
                    self.logger.info(f"不在当前轮次中的客户端 {msg.client_id} 的决策模型更新已记录")
                else:  # 预测模型更新
                    update_record["prediction_updates"][msg.prototype_id] = {
                        "model_weights": msg.model_weights,
                        "accuracy": msg.accuracy,
                        "loss": msg.loss,
                        "timestamp": datetime.now().isoformat()
                    }
                    self.logger.info(f"不在当前轮次中的客户端 {msg.client_id} 的预测模型 {msg.prototype_id} 更新已记录")
            
            # 记录客户端统计信息
            if client_info.sample_count:
                self.logger.shallow(f"客户端 {msg.client_id} 数据样本数: {client_info.sample_count}")
            
        except KeyError as e:
            self.logger.error(f"模型更新消息缺少关键字段: {e}")
            error_response = {
                "type": "error",
                "client_id": client_id,
                "error": f"缺少必要字段: {str(e)}",
                "timestamp": datetime.now().isoformat()
            }
            # 尝试发送错误响应给客户端
            client_info = self.client_manager.get_client(client_id)
            if client_info and client_info.ws:
                try:
                    await client_info.ws.send(json.dumps(error_response))
                except Exception as send_error:
                    self.logger.error(f"发送错误响应失败: {send_error}")
                    
        except ValueError as e:
            self.logger.error(f"模型更新数据验证失败: {e}")
            error_response = {
                "type": "error",
                "client_id": client_id,
                "error": f"数据验证失败: {str(e)}",
                "timestamp": datetime.now().isoformat()
            }
            # 尝试发送错误响应给客户端
            client_info = self.client_manager.get_client(client_id)
            if client_info and client_info.ws:
                try:
                    await client_info.ws.send(json.dumps(error_response))
                except Exception as send_error:
                    self.logger.error(f"发送错误响应失败: {send_error}")
                    
        except Exception as e:
            self.logger.error(f"处理模型更新时发生未预期的错误: {e}")
            import traceback
            self.logger.error(f"完整堆栈跟踪:\n{traceback.format_exc()}")
            
            # 发送通用错误响应
            error_response = {
                "type": "error",
                "client_id": client_id,
                "error": "服务器内部错误",
                "timestamp": datetime.now().isoformat()
            }
            # 尝试发送错误响应给客户端
            client_info = self.client_manager.get_client(client_id)
            if client_info and client_info.ws:
                try:
                    await client_info.ws.send(json.dumps(error_response))
                except Exception as send_error:
                    self.logger.error(f"发送错误响应失败: {send_error}")
                    
        finally:
            self.logger.deep(f"完成处理模型更新消息: 客户端={client_id}, 原型ID={prototype_id}")

    async def start_training_request(self, message_data: Dict):
        """处理开始训练请求"""
        if self.training_started:
            self.logger.warning("训练已经开始了")
            return

        self.logger.medium("收到开始训练请求")
        self.training_started = True
        
        # 启动训练任务
        self.training_task = asyncio.create_task(self.start_federated_training())
        
        # 发送确认消息
        response = {
            "type": "start_training_confirmed",
            "status": "success"
        }
        
        # 尝试发送给所有已连接的客户端
        for client_id, client_info in self.client_manager.clients.items():
            if client_info.ws:
                try:
                    await client_info.ws.send(json.dumps(response))
                except Exception as e:
                    self.logger.error(f"发送开始训练确认消息给客户端 {client_id} 失败: {e}")

    async def start_federated_training(self):
        """开始联邦训练"""
        self.logger.medium("开始联邦训练过程")
        
        # 首先执行联邦双聚类以生成全局原型
        await self._perform_federated_clustering()
        
        for round_num in range(self.max_rounds):
            self.logger.medium(f"开始第 {round_num + 1} 轮联邦训练")
            
            # 选择参与训练的客户端
            qualified_clients = self.client_manager.get_qualified_clients()
            if not qualified_clients:
                self.logger.warning("没有符合条件的客户端参与训练")
                break
            
            # 确保客户端状态为"connected"，而不是"offline"
            for client_info in qualified_clients:
                if client_info.status == "offline":
                    self.logger.warning(f"客户端 {client_info.client_id} 处于离线状态，跳过本轮训练")
            
            # 只选择在线的客户端
            online_clients = [c for c in qualified_clients if c.status != "offline"]
            if not online_clients:
                self.logger.warning("没有在线的客户端参与训练")
                break
                
            selected_client_ids = [c.client_id for c in online_clients[:5]]  # 选择前5个客户端
            
            # 创建训练轮次
            training_round = TrainingRound(
                round_id=round_num,
                selected_clients=selected_client_ids,
                model_version=self.model_version,
                start_time=datetime.now()
            )
            self.client_manager.current_round = training_round
            
            # 发送全局原型和模型给选中的客户端，等待准备就绪
            await self._send_global_models_and_wait_for_ready(selected_client_ids, round_num)
            
            # 等待收集足够的更新
            await self._wait_for_model_updates()
            
            # 聚合模型更新
            await self._aggregate_model_updates()
            
            self.logger.medium(f"第 {round_num + 1} 轮联邦训练完成")
        
        self.logger.medium("联邦训练过程完成")

    async def federated_training_process(self):
        """联邦训练主过程"""
        self.logger.info("开始联邦训练过程")
        self.is_training = True
        
        try:
            # 执行联邦双聚类
            self.logger.info("执行联邦双聚类...")
            self._perform_federated_clustering()
            
            # 初始化全局模型
            self._initialize_global_models()
            
            # 执行多轮联邦训练
            for round_num in range(1, self.training_rounds + 1):
                self.current_round_num = round_num
                self.logger.info(f"开始第 {round_num} 轮联邦训练")
                
                # 开始训练轮次
                await self._start_training_round()
                
                # 等待模型更新
                await self._wait_for_model_updates()
                
                # 聚合模型更新
                await self._aggregate_model_updates()
                
                self.logger.info(f"第 {round_num} 轮联邦训练完成")
            
            self.logger.info("联邦训练过程完成")
            
            # 保存最终的全局模型
            self._save_global_models()
            
        except Exception as e:
            self.logger.error(f"联邦训练过程中发生错误: {e}")
        finally:
            self.is_training = False

    async def _send_global_models_and_wait_for_ready(self, selected_client_ids: List[str], round_num: int):
        """向选中的客户端发送全局模型，等待它们准备就绪"""
        # 准备全局模型权重
        global_prediction_weights = []
        if self.prediction_models is not None:
            for i, model in enumerate(self.prediction_models):
                weights = {}
                for name, param in model.named_parameters():
                    weights[name] = param.detach().cpu().numpy().tolist()
                global_prediction_weights.append(weights)

        global_decision_weights = {}
        if self.decision_model is not None:
            for name, param in self.decision_model.named_parameters():
                global_decision_weights[name] = param.detach().cpu().numpy().tolist()

        # 发送全局模型给选中的客户端
        for client_id in selected_client_ids:
            client_info = self.client_manager.get_client(client_id)
            if client_info and client_info.ws:
                try:
                    message = {
                        "type": "training_ready",
                        "global_state_prototypes": self.global_state_prototypes.tolist() if self.global_state_prototypes is not None else [],
                        "global_action_prototypes": self.global_action_prototypes.tolist() if self.global_action_prototypes is not None else [],
                        "global_prediction_weights": global_prediction_weights,
                        "global_decision_weights": global_decision_weights,
                        "round_id": round_num,
                        "N": self.N,
                        "M": self.M,
                        "model_version": self.model_version,
                        # 添加模型结构参数
                        "prediction_model_params": {
                            "input_dim": self.embedding_dim,
                            "output_dim": self.M,
                            "hidden_dim": 128,
                            "num_layers": 2
                        },
                        "decision_model_params": {
                            "input_dim": self.embedding_dim,
                            "output_dim": self.N,
                            "hidden_dim": 128,
                            "num_layers": 2
                        }
                    }
                    await client_info.ws.send(json.dumps(message))
                    # 更新客户端状态为等待准备
                    self.client_manager.update_client_status(client_id, "waiting_for_ready")
                except Exception as e:
                    self.logger.error(f"发送消息给客户端 {client_id} 失败: {e}")
                    self.client_manager.update_client_status(client_id, "offline")

        # 等待所有客户端准备就绪
        await self._wait_for_all_clients_ready(selected_client_ids)
        
        # 所有客户端都准备就绪后，发送开始训练指令
        await self._send_start_training_to_clients(selected_client_ids)

    async def _wait_for_all_clients_ready(self, selected_client_ids: List[str]):
        """等待所有客户端准备就绪"""
        self.logger.medium(f"等待 {len(selected_client_ids)} 个客户端准备就绪...")
        
        # 检查哪些客户端已经准备就绪
        ready_clients = set()
        max_wait_time = 120  # 最大等待时间（秒）
        wait_interval = 1    # 检查间隔（秒）
        elapsed_time = 0
        
        while elapsed_time < max_wait_time:
            for client_id in selected_client_ids:
                if client_id in ready_clients:
                    continue  # 已经准备就绪，跳过检查
                    
                client_info = self.client_manager.get_client(client_id)
                if client_info and client_info.status == "ready":
                    ready_clients.add(client_id)
                    self.logger.medium(f"客户端 {client_id} 已准备就绪")
            
            if len(ready_clients) == len(selected_client_ids):
                self.logger.medium("所有客户端都已准备就绪")
                return  # 所有客户端都准备就绪
            
            await asyncio.sleep(wait_interval)
            elapsed_time += wait_interval
        
        # 超时处理
        unready_clients = set(selected_client_ids) - ready_clients
        if unready_clients:
            self.logger.warning(f"等待超时，以下客户端未准备就绪: {unready_clients}")
            # 移除未准备就绪的客户端
            for client_id in unready_clients:
                self.client_manager.update_client_status(client_id, "offline")

    async def _send_start_training_to_clients(self, selected_client_ids: List[str]):
        """向选中的客户端发送开始训练指令"""
        self.logger.medium(f"向 {len(selected_client_ids)} 个客户端发送开始训练指令")
        
        for client_id in selected_client_ids:
            client_info = self.client_manager.get_client(client_id)
            if client_info and client_info.ws and client_info.status != "offline":
                try:
                    message = {
                        "type": "start_training_request",
                        "round_id": self.client_manager.current_round.round_id
                    }
                    await client_info.ws.send(json.dumps(message))
                    self.client_manager.update_client_status(client_id, "training")
                except Exception as e:
                    self.logger.error(f"发送开始训练指令给客户端 {client_id} 失败: {e}")
                    self.client_manager.update_client_status(client_id, "offline")

    async def _perform_federated_clustering(self):
        """执行联邦双聚类，生成全局原型"""
        self.logger.medium("执行联邦双聚类...")
        
        # 收集并处理状态聚类中心
        state_centers_list = [
            client_info.state_centers 
            for client_info in self.client_manager.clients.values() 
            if (client_info.state_centers is not None and len(client_info.state_centers) > 0)
        ]
        
        if state_centers_list:
            combined_state_centers = np.vstack(state_centers_list)
            n_clusters = min(self.N, len(combined_state_centers))
            if n_clusters > 0:
                kmeans_states = KMeans(n_clusters=n_clusters, random_state=42)
                kmeans_states.fit(combined_state_centers)
                self.global_state_prototypes = kmeans_states.cluster_centers_.astype(np.float32)
                self.N = len(self.global_state_prototypes)
                self.logger.medium(f"生成了 {self.N} 个全局状态原型")
        
        # 收集并处理动作聚类中心
        action_centers_list = [
            client_info.action_centers 
            for client_info in self.client_manager.clients.values() 
            if (client_info.action_centers is not None and len(client_info.action_centers) > 0)
        ]
        
        if action_centers_list:
            combined_action_centers = np.vstack(action_centers_list)
            m_clusters = min(self.M, len(combined_action_centers))
            if m_clusters > 0:
                kmeans_actions = KMeans(n_clusters=m_clusters, random_state=42)
                kmeans_actions.fit(combined_action_centers)
                self.global_action_prototypes = kmeans_actions.cluster_centers_.astype(np.float32)
                self.M = len(self.global_action_prototypes)
                self.logger.medium(f"生成了 {self.M} 个全局动作原型")
        else:
            self.logger.warning("没有收集到任何动作聚类中心，使用随机初始化")
            self.global_action_prototypes = np.random.randn(self.M, self.embedding_dim).astype(np.float32)
        
        # 根据新的全局原型重新初始化全局模型
        self._initialize_global_models()
        self.logger.medium("根据新的全局原型重新初始化了全局模型")

    async def _wait_for_model_updates(self):
        """等待模型更新，直到所有选中的客户端都完成训练或超时"""
        if not self.client_manager.current_round:
            self.logger.warning("没有当前训练轮次，跳过等待模型更新")
            return
        
        selected_client_ids = self.client_manager.current_round.selected_clients
        if not selected_client_ids:
            self.logger.warning("没有选中的客户端，跳过等待模型更新")
            return
        
        self.logger.info(f"等待 {len(selected_client_ids)} 个客户端上传模型更新...")
        
        # 检查哪些客户端已经上传了更新
        updated_clients = set()
        max_wait_time = 180  # 最大等待时间（秒）
        wait_interval = 2      # 检查间隔（秒）
        elapsed_time = 0
        
        while elapsed_time < max_wait_time:
            # 检查哪些客户端已经上传了更新
            for client_id in selected_client_ids:
                if client_id in updated_clients:
                    continue  # 已经上传，跳过检查
                
                if client_id in self.client_manager.current_round.updates_received:
                    updated_clients.add(client_id)
                    self.logger.info(f"客户端 {client_id} 已上传模型更新")
            
            if len(updated_clients) >= len(selected_client_ids):
                self.logger.info("所有客户端都已上传模型更新")
                return  # 所有客户端都已完成更新
            
            # 检查哪些客户端已经断开连接
            disconnected_clients = set()
            for client_id in selected_client_ids:
                if client_id not in updated_clients:
                    client_info = self.client_manager.get_client(client_id)
                    if client_info and client_info.ws is None:
                        disconnected_clients.add(client_id)
                        self.logger.warning(f"客户端 {client_id} 已断开连接，但仍等待其上传模型更新")
            
            # 如果有客户端断开连接，记录警告
            if disconnected_clients:
                self.logger.warning(f"以下客户端已断开连接: {disconnected_clients}")
            
            # 每隔10秒输出一次当前状态
            if elapsed_time % 10 == 0 and elapsed_time > 0:
                self.logger.info(f"等待中... 已收到 {len(updated_clients)}/{len(selected_client_ids)} 个客户端的模型更新")
                if disconnected_clients:
                    self.logger.info(f"已断开连接的客户端: {disconnected_clients}")
            
            await asyncio.sleep(wait_interval)
            elapsed_time += wait_interval
        
        # 超时后，给断开连接的客户端一个额外的宽限期来重新连接并发送更新
        unresponsive_clients = set(selected_client_ids) - updated_clients
        if unresponsive_clients:
            self.logger.warning(f"等待超时，以下客户端未上传模型更新: {unresponsive_clients}")
            
            # 给额外的15秒宽限期，以接收可能重连的客户端的模型更新
            self.logger.info("提供额外15秒宽限期以接收重连客户端的模型更新...")
            extra_wait_time = 15
            extra_elapsed = 0
            while extra_elapsed < extra_wait_time:
                for client_id in unresponsive_clients.copy():  # 使用副本以防止在迭代时修改集合
                    if client_id in self.client_manager.current_round.updates_received:
                        updated_clients.add(client_id)
                        unresponsive_clients.remove(client_id)
                        self.logger.info(f"客户端 {client_id} 在宽限期内上传了模型更新")
                
                if not unresponsive_clients:
                    self.logger.info("所有客户端都在宽限期内上传了模型更新")
                    return
                
                await asyncio.sleep(1)
                extra_elapsed += 1
        
        # 最终检查，确保即使客户端不在当前轮次中也接受其更新
        if unresponsive_clients:
            self.logger.warning(f"宽限期后仍有以下客户端未上传模型更新: {unresponsive_clients}")
            # 仍然重置这些客户端的状态，以便它们可以参与后续训练
            for client_id in unresponsive_clients:
                client_info = self.client_manager.get_client(client_id)
                if client_info:
                    client_info.status = "connected"
                    client_info.last_heartbeat = datetime.now()

    async def _aggregate_model_updates(self):
        """聚合模型更新"""
        if not self.client_manager.current_round or not self.client_manager.current_round.updates_received:
            self.logger.warning("没有收到模型更新进行聚合")
            # 即使没有收到更新，也要重置参与当前轮次的客户端状态
            if self.client_manager.current_round:
                for client_id in self.client_manager.current_round.selected_clients:
                    # 重置客户端状态为connected，以便参与下一轮训练
                    client_info = self.client_manager.get_client(client_id)
                    if client_info:
                        client_info.status = "connected"
            return
        
        self.logger.info(f"开始聚合 {len(self.client_manager.current_round.updates_received)} 个客户端的模型更新")
        
        # 提取所有客户端的预测模型更新
        prediction_updates_by_proto = defaultdict(list)
        decision_updates = []
        client_sample_counts = []
        
        for client_id, update_data in self.client_manager.current_round.updates_received.items():
            self.logger.info(f"处理客户端 {client_id} 的更新...")
            
            # 聚合预测模型更新
            for proto_id, update in update_data["prediction_updates"].items():
                prediction_updates_by_proto[proto_id].append(update["model_weights"])
                # 假设每个客户端的样本数量在更新时已记录
                if "client_sample_counts" in update_data:
                    client_sample_counts.append(update_data["client_sample_counts"].get(proto_id, 100))
                else:
                    client_sample_counts.append(100)  # 默认值
            
            # 聚合决策模型更新
            if update_data["decision_update"]:
                decision_updates.append(update_data["decision_update"]["model_weights"])
                # 如果有记录决策模型的样本数，也加入计算
                if "decision_sample_count" in update_data["decision_update"]:
                    client_sample_counts.append(update_data["decision_update"]["decision_sample_count"])
                else:
                    client_sample_counts.append(100)  # 默认值
        
        # 聚合预测模型
        for proto_id, updates in prediction_updates_by_proto.items():
            if updates:
                self.logger.info(f"聚合 {len(updates)} 个客户端对原型 {proto_id} 的预测模型更新")
                # 使用模型聚合器聚合权重
                aggregated_weights = self.model_aggregator.aggregate_weights(updates, [100] * len(updates))  # 使用相等权重作为示例
                # 更新对应的全局预测模型
                self._update_global_prediction_model(proto_id, aggregated_weights)
                self.logger.info(f"已更新全局预测模型 {proto_id}")
        
        # 聚合决策模型
        if decision_updates:
            self.logger.info(f"聚合了 {len(decision_updates)} 个客户端的决策模型更新")
            # 使用模型聚合器聚合决策模型权重
            aggregated_decision_weights = self.model_aggregator.aggregate_weights(decision_updates, [100] * len(decision_updates))  # 使用相等权重作为示例
            # 更新全局决策模型
            self._update_global_decision_model(aggregated_decision_weights)
            self.logger.info("已更新全局决策模型")
        
        # 重置参与当前轮次的客户端状态，以便参与下一轮训练
        for client_id in self.client_manager.current_round.selected_clients:
            client_info = self.client_manager.get_client(client_id)
            if client_info:
                client_info.status = "connected"
                client_info.last_heartbeat = datetime.now()
        
        self.logger.info("模型聚合完成")

    def _update_global_prediction_model(self, proto_id: int, aggregated_weights: Dict):
        """更新全局预测模型"""
        if self.prediction_models is not None and proto_id < len(self.prediction_models):
            try:
                # 加载聚合后的权重到全局预测模型
                model = self.prediction_models[proto_id]
                state_dict = {}
                for name, param in aggregated_weights.items():
                    state_dict[name] = torch.tensor(param)
                model.load_state_dict(state_dict, strict=False)
                self.logger.medium(f"已更新全局预测模型 {proto_id}")
            except Exception as e:
                self.logger.error(f"更新全局预测模型 {proto_id} 时出错: {e}")

    def _update_global_decision_model(self, aggregated_weights: Dict):
        """更新全局决策模型"""
        if self.decision_model is not None:
            try:
                # 加载聚合后的权重到全局决策模型
                state_dict = {}
                for name, param in aggregated_weights.items():
                    state_dict[name] = torch.tensor(param)
                self.decision_model.load_state_dict(state_dict, strict=False)
                self.logger.medium("已更新全局决策模型")
            except Exception as e:
                self.logger.error(f"更新全局决策模型时出错: {e}")

    def _update_global_prototypes(self, aggregated_weights: Dict):
        """更新全局原型"""
        # 这里应该使用聚合后的权重更新全局模型
        # 简化实现：随机更新原型
        self.global_state_prototypes = np.random.randn(self.N, self.embedding_dim).astype(np.float32)
        self.logger.medium("全局原型已更新")

    def _save_global_models(self):
        """保存全局模型到本地"""
        # 确保模型保存目录存在
        save_dir = Path(Config.MODEL_SAVE_PATH) / f"global_model_round_{self.current_round_num}"
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存预测模型
        for i, model in enumerate(self.prediction_models):
            model_path = save_dir / f"global_prediction_model_{i}.pth"
            torch.save(model.state_dict(), model_path)
        
        # 保存决策模型
        decision_model_path = save_dir / "global_decision_model.pth"
        torch.save(self.decision_model.state_dict(), decision_model_path)
        
        # 保存全局原型
        np.save(save_dir / "global_state_prototypes.npy", self.global_state_prototypes)
        np.save(save_dir / "global_action_prototypes.npy", self.global_action_prototypes)
        
        self.logger.info(f"全局模型已保存到 {save_dir}")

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
            elif msg_type == "start_training_request":
                await self.start_training_request(message_data)
            elif msg_type == "status_update":
                # 更新客户端状态
                client_id = message_data.get("client_id")
                status = message_data.get("status")
                self.client_manager.update_client_status(client_id, status)
                self.logger.shallow(f"客户端 {client_id} 状态更新为: {status}")
            elif msg_type == "client_ready":
                # 处理客户端就绪确认消息
                await self.handle_client_ready(message_data)
            elif msg_type == "registration_confirmed":
                # 处理注册确认消息（通常来自客户端）
                self.logger.medium(f"收到注册确认消息: {message_data}")
            elif msg_type == "training_completed":
                # 处理训练完成消息
                client_id = message_data.get("client_id")
                round_id = message_data.get("round_id")
                accuracy = message_data.get("accuracy")
                loss = message_data.get("loss")
                self.logger.medium(f"客户端 {client_id} 完成第 {round_id} 轮训练 - 准确率: {accuracy}, 损失: {loss}")
            elif msg_type == "heartbeat":
                # 处理心跳消息
                client_id = message_data.get("client_id")
                timestamp = message_data.get("timestamp")
                self.client_manager.update_client_status(client_id, "online")
                self.logger.shallow(f"收到客户端 {client_id} 的心跳 - 时间: {timestamp}")
            else:
                self.logger.warning(f"未知消息类型: {msg_type}")
        except json.JSONDecodeError:
            self.logger.error("解析客户端消息失败")
        except Exception as e:
            self.logger.error(f"处理客户端消息时出错: {e}")

    async def handle_client_ready(self, message_data: Dict):
        """处理客户端就绪确认消息"""
        try:
            # 直接从字典创建ReadyConfirmationMessage对象
            msg = ReadyConfirmationMessage(
                client_id=message_data.get('client_id'),
                timestamp=message_data.get('timestamp'),
                request_id=message_data.get('request_id')
            )
            
            client_info = self.client_manager.get_client(msg.client_id)
            if not client_info:
                self.logger.error(f"找不到客户端: {msg.client_id}")
                return
            
            # 更新客户端状态为就绪
            self.client_manager.update_client_status(msg.client_id, "ready")
            self.logger.medium(f"客户端 {msg.client_id} 已确认准备就绪")
        except Exception as e:
            self.logger.error(f"处理客户端就绪确认消息失败: {e}")

    async def handle_client_connection(self, websocket: WebSocketServerProtocol):
        """处理客户端连接"""
        self.logger.medium("新客户端连接")
        client_address = websocket.remote_address
        self.logger.deep(f"新客户端连接来自: {client_address}")
        
        try:
            async for message in websocket:
                self.logger.deep("接收到来自客户端的消息，开始处理...")
                await self.handle_client_message(websocket, message)
                self.logger.deep("客户端消息处理完成")
        except ConnectionClosedOK:
            self.logger.medium("客户端连接正常关闭")
            self.logger.deep(f"客户端 {client_address} 连接正常关闭")
        except Exception as e:
            self.logger.error(f"处理客户端连接时出错: {type(e).__name__} - {e}")
            self.logger.deep(f"客户端 {client_address} 连接异常，错误详情: {type(e).__name__} - {e}")
        finally:
            # 连接断开时清理
            self.logger.deep(f"客户端 {client_address} 连接断开，执行清理操作")
            pass

    async def run(self):
        """运行服务器"""
        self.logger.medium(f"启动联邦学习服务器，地址: {self.host}:{self.port}")
        
        # 启动心跳监控
        self.client_manager.start_heartbeat_monitoring()
        
        # 启动WebSocket服务器，设置最大消息大小以处理模型权重传输
        async with serve(self.handle_client_connection, self.host, self.port, max_size=100 * 1024 * 1024) as server:  # 100MB
            self.logger.medium(f"WebSocket服务器已启动，监听 {self.host}:{self.port}")
            
            # 等待服务器
            await server.wait_closed()

    def stop(self):
        """停止服务器"""
        self.logger.medium("停止服务器")
        self.client_manager.cleanup()


# 主程序入口
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="联邦学习服务器")
    parser.add_argument("--host", type=str, default=Config.SERVER_HOST, help="服务器监听地址")
    parser.add_argument("--port", type=int, default=Config.SERVER_PORT, help="服务器监听端口")
    args = parser.parse_args()
    
    server = FederatedClusteringServer(host=args.host, port=args.port)
    
    try:
        asyncio.run(server.run())
    except KeyboardInterrupt:
        print("服务器被用户中断")
        server.stop()
