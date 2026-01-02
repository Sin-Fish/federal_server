"""
联邦学习系统服务端模型聚合模块
负责聚合来自多个客户端的模型更新
"""
import numpy as np
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import logging
from collections import defaultdict


@dataclass
class AggregationResult:
    """聚合结果数据类"""
    aggregated_weights: Dict[str, List[float]]
    metrics: Dict[str, float]  # 包含准确率、损失等指标的聚合结果


class ModelAggregator:
    """模型聚合器，负责聚合来自多个客户端的模型更新"""
    
    def __init__(self, logger: logging.Logger = None):
        self.logger = logger or logging.getLogger("ModelAggregator")
    
    def aggregate_weights(
        self, 
        client_weights: List[Dict[str, List[float]]], 
        client_sample_counts: List[int]
    ) -> Dict[str, List[float]]:
        """使用加权平均聚合客户端权重"""
        if not client_weights or not client_sample_counts:
            return {}
        
        if len(client_weights) != len(client_sample_counts):
            raise ValueError("客户端权重数量与样本数量不匹配")
        
        # 计算总样本数
        total_samples = sum(client_sample_counts)
        if total_samples == 0:
            self.logger.warning("总样本数为0，无法进行聚合")
            return {}
        
        # 计算聚合权重
        aggregated_weights = {}
        
        # 假设所有客户端的权重结构相同
        for key in client_weights[0].keys():
            # 初始化聚合后的权重数组
            aggregated_array = np.zeros_like(np.array(client_weights[0][key]))
            
            # 按样本数量加权聚合
            for i, weights in enumerate(client_weights):
                weight_array = np.array(weights[key])
                weight_factor = client_sample_counts[i] / total_samples
                aggregated_array += weight_array * weight_factor
            
            aggregated_weights[key] = aggregated_array.tolist()
        
        self.logger.info(f"成功聚合了 {len(client_weights)} 个客户端的权重")
        return aggregated_weights
    
    def aggregate_metrics(
        self, 
        client_metrics: List[Dict[str, float]], 
        client_sample_counts: List[int]
    ) -> Dict[str, float]:
        """聚合客户端指标（如准确率、损失等）"""
        if not client_metrics or not client_sample_counts:
            return {}
        
        if len(client_metrics) != len(client_sample_counts):
            raise ValueError("客户端指标数量与样本数量不匹配")
        
        total_samples = sum(client_sample_counts)
        if total_samples == 0:
            return {}
        
        aggregated_metrics = {}
        
        # 获取所有可能的指标名称
        all_metric_names = set()
        for metric_dict in client_metrics:
            all_metric_names.update(metric_dict.keys())
        
        # 按样本数量加权计算每个指标
        for metric_name in all_metric_names:
            weighted_sum = 0.0
            for i, metrics in enumerate(client_metrics):
                if metric_name in metrics:
                    weight_factor = client_sample_counts[i] / total_samples
                    weighted_sum += metrics[metric_name] * weight_factor
            
            aggregated_metrics[metric_name] = weighted_sum
        
        return aggregated_metrics
    
    def compute_federated_prototypes(
        self, 
        client_prototypes: List[np.ndarray], 
        client_sample_counts: List[int]
    ) -> np.ndarray:
        """计算联邦原型，对客户端上传的原型进行聚合"""
        if not client_prototypes or not client_sample_counts:
            return np.array([])
        
        if len(client_prototypes) != len(client_sample_counts):
            raise ValueError("客户端原型数量与样本数量不匹配")
        
        # 确保所有客户端原型具有相同的形状
        prototype_shape = client_prototypes[0].shape
        for i, proto in enumerate(client_prototypes):
            if proto.shape != prototype_shape:
                raise ValueError(f"客户端 {i} 的原型形状 {proto.shape} 与第一个客户端的原型形状 {prototype_shape} 不匹配")
        
        # 计算总样本数
        total_samples = sum(client_sample_counts)
        if total_samples == 0:
            self.logger.warning("总样本数为0，无法聚合原型")
            return np.array([])
        
        # 按样本数量加权聚合原型
        aggregated_prototypes = np.zeros(prototype_shape)
        for i, prototype in enumerate(client_prototypes):
            weight_factor = client_sample_counts[i] / total_samples
            aggregated_prototypes += prototype * weight_factor
        
        self.logger.info(f"成功聚合了 {len(client_prototypes)} 个客户端的 {prototype_shape[0]} 个原型")
        return aggregated_prototypes