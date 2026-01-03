"""
联邦学习系统服务端任务调度模块
提供服务端特定的任务调度功能
"""
import asyncio
import logging
from datetime import datetime, timedelta
from typing import Callable, Any, Dict, List, Optional
from dataclasses import dataclass


@dataclass
class ScheduledTask:
    """调度任务数据类"""
    task_id: str
    func: Callable
    args: tuple
    kwargs: dict
    schedule_time: datetime
    interval: Optional[timedelta] = None  # 重复执行间隔
    repeat: bool = False  # 是否重复执行
    client_id: Optional[str] = None  # 特定客户端任务


class ServerTaskScheduler:
    """服务端任务调度器"""
    
    def __init__(self, logger: logging.Logger = None):
        self.logger = logger or logging.getLogger("ServerTaskScheduler")
        self.scheduled_tasks: Dict[str, ScheduledTask] = {}
        self.running_tasks: Dict[str, asyncio.Task] = {}
        self.is_running = False

    def schedule_once(self, task_id: str, func: Callable, schedule_time: datetime, client_id: str = None, *args, **kwargs) -> bool:
        """安排一次性任务"""
        if task_id in self.scheduled_tasks:
            self.logger.warning(f"任务 {task_id} 已存在，无法重复添加")
            return False
        
        task = ScheduledTask(
            task_id=task_id,
            func=func,
            args=args,
            kwargs=kwargs,
            schedule_time=schedule_time,
            client_id=client_id
        )
        self.scheduled_tasks[task_id] = task
        self.logger.info(f"已安排一次性任务 {task_id} 在 {schedule_time} 执行" + (f" (客户端: {client_id})" if client_id else ""))
        return True

    def schedule_repeating(self, task_id: str, func: Callable, interval: timedelta, client_id: str = None, *args, **kwargs) -> bool:
        """安排重复任务"""
        if task_id in self.scheduled_tasks:
            self.logger.warning(f"任务 {task_id} 已存在，无法重复添加")
            return False
        
        task = ScheduledTask(
            task_id=task_id,
            func=func,
            args=args,
            kwargs=kwargs,
            schedule_time=datetime.now() + interval,
            interval=interval,
            repeat=True,
            client_id=client_id
        )
        self.scheduled_tasks[task_id] = task
        self.logger.info(f"已安排重复任务 {task_id} 每 {interval} 执行一次" + (f" (客户端: {client_id})" if client_id else ""))
        return True

    def schedule_federated_round(self, round_id: int, func: Callable, schedule_time: datetime, *args, **kwargs) -> bool:
        """安排联邦训练轮次"""
        task_id = f"federated_round_{round_id}"
        return self.schedule_once(task_id, func, schedule_time, *args, **kwargs)

    def schedule_client_sync(self, client_id: str, func: Callable, interval: timedelta, *args, **kwargs) -> bool:
        """安排客户端同步任务"""
        task_id = f"client_sync_{client_id}"
        return self.schedule_repeating(task_id, func, interval, client_id, *args, **kwargs)

    def cancel_task(self, task_id: str) -> bool:
        """取消任务"""
        if task_id in self.scheduled_tasks:
            del self.scheduled_tasks[task_id]
            self.logger.info(f"已取消任务 {task_id}")
            return True
        elif task_id in self.running_tasks:
            self.running_tasks[task_id].cancel()
            del self.running_tasks[task_id]
            self.logger.info(f"已取消运行中的任务 {task_id}")
            return True
        else:
            self.logger.warning(f"未找到任务 {task_id}")
            return False

    async def run_scheduled_tasks(self):
        """运行调度的任务"""
        self.is_running = True
        while self.is_running:
            current_time = datetime.now()
            tasks_to_run = []
            
            # 查找需要执行的任务
            for task_id, task in list(self.scheduled_tasks.items()):
                if current_time >= task.schedule_time:
                    tasks_to_run.append(task)
                    # 如果不是重复任务，则移除
                    if not task.repeat:
                        del self.scheduled_tasks[task_id]
                    else:
                        # 更新下次执行时间
                        task.schedule_time = current_time + task.interval
            
            # 执行任务
            for task in tasks_to_run:
                self.logger.info(f"执行任务 {task.task_id}" + (f" (客户端: {task.client_id})" if task.client_id else ""))
                try:
                    if asyncio.iscoroutinefunction(task.func):
                        result = await task.func(*task.args, **task.kwargs)
                    else:
                        result = task.func(*task.args, **task.kwargs)
                    self.logger.info(f"任务 {task.task_id} 执行完成")
                except Exception as e:
                    self.logger.error(f"任务 {task.task_id} 执行失败: {e}")
            
            # 等待一段时间再检查
            await asyncio.sleep(1)

    def stop(self):
        """停止调度器"""
        self.is_running = False
        # 取消所有运行中的任务
        for task in self.running_tasks.values():
            task.cancel()
        self.running_tasks.clear()
        self.logger.info("任务调度器已停止")