"""
运输模块
负责运输请求的创建、管理和完成回调
"""

from __future__ import annotations

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum


class TransportPhase(Enum):
    """运输阶段枚举"""
    TO_PICKUP = 0  # 去取货（AGV当前位置 -> 工件位置）
    TO_DROPOFF = 1  # 去送货（工件位置 -> 目标机器位置）


@dataclass
class PathNode:
    """
    路径节点
    表示AGV路径上的一个离散位置节点
    """
    location: int  # 位置ID（机器ID，-1表示仓库）
    arrival_time: float  # 到达该节点的时间
    departure_time: float  # 离开该节点的时间（到达下一个节点的时间）


def plan_path(
    start_location: int,
    end_location: int,
    current_time: float,
    node_duration: float = 0.1
) -> List[PathNode]:
    """
    规划从起始位置到目标位置的路径（生成离散位置节点）
    
    路径生成规则：
    - 如果起点和终点都是机器（>=0）：生成中间所有位置节点（包括起点和终点）
    - 如果起点或终点是仓库（-1）：需要经过仓库，生成两段路径
    
    Args:
        start_location: 起始位置（机器ID，-1表示仓库）
        end_location: 目标位置（机器ID，-1表示仓库）
        current_time: 当前时间
        node_duration: 每个节点的移动时间（默认0.1分钟）
    
    Returns:
        路径节点列表，按顺序排列（不包括起始位置，只包括中间和目标节点）
    """
    path_nodes: List[PathNode] = []
    
    # 如果起始位置和目标位置相同，返回空路径
    if start_location == end_location:
        return path_nodes
    
    time = current_time
    
    # 情况1：起点和终点都是机器（>=0），直接路径
    if start_location >= 0 and end_location >= 0:
        if start_location < end_location:
            # 从左到右：经过 start+1, start+2, ..., end
            for loc in range(start_location + 1, end_location + 1):
                time += node_duration
                path_nodes.append(PathNode(
                    location=loc,
                    arrival_time=time,
                    departure_time=time + node_duration if loc < end_location else time  # 最后一个节点不离开
                ))
        else:  # start_location > end_location
            # 从右到左：经过 start-1, start-2, ..., end
            for loc in range(start_location - 1, end_location - 1, -1):
                time += node_duration
                path_nodes.append(PathNode(
                    location=loc,
                    arrival_time=time,
                    departure_time=time + node_duration if loc > end_location else time  # 最后一个节点不离开
                ))
    
    # 情况2：起点是仓库（-1），终点是机器（>=0）
    elif start_location == -1 and end_location >= 0:
        # 仓库 -> 0 -> 1 -> ... -> end_location
        for loc in range(0, end_location + 1):
            time += node_duration
            path_nodes.append(PathNode(
                location=loc,
                arrival_time=time,
                departure_time=time + node_duration if loc < end_location else time
            ))
    
    # 情况3：起点是机器（>=0），终点是仓库（-1）
    elif start_location >= 0 and end_location == -1:
        # start_location -> start-1 -> ... -> 0 -> -1（仓库）
        for loc in range(start_location - 1, -2, -1):
            time += node_duration
            path_nodes.append(PathNode(
                location=loc,
                arrival_time=time,
                departure_time=time + node_duration if loc > -1 else time  # 到达仓库后不再移动
            ))
    
    # 情况4：起点和终点都是仓库（-1, -1）- 不应该发生，返回空路径
    else:
        return path_nodes
    
    return path_nodes


@dataclass
class TransportRequest:
    """
    运输请求数据结构
    
    表示一个需要运输的任务，包含工件信息、起始位置、目标机器等
    支持离散位置节点的路径规划，防止AGV堵塞
    """
    job_id: int  # 工件ID
    operation_index: int  # 工序索引
    source_location: int  # 起始位置（机器ID，-1表示仓库）
    target_machine_id: int  # 目标机器ID
    priority: float = 1.0  # 优先级
    create_time: float = 0.0  # 创建时间
    assigned_agv_id: Optional[int] = None  # 分配的AGV ID（如果已分配）
    transport_start_time: Optional[float] = None  # 运输开始时间
    transport_end_time: Optional[float] = None  # 运输结束时间（预计）
    status: str = "pending"  # 状态："pending", "assigned", "transporting", "completed", "failed", "cancelled"
    phase: TransportPhase = TransportPhase.TO_PICKUP  # 当前运输阶段
    pickup_end_time: Optional[float] = None  # 第一段完成时间（到达工件位置）
    dropoff_end_time: Optional[float] = None  # 第二段完成时间（到达目标机器）
    fail_reason: Optional[str] = None  # 失败原因（如果status="failed"）
    cancel_reason: Optional[str] = None  # 取消原因（如果status="cancelled"）
    
    # 路径节点列表（新增）
    path_nodes: List[PathNode] = field(default_factory=list)  # 完整的路径节点列表
    current_path_index: int = 0  # 当前路径节点索引
    reserved_locations: List[int] = field(default_factory=list)  # 已预留的位置列表
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "job_id": self.job_id,
            "operation_index": self.operation_index,
            "source_location": self.source_location,
            "target_machine_id": self.target_machine_id,
            "priority": self.priority,
            "create_time": self.create_time,
            "assigned_agv_id": self.assigned_agv_id,
            "transport_start_time": self.transport_start_time,
            "transport_end_time": self.transport_end_time,
            "status": self.status,
            "phase": self.phase.value if isinstance(self.phase, TransportPhase) else self.phase,
            "pickup_end_time": self.pickup_end_time,
            "dropoff_end_time": self.dropoff_end_time,
            "path_nodes": [
                {
                    "location": node.location,
                    "arrival_time": node.arrival_time,
                    "departure_time": node.departure_time
                }
                for node in self.path_nodes
            ],
            "current_path_index": self.current_path_index,
            "reserved_locations": self.reserved_locations
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TransportRequest:
        """从字典创建TransportRequest"""
        # 解析路径节点
        path_nodes = []
        if "path_nodes" in data and data["path_nodes"]:
            for node_data in data["path_nodes"]:
                path_nodes.append(PathNode(
                    location=node_data["location"],
                    arrival_time=node_data["arrival_time"],
                    departure_time=node_data["departure_time"]
                ))
        
        # 解析阶段枚举
        phase_value = data.get("phase", TransportPhase.TO_PICKUP.value)
        if isinstance(phase_value, int):
            phase = TransportPhase(phase_value)
        elif isinstance(phase_value, TransportPhase):
            phase = phase_value
        else:
            phase = TransportPhase.TO_PICKUP
        
        return cls(
            job_id=data["job_id"],
            operation_index=data["operation_index"],
            source_location=data["source_location"],
            target_machine_id=data["target_machine_id"],
            priority=data.get("priority", 1.0),
            create_time=data.get("create_time", 0.0),
            assigned_agv_id=data.get("assigned_agv_id"),
            transport_start_time=data.get("transport_start_time"),
            transport_end_time=data.get("transport_end_time"),
            status=data.get("status", "pending"),
            phase=phase,
            pickup_end_time=data.get("pickup_end_time"),
            dropoff_end_time=data.get("dropoff_end_time"),
            path_nodes=path_nodes,
            current_path_index=data.get("current_path_index", 0),
            reserved_locations=data.get("reserved_locations", [])
        )
    
    def fail(self, reason: str = ""):
        """
        标记运输请求为失败
        
        核心原则：Transport 只能汇报结果，不能决定重试
        
        Args:
            reason: 失败原因
            
        仅此而已：
        - ✅ 标记状态为 "failed"
        - ✅ 记录失败原因
        
        ❌ 不改 job.status
        ❌ 不回退 WAITING
        ❌ 不放回 TaskPool
        
        失败处理由调度层（execute_allocation_plan、TaskPool 或 handle_failed_requests）负责
        """
        self.status = "failed"
        self.transport_end_time = None  # 失败时没有完成时间
        self.fail_reason = reason  # 记录失败原因
    
    def cancel(self, reason: str = ""):
        """
        取消运输请求
        
        核心原则：Transport 只能汇报结果，不能决定重试
        
        Args:
            reason: 取消原因
            
        仅此而已：
        - ✅ 标记状态为 "cancelled"
        - ✅ 记录取消原因
        
        ❌ 不改 job.status
        ❌ 不回退 WAITING
        ❌ 不放回 TaskPool
        
        取消处理由调度层（execute_allocation_plan、TaskPool 或 handle_failed_requests）负责
        """
        self.status = "cancelled"
        self.transport_end_time = None  # 取消时没有完成时间
        self.cancel_reason = reason  # 记录取消原因


class TransportRequestFactory:
    """
    运输请求工厂
    
    职责：
    - 创建运输请求
    - 设置工件状态为TRANSPORT_PENDING（唯一写入者）
    
    原则：TRANSPORT_PENDING的唯一写入者是TransportRequestFactory
    execute_allocation_plan只是触发者，不直接设置状态
    """
    
    @staticmethod
    def create_transport_request(
        job,
        operation_index: int,
        source_location: int,
        target_machine_id: int,
        priority: float,
        create_time: float,
        transport_queue: 'TransportQueue',
        set_job_status_callback
    ) -> Optional[TransportRequest]:
        """
        创建运输请求并设置工件状态（原子操作）
        
        原则4：任何 job.status = TRANSPORT_PENDING 的设置，必须与一个"可追踪的 TransportRequest"原子绑定
        如果系统中找不到该 job 对应的 active TransportRequest，那么这个 job 就绝对不能是 TRANSPORT_PENDING
        
        Args:
            job: 工件对象
            operation_index: 工序索引
            source_location: 起始位置
            target_machine_id: 目标机器ID
            priority: 优先级
            create_time: 创建时间
            transport_queue: 运输队列
            set_job_status_callback: 状态设置回调函数（env._set_job_status_transport_pending）
            
        Returns:
            创建的运输请求（成功时），None（失败时）
        """
        # 创建运输请求
        transport_request = TransportRequest(
            job_id=job.id,
            operation_index=operation_index,
            source_location=source_location,
            target_machine_id=target_machine_id,
            priority=priority,
            create_time=create_time
        )
        
        # 添加到运输队列（如果失败，返回None，不设置状态）
        success = transport_queue.add_request(transport_request)
        if not success:
            print(f"[TransportDebug] t={create_time:.2f}, req=J{transport_request.job_id}O{transport_request.operation_index}, 创建请求失败（无法添加到队列）")
            return None
        
        # 原则：TRANSPORT_PENDING的唯一写入者是TransportRequestFactory
        # 只有在成功创建请求后才设置工件状态为TRANSPORT_PENDING（等待AGV接单）
        # 这确保了状态与请求的原子绑定
        set_job_status_callback(job)
        
        # 关键约束：这里只记录运输请求的工序索引
        # 工序索引从 get_next_collectable_operation 获取，不依赖已移除的 current_operation 字段
        
        print(f"[TransportDebug] t={create_time:.2f}, req=J{transport_request.job_id}O{transport_request.operation_index}, phase={transport_request.phase.name}, status={transport_request.status}, 创建请求（状态已设置为TRANSPORT_PENDING）")
        
        return transport_request


class TransportQueue:
    """
    运输任务队列（运输任务池）
    管理所有待处理和进行中的运输请求
    """
    
    def __init__(self):
        """初始化运输队列"""
        self.pending_requests: List[TransportRequest] = []  # 待分配的运输请求
        self.active_requests: List[TransportRequest] = []  # 正在运输的请求
        self.completed_requests: List[TransportRequest] = []  # 已完成的请求
        self.failed_requests: List[TransportRequest] = []  # 失败的请求
        self.cancelled_requests: List[TransportRequest] = []  # 取消的请求
    
    def add_request(self, request: TransportRequest) -> bool:
        """
        添加运输请求到队列
        
        Args:
            request: 运输请求
            
        Returns:
            是否成功添加
        """
        self.pending_requests.append(request)
        return True
    
    def assign_agv(self, request: TransportRequest, agv_id: int, start_time: float, end_time: float) -> bool:
        """
        为运输请求分配AGV
        
        Args:
            request: 运输请求
            agv_id: AGV ID
            start_time: 运输开始时间
            end_time: 运输结束时间
            
        Returns:
            是否成功分配
        """
        if request not in self.pending_requests:
            return False
        
        # 更新请求状态
        request.assigned_agv_id = agv_id
        request.transport_start_time = start_time
        request.transport_end_time = end_time
        request.status = "assigned"
        
        # 移动到活跃列表
        self.pending_requests.remove(request)
        self.active_requests.append(request)
        
        return True
    
    def start_transport(self, request: TransportRequest) -> bool:
        """
        开始运输（AGV开始移动）
        
        Args:
            request: 运输请求
            
        Returns:
            是否成功开始
        """
        if request not in self.active_requests:
            return False
        
        request.status = "transporting"
        print(f"[TransportDebug] t={request.transport_start_time:.2f}, req=J{request.job_id}O{request.operation_index}, phase={request.phase.name}, status={request.status}, 开始运输")
        return True
    
    def complete_transport(self, request: TransportRequest) -> bool:
        """
        完成运输
        
        Args:
            request: 运输请求
            
        Returns:
            是否成功完成
        """
        if request not in self.active_requests:
            return False
        
        request.status = "completed"
        
        # 移动到完成列表
        self.active_requests.remove(request)
        self.completed_requests.append(request)
        
        print(f"[TransportDebug] t={request.transport_end_time:.2f}, req=J{request.job_id}O{request.operation_index}, phase={request.phase.name}, status={request.status}, 完成运输")
        return True
    
    def get_pending_requests(self) -> List[TransportRequest]:
        """获取待分配的运输请求列表"""
        return self.pending_requests.copy()
    
    def get_active_requests(self) -> List[TransportRequest]:
        """获取正在运输的请求列表"""
        return self.active_requests.copy()
    
    def has_active_request_for_job(self, job_id: int, operation_index: Optional[int] = None) -> bool:
        """
        检查是否有该工件的活跃运输请求（pending 或 active）
        
        原则4：任何 job.status = TRANSPORT_PENDING 的设置，必须与一个"可追踪的 TransportRequest"原子绑定
        
        Args:
            job_id: 工件ID
            operation_index: 工序索引（可选，如果提供则精确匹配）
            
        Returns:
            是否存在活跃请求
        """
        all_requests = self.pending_requests + self.active_requests
        for req in all_requests:
            if req.job_id == job_id:
                if operation_index is None or req.operation_index == operation_index:
                    return True
        return False
    
    def remove_request(self, request: TransportRequest) -> bool:
        """
        移除运输请求（用于取消等情况）
        
        Args:
            request: 运输请求
            
        Returns:
            是否成功移除
        """
        removed = False
        if request in self.pending_requests:
            self.pending_requests.remove(request)
            removed = True
        if request in self.active_requests:
            self.active_requests.remove(request)
            removed = True
        return removed
    
    def cleanup_failed_or_cancelled(self) -> Tuple[List[TransportRequest], List[TransportRequest]]:
        """
        清理失败或取消的运输请求
        
        生命周期闭环：从pending_requests和active_requests中移除failed/cancelled请求
        并将其移动到对应的列表中，由上层系统决定如何处理（是否重试、是否返回TaskPool等）
        
        Returns:
            (failed_requests, cancelled_requests) 元组
        """
        # 从pending_requests中清理
        failed_from_pending = [req for req in self.pending_requests if req.status in ("failed", "cancelled")]
        for req in failed_from_pending:
            self.pending_requests.remove(req)
            if req.status == "failed":
                self.failed_requests.append(req)
            elif req.status == "cancelled":
                self.cancelled_requests.append(req)
        
        # 从active_requests中清理
        failed_from_active = [req for req in self.active_requests if req.status in ("failed", "cancelled")]
        for req in failed_from_active:
            self.active_requests.remove(req)
            if req.status == "failed":
                self.failed_requests.append(req)
            elif req.status == "cancelled":
                self.cancelled_requests.append(req)
        
        return failed_from_pending + [r for r in failed_from_active if r.status == "failed"], \
               [r for r in failed_from_pending if r.status == "cancelled"] + [r for r in failed_from_active if r.status == "cancelled"]
    
    def get_request_by_job_id(self, job_id: int) -> Optional[TransportRequest]:
        """
        根据工件ID查找运输请求
        
        Args:
            job_id: 工件ID
            
        Returns:
            运输请求，如果不存在则返回None
        """
        for request in self.pending_requests + self.active_requests:
            if request.job_id == job_id:
                return request
        return None

