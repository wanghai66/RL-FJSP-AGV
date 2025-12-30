"""
任务池与任务动作骨架
用于阶段2的 Task Selection / Machine Selection 架构
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from flexible_shop_environment import JobStatus


@dataclass
class TaskAction:
    """
    Task Selection Agent 的输出动作

    Attributes:
        job_id: 目标工件ID
        operation_index: 目标工序索引
        priority: 优先级（越大越先释放）
        release_time: 任务被加入任务池的时间戳
        metadata: 额外信息（可存放工序类型、预计加工时间等）
    """

    job_id: Optional[int]
    operation_index: Optional[int]
    priority: float = 0.0
    release_time: float = 0.0
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        """初始化后处理"""
        if self.metadata is None:
            self.metadata = {}
    metadata: Dict[str, Any] = field(default_factory=dict)


class TaskPool:
    """
    任务池（可行动作生成器）
    
    角色：只负责合法性检查、去重、状态跟踪
    - 接收从环境中收集的可用工件任务
    - 提供查询接口供 Task Agent 主动查询
    - Task Agent 决定何时释放、释放哪个任务
    
    不再负责：
    - 决定何时释放（由 Agent 决定）
    - 决定释放哪些任务（由 Agent 决定）
    - 决定释放多少任务（由 Agent 决定）
    """

    def __init__(
        self,
        *,
        max_pool_size: int = 50
    ) -> None:
        """
        Args:
            max_pool_size: 任务池上限，超过时采用先进先出策略
        """
        self.max_pool_size = max_pool_size
        self._pending_tasks: List[TaskAction] = []

    # ------------------------------------------------------------------
    # 基础操作
    # ------------------------------------------------------------------
    def add_task(self, task_action: TaskAction, job_getter: Optional[callable] = None) -> None:
        """
        将任务放入任务池
        
        缺失3：TaskAgent 绝对不允许在 TRANSPORT_PENDING 时看到任务
        如果 job.status != WAITING，不生成 TaskAction
        
        Args:
            task_action: 任务动作
            job_getter: 获取工件对象的函数（可选，用于验证工件状态）
        
        改进点：
        1. 任务去重：避免重复添加相同的任务（相同的job_id和operation_index）
        2. 基于优先级的移除：移除优先级最低的任务，而不是最旧的任务
        3. 状态验证：只接受 WAITING 状态的任务
        """
        if task_action is None:
            return
        
        # 缺失3：验证工件状态，只接受 WAITING 状态的任务
        if job_getter is not None:
            try:
                job = job_getter(task_action.job_id)
                if job is not None and job.status.value != "waiting":
                    # 工件状态不是 WAITING，拒绝添加到任务池
                    # 防止 TRANSPORT_PENDING 状态的任务被 TaskAgent 看到
                    return
            except (AttributeError, KeyError, IndexError):
                # 无法获取工件对象，跳过验证（防御性编程）
                pass

        # 1. 任务去重：检查是否已存在相同的任务（相同的job_id和operation_index）
        existing_task = next(
            (t for t in self._pending_tasks 
             if t.job_id == task_action.job_id 
             and t.operation_index == task_action.operation_index),
            None
        )
        
        if existing_task:
            # 如果已存在，更新优先级（取较大值）和释放时间（取较小值）
            existing_task.priority = max(existing_task.priority, task_action.priority)
            existing_task.release_time = min(existing_task.release_time, task_action.release_time)
            return  # 不重复添加
        
        # 注意：不再自动移除同一工件的旧任务
        # 让 Agent 决定是否保留旧任务，这样可以保留 Agent 的历史决策痕迹
        # 如果确实需要去重，可以在 Agent 层面处理

        # 2. 如果任务池已满，使用基于优先级的移除策略
        if len(self._pending_tasks) >= self.max_pool_size:
            # 找到优先级最低的任务（如果优先级相同，选择最旧的）
            min_priority_task = min(
                self._pending_tasks, 
                key=lambda t: (t.priority, t.release_time)
            )
            self._pending_tasks.remove(min_priority_task)

        # 3. 添加新任务
        self._pending_tasks.append(task_action)

    def get_available_tasks(self, 
                           current_time: float,
                           *,
                           idle_machines: Optional[set] = None,
                           candidate_machines_getter: Optional[callable] = None,
                           job_getter: Optional[callable] = None) -> List[TaskAction]:
        """
        获取可用的任务列表（供 Task Agent 查询）
        
        核心思想：TaskPool 永远只包含"尚未被消费的任务"
        任务一旦被消费（生成运输请求成功）就会被移除，所以不需要 filter_released
        
        Args:
            current_time: 当前时间
            idle_machines: 空闲机器集合（可选，用于可行性检查）
            candidate_machines_getter: 获取任务候选机器的函数（可选，用于可行性检查）
            job_getter: 获取工件对象的函数（可选，用于状态验证）
            
        Returns:
            可用的任务列表（工件状态为 WAITING 的任务）
            
        说明：
            - 这是"可行动作生成器"的核心接口
            - Task Agent 主动调用此方法查询可用任务
            - Task Agent 决定何时调用、选择哪个任务
            - 只返回 WAITING 状态的任务，防止同一工序被重复释放
        """
        # TaskPool 中所有任务都是未消费的，直接使用
        available = list(self._pending_tasks)
        
        # 过滤非 WAITING 状态的任务
        # 确保 TaskAgent 不会看到 TRANSPORT_PENDING 状态的任务
        if job_getter is not None:
            # 调试：打印所有任务对应的工件状态
            for task in self._pending_tasks:
                job = job_getter(task.job_id)
                print(
                    f"[TaskPoolDebug] task J{task.job_id} "
                    f"job_status={job.status if job else None}"
                )
            
            filtered_by_status = []
            for task in available:
                try:
                    job = job_getter(task.job_id)
                    if job is not None:
                        # 只返回 WAITING 状态的任务
                        # 修复：使用枚举比较而不是字符串比较
                        from flexible_shop_environment import JobStatus
                        if job.status == JobStatus.WAITING:
                            filtered_by_status.append(task)
                        else:
                            print(f"[AvailCheck] J{job.id} 状态不是 WAITING (当前: {job.status.value})，已过滤")
                except (AttributeError, KeyError, IndexError) as e:
                    # 无法获取工件对象，保留任务（防御性编程）
                    print(f"[AvailCheck] 获取工件 J{task.job_id} 失败: {e}")
                    filtered_by_status.append(task)
            available = filtered_by_status
            print(f"[TaskPoolFilter] 总任务数={len(self._pending_tasks)}, WAITING状态任务数={len(available)}")
        
        # 可选的可行性检查：如果提供了空闲机器和候选机器获取器
        # 只返回候选机器中有空闲机器的任务（作为 Action Mask）
        if idle_machines is not None and candidate_machines_getter is not None:
            filtered = []
            for task in available:
                try:
                    candidate_machines = candidate_machines_getter(task)
                    if candidate_machines and any(mid in idle_machines for mid in candidate_machines):
                        filtered.append(task)
                except Exception:
                    continue
            available = filtered
        
        return available
    
    def get_task_by_id(self, job_id: int, operation_index: int) -> Optional[TaskAction]:
        """
        根据任务ID获取任务
        
        Args:
            job_id: 工件ID
            operation_index: 工序索引
            
        Returns:
            任务对象，如果不存在则返回None
        """
        return next(
            (t for t in self._pending_tasks 
             if t.job_id == job_id and t.operation_index == operation_index),
            None
        )
    
    def remove_task(self, task: TaskAction) -> bool:
        """
        移除任务（任务一旦被消费就移除）
        
        核心思想：released=True 的任务 = 生命周期结束，必须移除
        TaskPool 永远只包含"尚未被消费的任务"
        
        Args:
            task: 要移除的任务
            
        Returns:
            是否成功移除
        """
        if task is None:
            return False
        
        original_count = len(self._pending_tasks)
        self._pending_tasks = [
            t for t in self._pending_tasks 
            if not (t.job_id == task.job_id 
                    and t.operation_index == task.operation_index)
        ]
        removed = len(self._pending_tasks) < original_count
        if removed:
            print(f"[TaskPool] 移除任务 J{task.job_id}O{task.operation_index}（任务已被消费）")
        return removed

    def snapshot(self) -> List[TaskAction]:
        """返回任务池快照（用于监控/调试）"""
        return list(self._pending_tasks)

    def pending_count(self) -> int:
        """
        返回任务池中待处理的任务数量
        
        说明：
            - 这是"任务池待处理(pending_tasks)"的定义位置
            - 返回任务池中所有待处理任务的数量（尚未被消费的任务）
            - 这些任务存储在_task_pool._pending_tasks列表中
            - 任务一旦被消费（生成运输请求成功），会从任务池中移除，不再计入此数量
            - 核心思想：TaskPool 永远只包含"尚未被消费的任务"
        """
        return len(self._pending_tasks)

    
    def mark_task_executed(self, task_action: TaskAction) -> None:
        """
        标记任务已执行，从任务池中移除（兼容性方法，内部调用 remove_task）
        
        Args:
            task_action: 已执行的任务
        """
        self.remove_task(task_action)
    
    def remove_job_tasks(self, job_id: int) -> int:
        """
        移除指定工件的所有任务（用于工件取消或完成时清理）
        
        Args:
            job_id: 要移除的工件ID
            
        Returns:
            移除的任务数量
        """
        original_count = len(self._pending_tasks)
        self._pending_tasks = [
            t for t in self._pending_tasks 
            if t.job_id != job_id
        ]
        removed_count = original_count - len(self._pending_tasks)
        return removed_count
    
    def cleanup_invalid_tasks(self, valid_job_ids: set) -> int:
        """
        清理无效任务（工件已不存在、已取消或已完成的任务）
        
        Args:
            valid_job_ids: 有效的工件ID集合（包括等待和处理中的工件）
            
        Returns:
            清理的任务数量
        """
        original_count = len(self._pending_tasks)
        self._pending_tasks = [
            t for t in self._pending_tasks 
            if t.job_id in valid_job_ids
        ]
        cleaned_count = original_count - len(self._pending_tasks)
        return cleaned_count
    
    def cleanup_non_waiting_tasks(self, waiting_job_ids: set) -> int:
        """
        清理非 WAITING 状态工件的任务
        
        关键修复：READY、TRANSPORT_PENDING、TRANSPORTING 状态的工件不应在 TaskPool 中有任务
        因为这些状态的工件已经进入运输或加工流程，应该由 Machine 层处理
        
        Args:
            waiting_job_ids: WAITING 状态的工件ID集合
            
        Returns:
            清理的任务数量
        """
        original_count = len(self._pending_tasks)
        self._pending_tasks = [
            t for t in self._pending_tasks 
            if t.job_id in waiting_job_ids
        ]
        cleaned_count = original_count - len(self._pending_tasks)
        return cleaned_count


