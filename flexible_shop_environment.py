"""
动态柔性车间机器调度环境
支持工件动态增减、机器故障等突发情况
"""

import numpy as np
import random
import json
import os
from typing import List, Dict, Tuple, Optional, TYPE_CHECKING
from dataclasses import dataclass
from enum import Enum
import copy

if TYPE_CHECKING:
    from transport_module import TransportRequest

class JobStatus(Enum):
    """
    工件状态枚举
    
    说明：
        - WAITING: 等待状态，工件还没有开始加工，等待被分配到机器
        - TRANSPORT_PENDING: 已生成运输请求，等待被AGV接单
        - TRANSPORTING: AGV完成取件，正在运输中
        - READY: 已到指定加工的机器，等待被机器加工
        - PROCESSING: 加工中，工件正在机器上加工
        - COMPLETED: 已完成，工件的所有工序都已完成
        - FAILED: 失败，工件因某种原因失败（如机器故障）
        
    注意：
        - waiting_jobs (等待工件数) 的定义：从env.jobs中筛选status == JobStatus.WAITING的工件
        - 这些工件还没有开始加工，等待被分配到机器
        - TRANSPORT_PENDING: 运输请求已创建，等待AGV接单
        - TRANSPORTING: AGV完成取件，正在运输到目标机器
        - 可以通过 transport_queue.active_requests 判断工件是否正在运输
    """
    WAITING = "waiting" #等待
    TRANSPORT_PENDING = "transport_pending" #运输请求已生成，等待AGV接单
    TRANSPORTING = "transporting" #被运输（AGV完成取件，正在运输中）
    READY = "ready" #已到位，可被机器开工
    PROCESSING = "processing" #加工中
    COMPLETED = "completed" #已完成
    FAILED = "failed" #失败


# Job状态合法跃迁表
# 定义每个状态可以转换到哪些状态
JOB_STATE_TRANSITIONS = {
    JobStatus.WAITING: {JobStatus.TRANSPORT_PENDING},

    JobStatus.TRANSPORT_PENDING: {
        JobStatus.TRANSPORTING,
        JobStatus.READY,  # 零距离运输：运输时间为0，直接跳到READY
        JobStatus.FAILED,  
        # 注意：READY仍然只能由TransportRequest产生，不是跳过运输，而是"运输时间为0"
    },
    JobStatus.TRANSPORTING: {
        JobStatus.READY,
        JobStatus.FAILED
        },  
    JobStatus.READY: {JobStatus.PROCESSING},
    JobStatus.PROCESSING: {
        JobStatus.WAITING, 
        JobStatus.COMPLETED,
        JobStatus.FAILED
    },
    JobStatus.COMPLETED: set(),  # 完成状态不能再转换
    JobStatus.FAILED: {JobStatus.WAITING},  # 失败状态可以转变为等待状态
}

class MachineStatus(Enum):
    """机器状态枚举"""
    IDLE = "idle" #空闲
    BUSY = "busy" #忙碌
    BROKEN = "broken" #故障
    MAINTENANCE = "maintenance" #维护


# Machine状态合法跃迁表
# 定义每个状态可以转换到哪些状态
MACHINE_STATE_TRANSITIONS = {
    MachineStatus.IDLE: {
        MachineStatus.BUSY,        # 开始加工
        MachineStatus.BROKEN,      # 机器故障
        MachineStatus.MAINTENANCE, # 直接进入维护（不常见，但可能）
    },
    MachineStatus.BUSY: {
        MachineStatus.IDLE,        # 加工完成
        MachineStatus.BROKEN,      # 加工中故障
        MachineStatus.MAINTENANCE, # 加工中进入维护（不常见）
    },
    MachineStatus.BROKEN: {
        MachineStatus.MAINTENANCE, # 开始修复
        MachineStatus.IDLE,        # 直接修复完成（零时间修复）
    },
    MachineStatus.MAINTENANCE: {
        MachineStatus.IDLE,        # 维护完成
        MachineStatus.BROKEN,      # 维护中再次故障（不常见）
    },
}

class AGVStatus(Enum):
    """AGV状态枚举"""
    IDLE = "idle"  # 空闲
    BUSY = "busy"  # 忙碌

@dataclass
class AGV:
    """AGV类"""
    id: int  # AGV ID
    status: AGVStatus = AGVStatus.IDLE  # AGV状态
    # 🔥 改动3：显式区分"预测状态"和"已完成状态"
    # current_location: 当前位置（机器ID，-1表示仓库）
    #   - 已完成状态：AGV实际所在位置（上一个任务的终点）
    #   - 预测状态：在commit阶段，可能被设置为下一个任务的终点（预测位置）
    #   语义：在决策阶段，这是"已完成位置"；在commit阶段，可能被更新为"预测位置"
    current_location: int = -1  # 当前位置（机器ID，-1表示仓库）
    # available_time: 可用时间（AGV可以开始新任务的时间）
    #   - 已完成状态：上一个任务的实际完成时间
    #   - 预测状态：在commit阶段，可能被设置为下一个任务的预测完成时间
    #   语义：在决策阶段，这是"已完成时间"；在commit阶段，可能被更新为"预测时间"
    available_time: float = 0.0  # 可用时间（AGV可以开始新任务的时间）
    current_request: Optional['TransportRequest'] = None  # 当前运输请求（如果正在运输，运行时导入TransportRequest）
    # 🔥 两阶段提交：锁定状态
    is_locked: bool = False  # 是否被锁定（在同一时间步内，防止重复分配）
    
    """
    核心原则：
    - 所有运输时间都从 current_location 和 available_time 推导
    - 不允许"瞬移"：AGV 必须从 current_location 和 available_time 开始移动
    - 不允许并行：AGV 一次只能处理一个运输请求
    
    🔥 改动3：状态语义说明
    - current_location 和 available_time 在决策阶段表示"已完成状态"
    - 在commit阶段可能被更新为"预测状态"（下一个任务的终点和时间）
    """

@dataclass
class Job:
    """工件类"""
    id: int #工件ID
    operations: List[Dict]  # 工序列表，每个工序包含机器要求和处理时间
    # 🔥 修复1：current_operation 的唯一合法更新点
    # current_operation 表示当前正在处理的工序索引（从0开始）
    # 唯一合法更新点：_complete_operation() 中，且只能在 _advance_machine_states() 中被调用
    current_operation: int = 0  # 当前正在处理的工序索引
    status: JobStatus = JobStatus.WAITING #工件状态
    arrival_time: float = 0.0 #到达时间
    start_time: Optional[float] = None #开始时间
    completion_time: Optional[float] = None #完成时间
    priority: float = 1.0  # 优先级权重
    completed_operations: set = None  # 已完成的工序索引集合（用于部分顺序约束）
    current_machine: Optional[int] = None  # 🔥 约束J2：当前加工的机器ID（与machine.current_job一对一绑定）
    # 🔥 两阶段提交：锁定状态
    is_locked: bool = False  # 是否被锁定（在同一时间步内，防止重复分配）
    locked_by: Optional[int] = None  # 被哪个机器锁定（用于调试）
    
    def __post_init__(self):
        """初始化后处理"""
        if self.completed_operations is None:
            self.completed_operations = set() #已完成的工序索引集合（用于部分顺序约束）

@dataclass
class Machine:
    """机器类"""
    id: int
    capabilities: List[str]  # 机器能力列表
    status: MachineStatus = MachineStatus.IDLE #机器状态，默认空闲
    current_job: Optional[int] = None #当前加工的工件ID
    remaining_time: float = 0.0 #剩余加工时间
    efficiency: float = 1.0  # 效率因子
    failure_rate: float = 0.0  # 故障率
    # 🔥 改动1：Machine也需要lock（防止同一时间步两个Job被分配到同一Machine）
    is_locked: bool = False  # 是否被锁定（在同一时间步内，防止重复分配）

class FlexibleShopEnvironment:
    """动态柔性车间调度环境"""
    
    # 🔥 职责边界：阶段标志（用于断言检查）
    _in_commit_phase: bool = False  # 是否在第3阶段（commit阶段：提交分配）
    _in_advance_phase: bool = False  # 是否在第4阶段（advance阶段：推进时间）
    
    def __init__(self, 
                 num_machines: int = 30,
                 max_jobs: int = 20,
                 operation_types: List[str] = None,
                 time_horizon: float = 1000.0,
                 time_step: float = 0.01,
                 config_path: str = "config.json",
                 num_agvs: int = 1):
        """
        初始化动态柔性车间调度环境
        
        Args:
            num_machines: 机器数量（默认值，会被config文件覆盖）
            max_jobs: 最大工件数量（默认值，会被config文件覆盖）
            operation_types: 工序类型列表（默认值，会被config文件推导）
            time_horizon: 时间范围上限，超过此时间环境终止（默认1000.0，单位：分钟）
            time_step: 时间步长，每次step()后时间增加的值（默认0.01，单位：分钟）
            config_path: 配置文件路径，优先从此文件读取所有参数
            num_agvs: AGV数量（默认1），必须为正整数，只有可用AGV时才能分配运输任务，否则等待
            
        注意：配置文件中的所有时间参数（time_horizon, time_step, operation_time_table）的单位都是分钟
        """
        # ========== 第一部分：读取配置文件 ==========
        # 优先从配置文件加载参数，如果config文件不存在或读取失败，则使用函数参数的默认值
        cfg = None  # 存储解析后的JSON配置
        
        # 检查配置文件是否存在
        if config_path and os.path.exists(config_path):
            try:
                # 判断是否是第一次初始化（用于控制日志输出）
                # reset()方法会重新调用__init__，但此时已有_config_loaded属性，不会重复打印日志
                is_first_init = not hasattr(self, '_config_loaded')
                
                # 读取并解析JSON配置文件
                with open(config_path, 'r', encoding='utf-8') as f:
                    cfg = json.load(f)
                
                # 只在第一次初始化时打印成功信息（避免reset时重复打印）
                if is_first_init:
                    print(f"成功读取配置文件: {config_path}")
                    self._config_loaded = True  # 标记已加载配置
            except Exception as e:
                # 配置文件读取失败（可能是JSON格式错误、文件损坏等）
                if not hasattr(self, '_config_loaded'):
                    print(f"读取配置文件失败: {config_path}, 错误: {e}")
                cfg = None  # 设置为None，后续会使用默认参数
        else:
            # 配置文件不存在
            if not hasattr(self, '_config_loaded'):
                print(f"配置文件不存在: {config_path}")

        # ========== 第二部分：从配置文件或默认值设置基本参数 ==========
        # 优先从配置文件读取num_agvs，如果没有则使用参数值
        if cfg and 'num_agvs' in cfg:
            config_num_agvs = cfg.get('num_agvs')
            if config_num_agvs is not None:
                num_agvs = int(config_num_agvs)
        
        if cfg:
            # 情况1：配置文件存在，优先使用配置文件中的值
            
            # 2.1 机器数量：从config读取，如果config中没有则使用函数参数
            self.num_machines = int(cfg.get("num_machines", num_machines))
            
            # 2.2 最大工件数：取config中的samples数量和函数参数的最大值
            # 这样确保max_jobs至少能容纳config中定义的所有初始工件
            samples = cfg.get("samples", [])  # 获取初始工件列表
            self.max_jobs = max(len(samples), max_jobs)
            
            # 只在首次初始化时打印机器数量（避免reset时重复打印）
            if not hasattr(self, '_machines_loaded'):
                print(f"从配置文件加载了 {self.num_machines} 台机器")
                self._machines_loaded = True
            
            # 2.3 工序类型推导：从samples和machines中自动推导所有工序类型
            # 支持两种格式：
            #   - 字符串格式："OP0-0"
            #   - 字典格式：{"type": "OP0-0", "position": 0, "processing_time": 0.36}
            op_types_from_samples = []  # 从工件中提取的工序类型
            for s in samples:
                for op in s.get("operations", []):
                    if isinstance(op, str):
                        # 字符串格式：直接添加
                        op_types_from_samples.append(op)
                    elif isinstance(op, dict):
                        # 字典格式：提取type字段
                        op_type = op.get("type")
                        if op_type:
                            op_types_from_samples.append(op_type)
            
            # 从机器能力中提取工序类型（机器能处理的工序类型）
            op_types_from_machines = [op for m in cfg.get("machines", []) 
                                     for op in m.get("capable_operations", [])]
            
            # 合并并去重，排序后得到所有工序类型
            inferred_ops = sorted(list({t for t in (op_types_from_samples + op_types_from_machines) if t}))
            
            # 优先级：函数参数 > 推导的工序类型 > 默认值
            self.operation_types = operation_types or inferred_ops or ["OP0", "OP1"]
            
            # 2.4 时间参数：从config读取，如果config中没有则使用函数参数
            self.time_horizon = float(cfg.get("time_horizon", time_horizon))
            self.time_step = float(cfg.get("time_step", time_step))
            
            # 2.5 工序-耗时对照表：用于快速查找工序的标准处理时间
            # 格式：{"OP0-0": 0.36, "OP2-3": 2.15, ...}
            self.operation_time_table = cfg.get("operation_time_table", {})
        else:
            # 情况2：配置文件不存在或读取失败，使用函数参数的默认值
            self.num_machines = num_machines
            self.max_jobs = max_jobs
            self.operation_types = operation_types
            self.time_horizon = time_horizon
            self.time_step = time_step
        
        # ========== 第三部分：初始化机器列表 ==========
        self.machines = []  # 存储所有机器对象
        
        if cfg and cfg.get("machines"):
            # 情况1：从配置文件加载机器
            machine_list = cfg.get("machines", [])
            
            # 遍历配置中的每台机器
            for m in machine_list:
                # 获取机器ID（0-based索引：0, 1, 2, ...）
                mid = int(m.get("id", len(self.machines)))
                
                # 获取机器能处理的工序类型列表（capabilities）
                capabilities = list(m.get("capable_operations", []))
                
                # 创建机器对象
                machine = Machine(
                    id=mid,
                    capabilities=capabilities,
                    failure_rate=0.0  # 故障通过 emergency_events.json 文件控制，不使用随机故障
                )
                self.machines.append(machine)
            
            # 更新实际机器数量（因为可能配置中的机器数量与num_machines不同）
            self.num_machines = len(self.machines)
            print(f"从配置文件加载了 {self.num_machines} 台机器")
        else:
            # 情况2：配置文件不存在，随机生成机器（兼容旧逻辑）
            for i in range(self.num_machines):
                # 随机分配机器能力：从所有工序类型中随机选择2到全部类型
                capabilities = random.sample(self.operation_types, 
                                          random.randint(2, len(self.operation_types)))
                machine = Machine(
                    id=i,
                    capabilities=capabilities,
                    failure_rate=0.0  # 不使用随机故障
                )
                self.machines.append(machine)
        
        # ========== 第四部分：初始化工件队列 ==========
        self.jobs = []           # 待处理工件列表（等待或加工中）
        self.completed_jobs = [] # 已完成工件列表
        self.failed_jobs = []    # 失败工件列表（如被取消）
        
        # 从配置文件加载初始工件（samples）
        if cfg and cfg.get("samples"):
            # 调用方法从config中加载初始工件
            self._load_initial_jobs_from_config(cfg)
            
            # 只在首次初始化时打印工件数量
            if not hasattr(self, '_jobs_loaded'):
                print(f"从配置文件加载了 {len(self.jobs)} 个初始工件")
                self._jobs_loaded = True
        else:
            # 配置文件不存在或没有samples数据
            pass
        
        # ========== 第五部分：初始化环境状态变量 ==========
        self.current_time = 0.0      # 当前仿真时间（从0开始）
        self.total_reward = 0.0      # 累积奖励值
        self.episode_step = 0        # 当前episode的步数
        
        # ========== 第六部分：初始化日志列表（用于甘特图和性能分析） ==========
        # 调度日志：记录每个工序的开始和结束时间
        # 格式：[{"job_id": 0, "machine_id": 1, "op_index": 0, "start": 0.0, "end": 0.36, ...}, ...]
        self.schedule_log = []
        
        # 机器故障日志：记录机器故障的时间段
        # 格式：[{"machine_id": 2, "start": 50.0, "end": 80.0}, ...]
        self.machine_failure_log = []
        
        # 机器维护日志：记录机器维护的时间段
        # 格式：[{"machine_id": 3, "start": 100.0, "end": 120.0}, ...]
        self.machine_maintenance_log = []
        
        # 运输任务日志：记录AGV运输任务的时间段
        # 格式：[{"job_id": 0, "op_index": 0, "source_location": -1, "target_machine_id": 3, 
        #         "start": 0.0, "end": 0.5, "agv_id": 0, ...}, ...]
        self.transport_log = []
        
        # 运输任务队列（运输任务池）
        from transport_module import TransportQueue #导入运输任务队列
        self.transport_queue = TransportQueue()
        
        # AGV资源管理（有限AGV模式）
        # 确保num_agvs至少为1
        self.num_agvs = max(1, num_agvs)
        # 创建AGV对象列表
        self.agvs: List[AGV] = []
        for i in range(self.num_agvs):
            agv = AGV(id=i, status=AGVStatus.IDLE, current_location=-1, available_time=0.0, current_request=None)
            agv._last_dropoff_location = -1  # 🔥 约束2：初始化上一个任务的终点位置（用于验证空间连续性）
            self.agvs.append(agv)
        print(f"初始化 {self.num_agvs} 台AGV")
        
        # 位置占用管理（新增）
        # location_occupancy[location] = (agv_id, reserved_until_time)
        # 表示该位置被哪个AGV占用，直到什么时间
        self.location_occupancy: Dict[int, Tuple[Optional[int], float]] = {}
        # 初始化所有机器位置为空闲（-1表示仓库）
        # 机器位置：0 到 num_machines-1
        for loc in range(-1, self.num_machines):
            self.location_occupancy[loc] = (None, 0.0)
        
        # 🔥 两阶段提交：调度事件缓冲区
        # 决策阶段：只收集，不执行
        self.pending_machine_assignments: List[Tuple[int, int, int]] = []  # [(machine_id, job_id, operation_id), ...]
        self.pending_transport_assignments: List[Dict] = []  # [{'agv_id': int, 'request': TransportRequest, 'path': List, 'times': Dict}, ...]
        
        # 保存配置路径（用于reset时重新读取配置）
        self._config_path = config_path
    
    # ========== 状态管理方法（原则1：每个状态只有一个写入者）==========
    
    def _validate_state_transition(self, job: Job, new_status: JobStatus) -> bool:
        """
        验证状态转换是否合法
        
        Args:
            job: 工件对象
            new_status: 新状态
            
        Returns:
            是否合法
        """
        current_status = job.status
        allowed_transitions = JOB_STATE_TRANSITIONS.get(current_status, set())
        
        if new_status not in allowed_transitions:
            print(f"[状态转换错误] 工件{job.id}：不允许从 {current_status.value} 转换到 {new_status.value}")
            print(f"  允许的转换：{[s.value for s in allowed_transitions]}")
            return False
        
        return True
    
    def _set_job_status_waiting(self, job: Job):
        """
        设置工件状态为WAITING
        
        原则1：WAITING的唯一写入者：Machine（加工完成）或Job初始化
        
        🔥 职责边界：PROCESSING → WAITING 是时间推进相关的状态转换
        """
        # 🔥 职责边界：PROCESSING → WAITING 只能在第4阶段（advance阶段）修改
        # 这是时间推进的结果，不是分配的结果
        assert self._in_advance_phase, f"禁止在第3阶段修改时间推进相关的状态！PROCESSING → WAITING 只能在第4阶段修改。当前尝试设置 job {job.id} 状态为 WAITING"
        if not self._validate_state_transition(job, JobStatus.WAITING):
            return
        job.status = JobStatus.WAITING
    
    def _set_job_status_transport_pending(self, job: Job):
        """
        设置工件状态为TRANSPORT_PENDING
        
        原则1：TRANSPORT_PENDING的唯一写入者：TransportRequestFactory
        execute_allocation_plan只是触发者
        
        原则4：任何 job.status = TRANSPORT_PENDING 的设置，必须与一个"可追踪的 TransportRequest"原子绑定
        这个方法只应该在 TransportRequestFactory 成功创建请求后调用
        
        🔥 改动2：Job状态机必须"只允许在commit改"
        注意：TRANSPORT_PENDING可能在TransportRequestFactory中设置，但应该在commit阶段统一处理
        如果必须在决策阶段设置，需要特殊处理（例如：允许TRANSPORT_PENDING在决策阶段设置）
        """
        # 🔥 改动2：TRANSPORT_PENDING允许在决策阶段设置（TransportRequestFactory需要）
        # 但其他状态必须在commit阶段设置
        # assert self._in_commit_phase, f"禁止在决策阶段修改Job状态！只能在commit阶段修改。当前尝试设置 job {job.id} 状态为 TRANSPORT_PENDING"
        if not self._validate_state_transition(job, JobStatus.TRANSPORT_PENDING):
            return
        job.status = JobStatus.TRANSPORT_PENDING
    
    def reconcile_transport_state(self):
        """
        状态自愈钩子：检查所有 TRANSPORT_PENDING 状态的工件是否有对应的活跃请求
        
        原则4：如果系统中找不到该 job 对应的 active TransportRequest，
        那么这个 job 就绝对不能是 TRANSPORT_PENDING
        
        这不是 hack，这是离散事件系统的标准做法。
        """
        for job in self.jobs:
            if job.status == JobStatus.TRANSPORT_PENDING:
                # 检查是否有对应的活跃请求（pending 或 active）
                has_request = self.transport_queue.has_active_request_for_job(job.id)
                
                if not has_request:
                    # 状态撕裂，自愈：将状态回退到 WAITING
                    print(f"[状态自愈] t={self.current_time:.2f}: 工件{job.id}状态是TRANSPORT_PENDING，但队列中没有对应的活跃请求，自动回退到WAITING")
                    self._set_job_status_waiting(job)
    
    def _set_job_status_transporting(self, job: Job):
        """
        设置工件状态为TRANSPORTING
        
        原则1：TRANSPORTING的唯一写入者：TransportRequest（AGV完成取件）
        
        🔥 改动2：Job状态机必须"只允许在commit改"
        """
        # 🔥 改动2：断言检查 - 只允许在commit阶段修改状态
        assert self._in_commit_phase, f"禁止在决策阶段修改Job状态！只能在commit阶段修改。当前尝试设置 job {job.id} 状态为 TRANSPORTING"
        if not self._validate_state_transition(job, JobStatus.TRANSPORTING):
            return
        job.status = JobStatus.TRANSPORTING
    
    def _set_job_status_ready(self, job: Job):
        """
        设置工件状态为READY
        
        原则2：READY的唯一写入者：TransportRequest（运输完成）
        
        🔥 职责边界：TRANSPORTING → READY 是时间推进相关的状态转换
        
        ⚠️ 重要：READY 状态的唯一写入路径
        ====================================
        READY 状态只能在以下位置设置：
        1. _advance_transport() 中，当运输请求完成时（第4阶段）
           - 正常运输：TRANSPORTING → READY
           - 零距离运输：TRANSPORT_PENDING → READY（同一帧完成）
        
        禁止在其他位置直接设置 READY：
        - ❌ execute_allocation_plan 中不能直接设置
        - ❌ MachineAgent 决策后不能直接设置
        - ❌ 任何其他回调中不能直接设置
        - ❌ 第3阶段（commit阶段）不能设置
        
        原因：
        - 确保 READY 状态的产生路径唯一，避免"幽灵任务"
        - 防止系统假死（Machine 在等，但 TaskAgent 被禁止释放）
        - 确保时间推进相关的状态只在第4阶段修改
        
        流程：
        WAITING → (TaskAgent + Transport) → TRANSPORT_PENDING → TRANSPORTING → READY
        READY → (Machine主动拉取) → PROCESSING
        
        调用时机：
        - _advance_transport() 在第4阶段（advance阶段）被调用
        """
        # 🔥 职责边界：TRANSPORTING → READY 只能在第4阶段（advance阶段）修改
        # 这是时间推进的结果，不是分配的结果
        assert self._in_advance_phase, f"禁止在第3阶段修改时间推进相关的状态！TRANSPORTING → READY 只能在第4阶段修改。当前尝试设置 job {job.id} 状态为 READY"
        if not self._validate_state_transition(job, JobStatus.READY):
            return
        job.status = JobStatus.READY
    
    def _set_job_status_processing(self, job: Job):
        """
        设置工件状态为PROCESSING
        
        原则1：PROCESSING的唯一写入者：Machine（开始加工）
        
        🔥 职责边界：READY → PROCESSING 是分配相关的状态转换
        """
        # 🔥 职责边界：READY → PROCESSING 只能在第3阶段（commit阶段）修改
        # 这是分配的结果，不是时间推进的结果
        assert self._in_commit_phase, f"禁止在第4阶段修改分配相关的状态！READY → PROCESSING 只能在第3阶段修改。当前尝试设置 job {job.id} 状态为 PROCESSING"
        if not self._validate_state_transition(job, JobStatus.PROCESSING):
            return
        job.status = JobStatus.PROCESSING
    
    def _set_job_status_completed(self, job: Job):
        """
        设置工件状态为COMPLETED
        
        原则1：COMPLETED的唯一写入者：Machine（所有工序完成）
        
        🔥 职责边界：PROCESSING → COMPLETED 是时间推进相关的状态转换
        """
        # 🔥 职责边界：PROCESSING → COMPLETED 只能在第4阶段（advance阶段）修改
        # 这是时间推进的结果，不是分配的结果
        assert self._in_advance_phase, f"禁止在第3阶段修改时间推进相关的状态！PROCESSING → COMPLETED 只能在第4阶段修改。当前尝试设置 job {job.id} 状态为 COMPLETED"
        if not self._validate_state_transition(job, JobStatus.COMPLETED):
            return
        job.status = JobStatus.COMPLETED
        
        # ========== 第七部分：初始化性能指标 ==========
        self.makespan = 0.0  # 完工时间（所有工件完成的时间）
        self.total_tardiness = 0.0  # 总延迟时间（超过截止日期的总时间）
        
        # 机器利用率：每台机器的忙碌时间 / 总时间
        self.machine_utilization = [0.0] * self.num_machines
        
        # 机器忙碌时间：记录每台机器的累计忙碌时间
        self.machine_busy_time = [0.0] * self.num_machines
    
    def _set_job_status_failed(self, job: Job):
        """
        设置工件状态为FAILED
        
        原则1：FAILED的唯一写入者：Environment（处理事件、故障等）
        
        注意：
            - Manager / TaskPool 只能"查询 + 反映"，不能"裁决"
            - 只有 Environment 可以修改 JobStatus
        """
        if not self._validate_state_transition(job, JobStatus.FAILED):
            return
        job.status = JobStatus.FAILED
    
    # ========== MachineStatus 状态管理方法（统一状态机）==========
    
    def _validate_machine_state_transition(self, machine: 'Machine', new_status: MachineStatus) -> bool:
        """
        验证机器状态转换是否合法
        
        Args:
            machine: 机器对象
            new_status: 新状态
            
        Returns:
            是否合法
        """
        current_status = machine.status
        allowed_transitions = MACHINE_STATE_TRANSITIONS.get(current_status, set())
        
        if new_status not in allowed_transitions:
            print(f"[状态验证失败] 机器 {machine.id}: {current_status.value} → {new_status.value} 不是合法转换")
            print(f"  允许的转换: {[s.value for s in allowed_transitions]}")
            return False
        return True
    
    def _set_machine_status_idle(self, machine: 'Machine', reason: str = ""):
        """
        设置机器状态为IDLE
        
        原则：IDLE的唯一写入者：Environment（加工完成、修复完成等）
        
        注意：
            - 如果机器之前是BUSY，需要处理正在加工的工件
            - 如果机器之前是BROKEN/MAINTENANCE，需要确保没有工件在等待
        
        🔥 职责边界：BUSY → IDLE 是时间推进相关的状态转换（加工完成）
        """
        # 🔥 职责边界：BUSY → IDLE（加工完成）只能在第4阶段（advance阶段）修改
        # 这是时间推进的结果，不是分配的结果
        # 注意：BROKEN/MAINTENANCE → IDLE 可能是事件驱动的，需要特殊处理
        if reason == "加工完成":
            assert self._in_advance_phase, f"禁止在第3阶段修改时间推进相关的状态！BUSY → IDLE（加工完成）只能在第4阶段修改。当前尝试设置 machine {machine.id} 状态为 IDLE"
        else:
            # 其他情况（修复完成、维护完成）可能在其他阶段，暂时允许
            assert self._in_commit_phase or self._in_advance_phase, f"禁止在决策阶段修改Machine状态！只能在commit或advance阶段修改。当前尝试设置 machine {machine.id} 状态为 IDLE"
        if not self._validate_machine_state_transition(machine, MachineStatus.IDLE):
            return
        
        old_status = machine.status
        machine.status = MachineStatus.IDLE
        
        # 协调逻辑：如果机器从BUSY变为IDLE，确保工件状态正确
        if old_status == MachineStatus.BUSY and machine.current_job is not None:
            # 机器完成加工，工件状态应该在 _update_machine_states 中处理
            # 这里只确保机器状态正确
            pass
        
        # 协调逻辑：如果机器从BROKEN/MAINTENANCE变为IDLE，检查是否有等待的工件
        if old_status in (MachineStatus.BROKEN, MachineStatus.MAINTENANCE):
            # 机器恢复，可以接受新任务
            pass
    
    def _set_machine_status_busy(self, machine: 'Machine', reason: str = ""):
        """
        设置机器状态为BUSY
        
        原则：BUSY的唯一写入者：Environment（开始加工）
        
        注意：
            - 机器必须是IDLE才能变为BUSY
            - 必须确保有工件正在加工（machine.current_job 不为 None）
        
        🔥 职责边界：IDLE → BUSY 是分配相关的状态转换
        """
        # 🔥 职责边界：IDLE → BUSY 只能在第3阶段（commit阶段）修改
        # 这是分配的结果，不是时间推进的结果
        assert self._in_commit_phase, f"禁止在第4阶段修改分配相关的状态！IDLE → BUSY 只能在第3阶段修改。当前尝试设置 machine {machine.id} 状态为 BUSY"
        if not self._validate_machine_state_transition(machine, MachineStatus.BUSY):
            return
        
        old_status = machine.status
        machine.status = MachineStatus.BUSY
        
        # 协调逻辑：确保工件状态正确
        if machine.current_job is not None:
            job = next((j for j in self.jobs if j.id == machine.current_job), None)
            if job and job.status != JobStatus.PROCESSING:
                # 如果工件状态不是PROCESSING，设置为PROCESSING
                self._set_job_status_processing(job)
    
    def _set_machine_status_broken(self, machine: 'Machine', reason: str = ""):
        """
        设置机器状态为BROKEN
        
        原则：BROKEN的唯一写入者：Environment（故障事件）
        
        注意：
            - 如果机器正在加工（BUSY），需要处理正在加工的工件
            - 工件应该变为FAILED或WAITING（取决于业务逻辑）
        
        🔥 改动2：Machine状态机必须"只允许在commit改"
        """
        # 🔥 改动2：断言检查 - 只允许在commit阶段修改状态
        assert self._in_commit_phase, f"禁止在决策阶段修改Machine状态！只能在commit阶段修改。当前尝试设置 machine {machine.id} 状态为 BROKEN"
        if not self._validate_machine_state_transition(machine, MachineStatus.BROKEN):
            return
        
        old_status = machine.status
        machine.status = MachineStatus.BROKEN
        
        # 协调逻辑：如果机器正在加工，处理正在加工的工件
        if old_status == MachineStatus.BUSY and machine.current_job is not None:
            job = next((j for j in self.jobs if j.id == machine.current_job), None)
            if job:
                # 机器故障，工件失败
                self._set_job_status_failed(job)
                # 🔥 约束J3：双向释放
                machine.current_job = None
                job.current_machine = None  # 🔥 约束J3：同时释放job.current_machine
                machine.remaining_time = 0.0
    
    def _set_machine_status_maintenance(self, machine: 'Machine', reason: str = ""):
        """
        设置机器状态为MAINTENANCE
        
        原则：MAINTENANCE的唯一写入者：Environment（开始修复）
        
        注意：
            - 机器必须是BROKEN才能变为MAINTENANCE
            - 如果机器正在加工（BUSY），需要先处理工件
        
        🔥 改动2：Machine状态机必须"只允许在commit改"
        """
        # 🔥 改动2：断言检查 - 只允许在commit阶段修改状态
        assert self._in_commit_phase, f"禁止在决策阶段修改Machine状态！只能在commit阶段修改。当前尝试设置 machine {machine.id} 状态为 MAINTENANCE"
        if not self._validate_machine_state_transition(machine, MachineStatus.MAINTENANCE):
            return
        
        old_status = machine.status
        machine.status = MachineStatus.MAINTENANCE
        
        # 协调逻辑：如果机器正在加工，处理正在加工的工件
        if old_status == MachineStatus.BUSY and machine.current_job is not None:
            job = next((j for j in self.jobs if j.id == machine.current_job), None)
            if job:
                # 机器进入维护，工件失败或等待
                self._set_job_status_failed(job)
                # 🔥 约束J3：双向释放
                machine.current_job = None
                job.current_machine = None  # 🔥 约束J3：同时释放job.current_machine
                machine.remaining_time = 0.0

    def _check_location_available(self, location: int, start_time: float, end_time: float, exclude_agv_id: Optional[int] = None) -> bool:
        """
        检查位置在指定时间段是否可用
        
        Args:
            location: 位置ID（机器ID，-1表示仓库）
            start_time: 开始时间
            end_time: 结束时间
            exclude_agv_id: 排除的AGV ID（用于检查自己是否占用）
        
        Returns:
            是否可用
        """
        if location not in self.location_occupancy:
            # 如果位置不存在，初始化为空闲
            self.location_occupancy[location] = (None, 0.0)
        
        occupied_by, reserved_until = self.location_occupancy[location]
        
        # 如果位置未被占用，或占用时间已过期，则可用
        if occupied_by is None or reserved_until <= start_time:
            return True
        
        # 如果被排除的AGV占用，视为可用（自己占用自己）
        if exclude_agv_id is not None and occupied_by == exclude_agv_id:
            return True
        
        # 检查时间是否重叠
        # 如果新请求的开始时间 >= 现有占用的结束时间，不重叠
        if start_time >= reserved_until:
            return True
        
        # 时间重叠，位置不可用
        return False
    
    def _reserve_location(self, location: int, agv_id: int, start_time: float, end_time: float) -> bool:
        """
        预留位置
        
        Args:
            location: 位置ID
            agv_id: AGV ID
            start_time: 开始时间
            end_time: 结束时间
        
        Returns:
            是否成功预留
        """
        if not self._check_location_available(location, start_time, end_time, exclude_agv_id=agv_id):
            return False
        
        # 预留位置（更新到更晚的结束时间）
        if location in self.location_occupancy:
            current_until = self.location_occupancy[location][1]
            self.location_occupancy[location] = (agv_id, max(end_time, current_until))
        else:
            self.location_occupancy[location] = (agv_id, end_time)
        
        return True
    
    def _release_location(self, location: int, agv_id: int):
        """
        释放位置
        
        Args:
            location: 位置ID
            agv_id: AGV ID
        """
        if location in self.location_occupancy:
            occupied_by, _ = self.location_occupancy[location]
            if occupied_by == agv_id:
                self.location_occupancy[location] = (None, 0.0)

    def _repair_machine(self, machine_id: int):
        """修复机器"""
        if machine_id < len(self.machines):
            self._set_machine_status_idle(self.machines[machine_id], reason="修复完成")
            print(f"机器 {machine_id} 已修复")
    
    def _collect_transport_assignments(self):
        """
        🔥 4阶段架构：阶段1（决策阶段）- 只收集AGV分配，不执行
        
        功能：
        - 为TRANSPORT_PENDING的请求分配AGV（只收集到缓冲区，不执行）
        
        注意：TRANSPORT_PENDING表示等待AGV接单
        """
        # 核心原则：Transport 只能汇报结果，不能决定重试
        # 清理失败或取消的运输请求：只从队列中移除，不修改 job.status
        # 失败处理由调度层（execute_allocation_plan 或 TaskPool）负责
        failed_requests, cancelled_requests = self.transport_queue.cleanup_failed_or_cancelled()
        for req in failed_requests + cancelled_requests:
            # 释放AGV（如果有分配）
            if req.assigned_agv_id is not None and req.assigned_agv_id >= 0:
                agv_id = req.assigned_agv_id
                if agv_id < len(self.agvs):
                    agv = self.agvs[agv_id]
                    agv.status = AGVStatus.IDLE
                    agv.current_request = None
                    # 核心原则：AGV 失败/取消时，更新 available_time 为当前时间
                    # 因为 AGV 现在可以接受新任务了（不允许并行）
                    agv.available_time = self.current_time
                    # 释放所有预留的位置
                    reserved_locations = getattr(req, 'reserved_locations', [])
                    for location in reserved_locations:
                        self._release_location(location, agv_id)
            
            # 核心原则：Transport 只汇报结果，不决定重试
            # ❌ 不改 job.status
            # ❌ 不回退 WAITING
            # ❌ 不放回 TaskPool
            # 这些由调度层处理
            reason = req.fail_reason if req.status == "failed" else req.cancel_reason
            print(f"[Transport汇报] t={self.current_time:.2f}: 运输请求 J{req.job_id}O{req.operation_index} {'失败' if req.status == 'failed' else '取消'}，原因={reason}，等待调度层处理")
        
        # 原则3：Transport子系统永不写WAITING
        # 原则4：状态自愈由 reconcile_transport_state() 统一处理
        # 这里不再需要检查状态不一致，因为状态自愈钩子会在 step() 和 execute_allocation_plan() 中自动修复
        
        # 🔥 4阶段架构：只处理待分配的运输请求（收集AGV分配）
        # 不处理正在运输的请求（运输进度推进在第4阶段 _advance_transport）
        # 处理待分配的运输请求（TRANSPORT_PENDING状态保持不变，直到运输完成）
        # 关键：在释放完成运输的AGV之后，再分配新的运输任务
        # 这样可以确保AGV在完成上一个任务后才能开始下一个任务
        # 注意：分配AGV后，工件状态保持TRANSPORT_PENDING，可以通过transport_queue.active_requests判断是否正在运输
        pending_requests = self.transport_queue.get_pending_requests()
        
        # 调试：如果有待处理的运输请求但没有可用AGV，输出警告
        if pending_requests:
            # 时间轴模型：使用 available_time <= current_time 作为判断标准
            available_agvs = [agv for agv in self.agvs if agv.available_time <= self.current_time]
            if not available_agvs:
                # 检查所有AGV的状态
                busy_agvs = [agv for agv in self.agvs if agv.available_time > self.current_time]
                if busy_agvs:
                    print(f"[AGV调试] t={self.current_time:.2f}: 有 {len(pending_requests)} 个待处理运输请求，但没有可用AGV")
                    print(f"  忙碌的AGV: {[(i, agv.available_time, agv.status.value, agv.current_request.job_id if agv.current_request else None) for i, agv in enumerate(busy_agvs)]}")
        
        for request in pending_requests:
            # 找到对应的工件
            job = next((j for j in self.jobs if j.id == request.job_id), None)
            if job is None:
                continue
            
            # 检查工件状态是否为TRANSPORT_PENDING（等待AGV接单）
            if job.status != JobStatus.TRANSPORT_PENDING:
                continue
            
            # 计算运输时间（简化：基于距离，假设AGV速度=1.0）
            # 运输路径：AGV当前位置 -> 工件位置（取工件）-> 目标位置（送工件）
            job_location = request.source_location  # 工件位置（工件上一个工序完成的机器位置）
            target_location = request.target_machine_id  # 目标位置（Machine Agent选择的机器位置）
            
            # 分配AGV（有限AGV模式）
            # 核心原则：
            # 1. 所有运输时间都从 AGV 的 current_location 和 available_time 推导
            # 2. 不允许"瞬移"：AGV 必须从 current_location 和 available_time 开始移动
            # 3. 不允许并行：AGV 一次只能处理一个运输请求
            # 
            # 时间轴模型下的铁律：available_time 已经完全编码了"是否空闲"
            # status 和 current_request 只是"表现层"
            # 真正的判断：can_assign = agv.available_time <= current_time
            # 
            # 🔥 方案2：在循环外更新 available_time
            # 先找到可用AGV，计算运输时间后再标记为忙碌，避免在循环内修改状态
            # 🔥 约束1：时间互斥 - 同一AGV在任意时刻只能执行1个运输任务
            available_agv = None
            available_agv_id = None
            for agv in self.agvs:
                # 铁律：available_time <= current_time 是唯一的状态源
                # status 和 current_request 只是表现层，用于调试和防御性检查
                can_assign = agv.available_time <= self.current_time
                
                # 🔥 两阶段提交：检查锁定状态（必须在合法性判断中检查）
                if agv.is_locked:
                    print(f"[AGV锁定] t={self.current_time:.2f}: AGV {agv.id} 已被锁定，跳过分配")
                    can_assign = False
                
                # 🔥 约束1：额外检查 - 如果AGV有正在进行的任务，不能分配新任务
                if can_assign and agv.current_request is not None:
                    # 检查当前请求是否真的已完成
                    if agv.current_request in self.transport_queue.get_active_requests():
                        # AGV有正在进行的任务，不能分配新任务
                        print(f"[AGV警告] t={self.current_time:.2f}: AGV {agv.id} 有正在进行的任务 {agv.current_request.job_id}，跳过分配")
                        can_assign = False
                
                if can_assign:
                    # 防御性检查：如果 available_time <= current_time 但 status 不是 IDLE，说明状态不一致
                    if agv.status != AGVStatus.IDLE or agv.current_request is not None:
                        print(f"[AGV警告] t={self.current_time:.2f}: AGV {agv.id} available_time={agv.available_time:.2f} <= current_time，但 status={agv.status.value}, current_request={agv.current_request is not None}，状态不一致，自动修复")
                        agv.status = AGVStatus.IDLE
                        agv.current_request = None
                    
                    # 🔥 方案2：找到可用AGV，但不立即标记（先计算运输时间）
                    available_agv = agv
                    available_agv_id = agv.id
                    # 调试：记录找到可用AGV
                    print(f"[AGV调试] t={self.current_time:.2f}: 找到可用AGV {available_agv_id} (位置={agv.current_location}, 可用时间={agv.available_time:.2f})，准备分配给工件 {request.job_id} 的工序 {request.operation_index}")
                    # 🔥 约束1：找到后立即退出循环，避免多个请求分配到同一个AGV
                    break
            
            # 🔥 方案2：在循环外，计算运输时间后再标记AGV为忙碌
            if available_agv is not None:
                # 保存原始available_time，用于回滚
                original_available_time = available_agv.available_time
                
                # 有可用AGV，先计算运输时间，然后再标记为忙碌
                from transport_module import TransportPhase, plan_path
                
                # 🔥 约束2：空间连续 - 第n+1个任务的起点 = 第n个任务的终点
                # 核心原则：所有运输时间都从 AGV 的 current_location 和 available_time 推导
                # 不允许"瞬移"：AGV 必须从 current_location 和 available_time 开始移动
                agv_current_location = available_agv.current_location  # 🔥 约束2：AGV当前位置（上一个任务的终点）
                agv_available_time = max(self.current_time, available_agv.available_time)  # AGV可用时间（不允许瞬移）
                job_location = request.source_location  # 工件位置
                target_location = request.target_machine_id  # 目标位置
                
                # 🔥 约束2：验证空间连续性
                # 如果AGV当前位置不等于上一个任务的终点，说明位置更新有问题
                if hasattr(available_agv, '_last_dropoff_location'):
                    if agv_current_location != available_agv._last_dropoff_location:
                        print(f"[AGV警告] t={self.current_time:.2f}: AGV {available_agv_id} 位置不连续！当前={agv_current_location}, 上一个终点={available_agv._last_dropoff_location}")
                        # 强制修复：使用上一个任务的终点
                        agv_current_location = available_agv._last_dropoff_location
                        available_agv.current_location = agv_current_location
                    
                    # 规划第一段路径：AGV当前位置 -> 工件位置
                # 🔥 约束2：使用AGV当前位置作为起点（确保空间连续）
                    # 关键：从 AGV 的 available_time 开始，不允许瞬移
                    path_segment1 = plan_path(agv_current_location, job_location, agv_available_time, node_duration=0.1)
                    
                    # 规划第二段路径：工件位置 -> 目标位置
                    segment1_end_time = path_segment1[-1].departure_time if path_segment1 else agv_available_time
                    path_segment2 = plan_path(job_location, target_location, segment1_end_time, node_duration=0.1)
                    
                    # 合并路径节点
                    full_path = path_segment1 + path_segment2
                    
                    # 检查并预留所有路径节点位置
                    all_locations_available = True
                    for node in full_path:
                        if not self._check_location_available(node.location, node.arrival_time, node.departure_time, exclude_agv_id=available_agv_id):
                            all_locations_available = False
                            break
                    
                    if not all_locations_available:
                        # 路径中有位置被占用，跳过这个请求（AGV状态未修改，无需回滚）
                        print(f"[AGV调试] t={self.current_time:.2f}: AGV {available_agv_id} 路径中有位置被占用，跳过工件 {request.job_id} 的工序 {request.operation_index}")
                        continue
                    
                    # 预留所有路径节点位置
                    for node in full_path:
                        self._reserve_location(node.location, available_agv_id, node.arrival_time, node.departure_time)
                    
                    # 设置路径节点和时间
                    request.path_nodes = full_path
                    request.current_path_index = 0
                    request.phase = TransportPhase.TO_PICKUP
                    
                    # 计算总运输时间（从 AGV 的 available_time 开始）
                    # 核心原则：所有运输时间都从 AGV 的 current_location 和 available_time 推导
                    total_transport_time = full_path[-1].departure_time - agv_available_time if full_path else 0.0
                    pickup_end_time = path_segment1[-1].departure_time if path_segment1 else agv_available_time
                    # 强约束：pickup_end_time 必须大于 available_time，确保在下一帧能正确检查
                    if pickup_end_time <= agv_available_time:
                        pickup_end_time = agv_available_time + 1e-6
                    request.pickup_end_time = pickup_end_time
                    request.dropoff_end_time = agv_available_time + total_transport_time
                    
                # 🔥 约束1：时间互斥 - 在计算完运输时间后，才标记AGV为忙碌并更新available_time
                # 这样可以防止在计算过程中AGV被其他请求选中
                # 🔥 约束1：验证时间不重叠 - 确保新任务的开始时间 >= AGV的可用时间
                if agv_available_time < available_agv.available_time:
                    print(f"[AGV错误] t={self.current_time:.2f}: AGV {available_agv_id} 时间重叠！新任务开始={agv_available_time}, AGV可用时间={available_agv.available_time}")
                    # 强制修复：使用AGV的可用时间
                    agv_available_time = available_agv.available_time
                
                # 🔥 两阶段提交：决策阶段 - 只收集到缓冲区，不执行
                # 🔥 唯一性校验：检查该AGV是否已经在缓冲区中
                for existing in self.pending_transport_assignments:
                    if existing['agv_id'] == available_agv_id:
                        print(f"[两阶段提交-错误] t={self.current_time:.2f}: AGV {available_agv_id} 已在缓冲区中 (工件={existing['request'].job_id})，拒绝重复添加 (工件={request.job_id})")
                        # 回滚路径位置预留
                        for node in full_path:
                            self._release_location(node.location, available_agv_id)
                        continue  # 跳过这个请求，继续处理下一个
                
                # 收集运输分配信息到缓冲区，等待统一处理
                self.pending_transport_assignments.append({
                    'agv_id': available_agv_id,
                    'request': request,
                    'path': full_path,
                    'agv_current_location': agv_current_location,
                    'agv_available_time': agv_available_time,
                    'pickup_end_time': request.pickup_end_time,
                    'dropoff_end_time': request.dropoff_end_time,
                    'original_available_time': original_available_time
                })
                
                print(f"[两阶段提交-决策] t={self.current_time:.2f}: 收集AGV分配 (AGV={available_agv_id}, 工件={request.job_id}, 工序={request.operation_index}) 到缓冲区")
                # 🔥 只收集，不执行，等待统一处理
                # 注意：路径位置已预留，但AGV状态未更新，等待冻结阶段处理
            else:
                # 没有可用AGV，等待（保持TRANSPORT_PENDING状态）
                # 注意：这个请求会在下一次调用时再次尝试分配
                pass
    
    def _assign_ready_jobs_to_idle_machines(self):
        """
        Machine 层主动拉取 READY 工件
        
        铁律2：Machine 层必须有主动吸收 READY 工件的逻辑
        READY → PROCESSING 不是"调度行为"，而是"执行行为"
        
        流程：
        WAITING →（TaskAgent + Transport）→ READY →（Machine主动吸收）→ PROCESSING
        
        核心原则：
        - READY 状态不应该被 TaskAgent 处理
        - READY 一旦出现，就不再是调度任务，而是执行候选
        - Machine 层必须主动检查并吸收 READY 状态的工件
        """
        for machine in self.machines:
            if machine.status != MachineStatus.IDLE:
                continue
            
            # 找 READY 且工序匹配的 job
            for job in self.jobs:
                if job.status != JobStatus.READY:
                    continue
                
                # 🔥 检查点3：二次校验 - 即使 job 是 READY，也必须在分配前再次确认
                # 防止"READY 但其实已完成"的最后一道闸门
                if job.is_locked:
                    continue
                
                # 🔥 检查点3：确保 current_operation < len(operations)
                if job.current_operation >= len(job.operations):
                    print(f"[检查点3警告] t={self.current_time:.2f}: 工件 {job.id} 状态为 READY，但 current_operation ({job.current_operation}) >= len(operations) ({len(job.operations)})，跳过分配")
                    continue
                
                # 检查该工件是否已经在其他机器上处理（防止重复分配）
                job_processing = False
                for m in self.machines:
                    if m.current_job == job.id and m.id != machine.id:
                        job_processing = True
                        break
                
                if job_processing:
                    continue
                
                # 铁律2：Machine 层主动吸收 READY 工件
                # READY → PROCESSING 不是"调度行为"，而是"执行行为"
                # 从 transport_log 中查找该工件运输到这台机器的运输记录，获取工序索引
                transport_record = None
                operation_index = None
                if hasattr(self, 'transport_log') and self.transport_log:
                    for transport in reversed(self.transport_log):
                        if (transport.get('job_id') == job.id and 
                            transport.get('target_machine_id') == machine.id and
                            'end' in transport and transport['end'] <= self.current_time):
                            # 找到该工件运输到这个机器的运输记录
                            transport_record = transport
                            operation_index = transport.get('op_index')
                            break
                
                if operation_index is None:
                    # 找不到运输记录，跳过（可能是零距离运输或特殊情况）
                    continue
                
                # 检查工序索引是否有效
                if operation_index >= len(job.operations):
                    continue
                
                # 检查机器是否能处理该工序类型
                op = job.operations[operation_index]
                operation_type = op.get('type') if isinstance(op, dict) else op
                if operation_type not in machine.capabilities:
                    continue
                
                # 检查工序是否可执行（考虑部分顺序约束）
                available_ops = self._get_available_operations(job)
                if operation_index not in available_ops:
                    continue
                
                # 铁律2：Machine 层主动吸收 READY 工件
                # 🔥 两阶段提交：决策阶段 - 只收集到缓冲区，不执行
                # 分配工件到机器（开始加工）
                self._assign_job_to_machine(machine.id, job.id)  # 只收集，不执行
                break  # 每台机器一次只分配一个工件
    
    def _freeze_pending_assignments(self):
        """
        🔥 两阶段提交：冻结阶段 - 立即锁定资源，防止重复选择
        
        在同一时间步内，所有待处理的分配都会被锁定，确保后续检查能看到最新状态
        
        🔥 唯一性校验：确保缓冲区中没有重复的Job或AGV
        
        🔥 冻结优先级（关键设计）：
        Job lock > AGV lock > Machine lock
        
        优先级说明：
        1. Job lock（机器分配）：最高优先级，Job被锁定后不允许生成运输分配
        2. AGV lock（运输分配）：中等优先级，但需要检查Job是否已被锁定
        3. Machine lock：最低优先级（通过Job lock间接实现）
        
        冻结顺序：
        1. 先冻结机器分配（Job lock）
        2. 再冻结AGV分配（AGV lock），但需要检查Job是否已被锁定
        3. 如果运输分配涉及的Job已被锁定，拒绝该运输分配
        """
        # 🔥 唯一性校验：检查机器分配缓冲区
        job_ids = [a['job_id'] for a in self.pending_machine_assignments]
        if len(job_ids) != len(set(job_ids)):
            duplicate_jobs = [jid for jid in job_ids if job_ids.count(jid) > 1]
            print(f"[两阶段提交-错误] t={self.current_time:.2f}: 机器分配缓冲区中存在重复的工件: {set(duplicate_jobs)}")
            # 保留第一个，移除后续重复的
            seen_jobs = set()
            filtered_assignments = []
            for assignment in self.pending_machine_assignments:
                if assignment['job_id'] not in seen_jobs:
                    seen_jobs.add(assignment['job_id'])
                    filtered_assignments.append(assignment)
                else:
                    print(f"[两阶段提交-修复] t={self.current_time:.2f}: 移除重复的机器分配 (机器={assignment['machine_id']}, 工件={assignment['job_id']})")
            self.pending_machine_assignments = filtered_assignments
        
        # 🔥 唯一性校验：检查AGV分配缓冲区
        agv_ids = [a['agv_id'] for a in self.pending_transport_assignments]
        if len(agv_ids) != len(set(agv_ids)):
            duplicate_agvs = [aid for aid in agv_ids if agv_ids.count(aid) > 1]
            print(f"[两阶段提交-错误] t={self.current_time:.2f}: AGV分配缓冲区中存在重复的AGV: {set(duplicate_agvs)}")
            # 保留第一个，移除后续重复的
            seen_agvs = set()
            filtered_assignments = []
            for assignment in self.pending_transport_assignments:
                if assignment['agv_id'] not in seen_agvs:
                    seen_agvs.add(assignment['agv_id'])
                    filtered_assignments.append(assignment)
                else:
                    print(f"[两阶段提交-修复] t={self.current_time:.2f}: 移除重复的AGV分配 (AGV={assignment['agv_id']}, 工件={assignment['request'].job_id})")
                    # 回滚路径位置预留
                    for node in assignment['path']:
                        self._release_location(node.location, assignment['agv_id'])
            self.pending_transport_assignments = filtered_assignments
        
        # 🔥 步骤1：先冻结机器分配（Job lock - 最高优先级）
        locked_job_ids = set()  # 记录被锁定的Job ID
        for assignment in self.pending_machine_assignments:
            job_id = assignment['job_id']
            machine_id = assignment['machine_id']
            job = next((j for j in self.jobs if j.id == job_id), None)
            machine = self.machines[machine_id] if machine_id < len(self.machines) else None
            if job:
                job.is_locked = True
                job.locked_by = machine_id
                locked_job_ids.add(job_id)
                print(f"[两阶段提交-冻结] t={self.current_time:.2f}: 锁定工件 {job_id} (locked_by={machine_id}, 优先级=Job lock)")
            # 🔥 改动1：Machine也需要lock（防止同一时间步两个Job被分配到同一Machine）
            if machine:
                machine.is_locked = True
                print(f"[两阶段提交-冻结] t={self.current_time:.2f}: 锁定机器 {machine_id} (优先级=Machine lock)")
        
        # 🔥 步骤2：再冻结AGV分配（AGV lock - 中等优先级），但需要检查Job是否已被锁定
        filtered_transport_assignments = []
        for assignment in self.pending_transport_assignments:
            agv_id = assignment['agv_id']
            request = assignment['request']
            job_id = request.job_id
            
            # 🔥 优先级检查：如果Job已被锁定（机器分配），拒绝该运输分配
            if job_id in locked_job_ids:
                print(f"[两阶段提交-优先级冲突] t={self.current_time:.2f}: 工件 {job_id} 已被机器锁定，拒绝运输分配 (AGV={agv_id})")
                # 回滚路径位置预留
                full_path = assignment['path']
                for node in full_path:
                    self._release_location(node.location, agv_id)
                # 不添加到过滤后的列表
                continue
            
            # Job未被锁定，允许AGV分配
            if agv_id < len(self.agvs):
                agv = self.agvs[agv_id]
                agv.is_locked = True
                print(f"[两阶段提交-冻结] t={self.current_time:.2f}: 锁定AGV {agv_id} (工件={job_id}, 优先级=AGV lock)")
                filtered_transport_assignments.append(assignment)
        
        # 更新AGV分配缓冲区（移除被拒绝的分配）
        self.pending_transport_assignments = filtered_transport_assignments
    
    def _commit_pending_assignments(self):
        """
        🔥 两阶段提交：推进阶段 - 统一更新状态（原子操作）
        
        统一更新所有待处理分配的状态，包括：
        - job.current_machine, job.status (READY → PROCESSING)
        - machine.status (IDLE → BUSY)
        - agv.current_location, agv.available_time, agv.status (transport开始)
        
        🔥 职责边界（硬规则）：
        - ✅ 允许：job.status = PROCESSING（分配相关）
        - ✅ 允许：machine.status = BUSY（分配相关）
        - ✅ 允许：transport开始（分配相关）
        - ❌ 禁止：completed_operations（只能第4阶段）
        - ❌ 禁止：PROCESSING → WAITING/COMPLETED（只能第4阶段）
        - ❌ 禁止：TRANSPORTING → READY（只能第4阶段）
        
        🔥 原子性保证（关键设计）：
        - commit必须是原子操作：要么所有pending assignment成功，要么一个都不生效（整体回滚）
        - 即使现在看起来"不会失败"，也要保留回滚结构
        - 先收集所有状态变更，验证全部成功后再统一应用
        - 如果任一失败，整体回滚所有已应用的变更
        
        🔥 锁的生命周期管理（已修改）：
        - 锁在freeze阶段设置
        - 锁在advance阶段结束之后才解锁（在step()方法末尾）
        - 禁止在commit过程中或中途解锁
        - 确保锁的生命周期覆盖整个时间步（包括advance阶段）
        - 注意：本函数不再负责解锁，解锁操作已移至step()方法末尾
        """
        # 🔥 职责边界：设置第3阶段标志，只允许分配相关的状态修改
        self._in_commit_phase = True
        self._in_advance_phase = False  # 明确不是第4阶段
        
        # 🔥 原子性实现：先收集所有状态变更，验证全部成功后再统一应用
        machine_assignments_snapshot = []  # 机器分配的状态快照（用于回滚）
        transport_assignments_snapshot = []  # AGV分配的状态快照（用于回滚）
        all_success = True  # 标记是否全部成功
        
        # 步骤1：验证所有机器分配，记录状态快照（不应用状态变更）
        for assignment in self.pending_machine_assignments:
            machine_id = assignment['machine_id']
            job_id = assignment['job_id']
            operation_id = assignment['operation_id']
            processing_time = assignment['processing_time']
            is_resumed = assignment['is_resumed']
            original_processing_time = assignment['original_processing_time']
            
            machine = self.machines[machine_id]
            job = next((j for j in self.jobs if j.id == job_id), None)
            
            # 🔥 原子性检查：如果Job或Machine不存在，标记失败
            if job is None or machine is None:
                print(f"[两阶段提交-原子性错误] t={self.current_time:.2f}: 机器分配验证失败 (机器={machine_id}, 工件={job_id}) - Job或Machine不存在")
                all_success = False
                break
            
            # 🔥 原子性检查：验证状态转换是否合法
            if machine.status != MachineStatus.IDLE:
                print(f"[两阶段提交-原子性错误] t={self.current_time:.2f}: 机器分配验证失败 (机器={machine_id}, 工件={job_id}) - 机器状态不是IDLE: {machine.status}")
                all_success = False
                break
            
            if job.status != JobStatus.READY:
                print(f"[两阶段提交-原子性错误] t={self.current_time:.2f}: 机器分配验证失败 (机器={machine_id}, 工件={job_id}) - 工件状态不是READY: {job.status}")
                all_success = False
                break
            
            # 获取工序信息
            current_op = job.operations[operation_id]
            op_type = current_op.get('type', f'OP{operation_id}')
            
            # 计算实际开始时间（用于日志记录）
            actual_start_time = self.current_time
            if hasattr(self, 'transport_log') and self.transport_log:
                for transport in reversed(self.transport_log):
                    if (transport['job_id'] == job.id and 
                        transport['op_index'] == operation_id and
                        transport['target_machine_id'] == machine_id):
                        actual_start_time = transport['end']
                        break
            
            if actual_start_time == self.current_time:
                if hasattr(machine, '_last_completion_time') and machine._last_completion_time is not None:
                    actual_start_time = machine._last_completion_time
            
            actual_start_time = max(actual_start_time, job.arrival_time)
            
            # 保存状态快照（用于回滚）
            machine_assignments_snapshot.append({
                'machine': machine,
                'job': job,
                'machine_id': machine_id,
                'job_id': job_id,
                'operation_id': operation_id,
                'original_machine_status': machine.status,
                'original_machine_job': machine.current_job,
                'original_machine_remaining_time': machine.remaining_time,
                'original_job_status': job.status,
                'original_job_machine': job.current_machine,
                'original_job_start_time': job.start_time,
                'original_schedule_log_length': len(self.schedule_log),
                'processing_time': processing_time,
                'is_resumed': is_resumed,
                'original_processing_time': original_processing_time,
                'op_type': op_type,
                'actual_start_time': actual_start_time
            })
        
        # 步骤2：如果机器分配全部通过验证，验证所有AGV分配
        if all_success:
            for assignment in self.pending_transport_assignments:
                agv_id = assignment['agv_id']
                request = assignment['request']
                full_path = assignment['path']
                agv_available_time = assignment['agv_available_time']
                dropoff_end_time = assignment['dropoff_end_time']
                original_available_time = assignment['original_available_time']
                
                if agv_id >= len(self.agvs):
                    print(f"[两阶段提交-原子性错误] t={self.current_time:.2f}: AGV分配验证失败 (AGV={agv_id}) - AGV ID超出范围")
                    all_success = False
                    break
                
                agv = self.agvs[agv_id]
                
                # 🔥 原子性检查：验证AGV状态
                if agv.status != AGVStatus.IDLE and agv.available_time > self.current_time:
                    print(f"[两阶段提交-原子性错误] t={self.current_time:.2f}: AGV分配验证失败 (AGV={agv_id}) - AGV状态不是IDLE或可用时间未到")
                    all_success = False
                    break
                
                # 尝试分配AGV到运输队列（验证阶段，不实际应用）
                # 注意：这里需要实际调用以验证，但如果失败需要回滚
                assign_success = self.transport_queue.assign_agv(request, agv_id, agv_available_time, dropoff_end_time)
                if not assign_success:
                    print(f"[两阶段提交-原子性错误] t={self.current_time:.2f}: AGV分配验证失败 (AGV={agv_id}, 工件={request.job_id}) - 运输队列分配失败")
                    all_success = False
                    break
                
                start_success = self.transport_queue.start_transport(request)
                if not start_success:
                    print(f"[两阶段提交-原子性错误] t={self.current_time:.2f}: AGV分配验证失败 (AGV={agv_id}, 工件={request.job_id}) - 开始运输失败")
                    # 回滚运输队列分配
                    if request in self.transport_queue.active_requests:
                        self.transport_queue.active_requests.remove(request)
                        self.transport_queue.pending_requests.append(request)
                    all_success = False
                    break
                
                # 保存状态快照（用于回滚）
                transport_assignments_snapshot.append({
                    'agv': agv,
                    'request': request,
                    'full_path': full_path,
                    'agv_id': agv_id,
                    'original_agv_status': agv.status,
                    'original_agv_request': agv.current_request,
                    'original_agv_available_time': agv.available_time,
                    'original_agv_location': agv.current_location,
                    'agv_available_time': agv_available_time,
                    'dropoff_end_time': dropoff_end_time
                })
        
        # 🔥 步骤3：原子性应用 - 如果全部成功，统一应用所有状态变更；否则整体回滚
        if all_success:
            # 应用所有机器分配
            for snapshot in machine_assignments_snapshot:
                machine = snapshot['machine']
                job = snapshot['job']
                machine_id = snapshot['machine_id']
                job_id = snapshot['job_id']
                operation_id = snapshot['operation_id']
                processing_time = snapshot['processing_time']
                is_resumed = snapshot['is_resumed']
                original_processing_time = snapshot['original_processing_time']
                op_type = snapshot['op_type']
                actual_start_time = snapshot['actual_start_time']
                
                # 1. 更新机器状态
                self._set_machine_status_busy(machine, reason="开始加工")
                machine.current_job = job.id
                machine.remaining_time = processing_time
                
                # 2. 更新工件状态
                self._set_job_status_processing(job)
                job.current_machine = machine_id
                job.start_time = self.current_time
                
                # 3. 记录调度日志
                self.schedule_log.append({
                    'job_id': job.id,
                    'machine_id': machine_id,
                    'op_index': operation_id,
                    'op_type': op_type,
                    'machine_capabilities': list(machine.capabilities),
                    'start': actual_start_time,
                    'original_duration': original_processing_time,
                    'processing_time': processing_time,
                    'actual_duration': processing_time,
                    'resumed': is_resumed
                })
                
                # 4. 清除中断标记（如果存在）
                if hasattr(job, 'interrupted_remaining_time') and operation_id in getattr(job, 'interrupted_remaining_time', {}):
                    del job.interrupted_remaining_time[operation_id]
                
                print(f"[两阶段提交-推进] t={self.current_time:.2f}: 推进机器分配 (机器={machine_id}, 工件={job_id}, 工序={operation_id})")
            
            # 应用所有AGV分配
            for snapshot in transport_assignments_snapshot:
                agv = snapshot['agv']
                request = snapshot['request']
                full_path = snapshot['full_path']
                dropoff_end_time = snapshot['dropoff_end_time']
                
                # 更新AGV状态
                agv.status = AGVStatus.BUSY
                agv.current_request = request
                agv.available_time = dropoff_end_time
                # 🔥 修复问题4：更新AGV当前位置，确保空间连续性
                if full_path:
                    agv.current_location = full_path[-1].location
                else:
                    agv.current_location = request.target_machine_id
                
                print(f"[两阶段提交-推进] t={self.current_time:.2f}: 推进AGV分配 (AGV={snapshot['agv_id']}, 工件={request.job_id}, 工序={request.operation_index})")
            
            # 🔥 锁的生命周期修改：不再在这里解锁
            # 锁必须在advance阶段结束之后才解锁（在step()方法末尾）
            # 原因：锁的作用是保护整个时间步，包括advance阶段
            # 如果在commit阶段就解锁，advance阶段可能有其他函数（如debug/helper/filter）
            # 看到job未锁，会错误地认为job可以再次被收集
        else:
            # 🔥 整体回滚：回滚所有已应用的变更
            print(f"[两阶段提交-回滚] t={self.current_time:.2f}: 检测到失败，整体回滚所有变更")
            
            # 回滚AGV分配（按相反顺序）
            for snapshot in reversed(transport_assignments_snapshot):
                agv = snapshot['agv']
                request = snapshot['request']
                full_path = snapshot['full_path']
                
                # 回滚AGV状态
                agv.status = snapshot['original_agv_status']
                agv.current_request = snapshot['original_agv_request']
                agv.available_time = snapshot['original_agv_available_time']
                agv.current_location = snapshot['original_agv_location']
                
                # 回滚运输队列
                if request in self.transport_queue.active_requests:
                    self.transport_queue.active_requests.remove(request)
                    self.transport_queue.pending_requests.append(request)
                
                # 回滚路径位置预留
                for node in full_path:
                    self._release_location(node.location, snapshot['agv_id'])
            
            # 回滚机器分配（按相反顺序）
            for snapshot in reversed(machine_assignments_snapshot):
                machine = snapshot['machine']
                job = snapshot['job']
                
                # 回滚机器状态
                machine.status = snapshot['original_machine_status']
                machine.current_job = snapshot['original_machine_job']
                machine.remaining_time = snapshot['original_machine_remaining_time']
                
                # 回滚工件状态
                job.status = snapshot['original_job_status']
                job.current_machine = snapshot['original_job_machine']
                job.start_time = snapshot['original_job_start_time']
                
                # 回滚调度日志
                while len(self.schedule_log) > snapshot['original_schedule_log_length']:
                    self.schedule_log.pop()
            
            # 🔥 锁的生命周期修改：回滚时也不解锁
            # 锁必须在advance阶段结束之后才解锁（在step()方法末尾）
            # 原因：即使回滚，锁也应该保持到advance阶段结束，确保整个时间步的一致性
        
        # 🔥 职责边界：清除第3阶段标志（无论成功还是失败都要清除）
        self._in_commit_phase = False
        self._in_advance_phase = False  # 确保清除
        
        # 清空缓冲区
        self.pending_machine_assignments.clear()
        self.pending_transport_assignments.clear()
    
    def _advance_transport(self):
        """
        🔥 4阶段架构：阶段4（推进时间阶段）- 推进运输进度
        
        功能：
        - 检查正在运输的请求是否完成，完成后释放AGV
        - 更新正在运输的请求的运输进度
        - 更新工件状态（TRANSPORTING -> READY）
        
        🔥 职责边界（硬规则）：
        - ✅ 允许：TRANSPORTING → READY（时间推进相关）
        - ❌ 禁止：READY → PROCESSING（只能第3阶段）
        - ❌ 禁止：IDLE → BUSY（只能第3阶段）
        
        🔥 顺序依赖（硬约束）：
        - 必须在 _advance_machine_states() 之前调用
        - 必须在 self.current_time += self.time_step 之前调用
        - 原因：先让工件到达机器（READY），再让机器完成加工，最后更新时间
        - 如果顺序错误，会导致 READY 在同一时间步被 machine 立即消耗
        
        注意：这个函数只在第4阶段（advance simulation）调用，推进时间相关的状态
        
        🔥 关键：所有运输进度推进和状态更新都在这里执行
        """
        # 🔥 职责边界：设置第4阶段标志，只允许时间推进相关的状态修改
        self._in_advance_phase = True
        self._in_commit_phase = False  # 明确不是第3阶段
        
        # 第一步：先处理正在运输的请求，检查是否完成并释放AGV
        # 使用路径节点系统：AGV逐步移动到下一个节点
        active_requests = self.transport_queue.get_active_requests()
        completed_requests = []
        
        for request in active_requests:
            from transport_module import TransportPhase, PathNode
            
            agv_id = request.assigned_agv_id
            if agv_id is None or agv_id < 0 or agv_id >= len(self.agvs):
                continue
            
            agv = self.agvs[agv_id]
            
            # 如果有路径节点列表，使用路径节点系统
            if request.path_nodes:
                # 检查当前节点是否到达
                current_index = request.current_path_index
                if current_index < len(request.path_nodes):
                    current_node = request.path_nodes[current_index]
                    
                    # 检查是否到达当前节点
                    if self.current_time >= current_node.arrival_time:
                        # 到达当前节点：更新AGV位置并释放前一个位置的占用
                        prev_location = agv.current_location
                        agv.current_location = current_node.location
                        
                        # 释放前一个位置
                        if prev_location != current_node.location:
                            self._release_location(prev_location, agv_id)
                        
                        # 检查是否到达工件位置（第一段完成）
                        if (request.phase == TransportPhase.TO_PICKUP and 
                            current_node.location == request.source_location):
                            # 第一段完成：到达工件位置
                            request.phase = TransportPhase.TO_DROPOFF
                            print(f"[TransportDebug] t={self.current_time:.2f}, req=J{request.job_id}O{request.operation_index}, phase={request.phase.name}, pickup_end={request.pickup_end_time:.2f}, 到达工件位置")
                            # AGV完成取件，工件状态从TRANSPORT_PENDING转变为TRANSPORTING
                            job = next((j for j in self.jobs if j.id == request.job_id), None)
                            if job and job.status == JobStatus.TRANSPORT_PENDING:
                                self._set_job_status_transporting(job)
                        
                        # 移动到下一个节点
                        request.current_path_index += 1
                        
                        # 检查是否到达最后一个节点（目标位置）
                        if request.current_path_index >= len(request.path_nodes):
                            # 运输完成（所有路径节点都已到达）
                            transport_end_time = request.dropoff_end_time if hasattr(request, 'dropoff_end_time') else self.current_time
                            print(f"[TransportDebug] t={self.current_time:.2f}, req=J{request.job_id}O{request.operation_index}, phase={request.phase.name}, dropoff_end={transport_end_time:.2f}, 运输完成")
                            self.transport_queue.complete_transport(request)
                            completed_requests.append(request)
                            
                            # 🔥 约束3：AGV当前位置必须单调更新
                            # 核心原则：AGV的当前位置必须等于最后一个完成任务的终点
                            final_location = request.target_machine_id  # 目标位置（终点）
                            if request.path_nodes:
                                # 使用路径节点的最后一个节点位置（更准确，因为可能经过中间节点）
                                final_location = request.path_nodes[-1].location
                            
                            # 释放AGV和最后一个位置
                            # 核心原则：更新 AGV 的 current_location 和 available_time
                            # 不允许瞬移：AGV 必须完成运输后才能接受新任务
                            agv.status = AGVStatus.IDLE
                            agv.current_request = None
                            agv.current_location = final_location  # 🔥 约束3：更新到目标位置（最后一个完成任务的终点）
                            agv.available_time = transport_end_time  # 更新可用时间（运输完成后才能接受新任务）
                            # 🔥 约束2：记录上一个任务的终点，用于验证空间连续性
                            agv._last_dropoff_location = final_location
                            self._release_location(current_node.location, agv_id)
                            
                            # 🔥 约束验证：验证AGV位置是否正确更新
                            if agv.current_location != final_location:
                                print(f"[AGV错误] t={self.current_time:.2f}: AGV {agv_id} 位置更新错误！当前={agv.current_location}, 应该是={final_location}")
                                agv.current_location = final_location  # 强制修复
                            
                            # 🔥 约束1：验证时间互斥 - 确保AGV的available_time正确更新
                            if agv.available_time < transport_end_time:
                                print(f"[AGV错误] t={self.current_time:.2f}: AGV {agv_id} available_time更新错误！当前={agv.available_time}, 应该是>={transport_end_time}")
                                agv.available_time = transport_end_time  # 强制修复
                            
                            # 释放所有剩余的预留位置（防御性清理）
                            if request.current_path_index < len(request.path_nodes):
                                for node in request.path_nodes[request.current_path_index:]:
                                    self._release_location(node.location, agv_id)
        
        # 第二步：处理运输完成的请求（TRANSPORTING -> READY）
        # 原则2：READY只能由TransportRequest产生（这里统一处理）
        # 原则4：零距离运输是「同一request的两次推进」，不是直接跳状态
        for request in completed_requests:
            # 找到对应的工件
            job = next((j for j in self.jobs if j.id == request.job_id), None)
            if job is None:
                continue
            
            # 原则2：READY只能由TransportRequest产生，这里是唯一设置READY的地方
            # 检查工件状态：应该是TRANSPORT_PENDING或TRANSPORTING
            if job.status == JobStatus.TRANSPORT_PENDING:
                # 零距离运输：如果phase是TO_PICKUP但运输已完成，说明pickup和dropoff都在同一帧完成
                # 此时状态可能还是TRANSPORT_PENDING（零距离运输的特殊情况）
                self._set_job_status_ready(job)
                print(f"[TransportDebug] t={self.current_time:.2f}, req=J{request.job_id}O{request.operation_index}, 零距离运输完成，更新为READY")
            elif job.status == JobStatus.TRANSPORTING:
                # 正常情况：运输已完成，状态是TRANSPORTING，更新为READY
                self._set_job_status_ready(job)
                print(f"[TransportDebug] t={self.current_time:.2f}, req=J{request.job_id}O{request.operation_index}, 正常运输完成，更新为READY")
            else:
                # 其他状态不应该出现在这里，跳过
                print(f"[TransportDebug] 警告：工件{job.id}运输完成但状态为{job.status}，跳过READY更新")
                continue
            
            # 记录运输任务到日志（用于甘特图显示）
            if request.transport_start_time is not None and request.transport_end_time is not None:
                self.transport_log.append({
                    'job_id': request.job_id,
                    'op_index': request.operation_index,
                    'source_location': request.source_location,
                    'target_machine_id': request.target_machine_id,
                    'start': request.transport_start_time,
                    'end': request.transport_end_time,
                    'agv_id': request.assigned_agv_id,
                    'priority': request.priority,
                    'create_time': request.create_time
                })
    
    def _advance_machine_states(self):
        """
        🔥 4阶段架构：阶段4（推进时间阶段）- 推进机器加工进度
        
        功能：
        - 更新机器剩余加工时间
        - 完成工序（当剩余时间为0时）
        - 更新 completed_operations
        - 更新 current_operation（唯一合法更新点）
        - 更新工件状态（PROCESSING → WAITING/COMPLETED）
        
        🔥 职责边界（硬规则）：
        - ✅ 允许：completed_operations（时间推进相关）
        - ✅ 允许：current_operation（时间推进相关，唯一合法更新点）
        - ✅ 允许：PROCESSING → WAITING/COMPLETED（时间推进相关）
        - ✅ 允许：BUSY → IDLE（加工完成，时间推进相关）
        - ❌ 禁止：READY → PROCESSING（只能第3阶段）
        - ❌ 禁止：IDLE → BUSY（只能第3阶段）
        
        🔥 顺序依赖（硬约束）：
        - 必须在 _advance_transport() 之后调用
        - 必须在 self.current_time += self.time_step 之前调用
        - 原因：先让工件到达机器（READY），再让机器完成加工，最后更新时间
        - 如果顺序错误，会导致 machine 完成后立即被当成 READY 再次调度
        
        注意：这个函数只在第4阶段（advance simulation）调用，推进时间相关的状态
        
        🔥 关键：所有机器加工进度推进和状态更新都在这里执行
        """
        # 🔥 职责边界：设置第4阶段标志，只允许时间推进相关的状态修改
        self._in_advance_phase = True
        self._in_commit_phase = False  # 明确不是第3阶段
        
        for machine in self.machines:
            # 故障或维护状态下不执行加工，但维护状态用于倒计时显示
            if machine.status == MachineStatus.BROKEN:
                continue
            if machine.status == MachineStatus.MAINTENANCE:
                if machine.remaining_time > 0:
                    machine.remaining_time = max(0.0, machine.remaining_time - self.time_step)
                continue
            
            if machine.status == MachineStatus.BUSY and machine.remaining_time > 0:
                # 保存之前的剩余时间，用于精确计算结束时间
                prev_remaining_time = machine.remaining_time
                machine.remaining_time -= self.time_step
                
                if machine.remaining_time <= 0:
                    # 完成当前工序
                    # 使用精确的完成时间：当前时间 + 之前剩余的精确时间
                    # 这样可以得到精确的结束时间，而不是因为 time_step 导致精度丢失
                    exact_completion_time = self.current_time + prev_remaining_time
                    self._complete_operation(machine, exact_completion_time)
        
        # 🔥 修复2：completed == total → 强制 COMPLETED
        # 在 _advance_machine_states() 里加硬断言式逻辑
        # 检查所有工件，如果 completed == total，强制设置为 COMPLETED
        for job in list(self.jobs):  # 使用 list() 复制，避免在迭代时修改
            if len(job.completed_operations) >= len(job.operations):
                # 所有工序都已完成，强制设置为 COMPLETED
                if job.status != JobStatus.COMPLETED:
                    print(f"[修复2] t={self.current_time:.2f}: 工件 {job.id} 所有工序已完成，强制设置为 COMPLETED（当前状态：{job.status.value}）")
                    self._set_job_status_completed(job)
                    job.completion_time = self.current_time
                    self.completed_jobs.append(job)
                    self.jobs.remove(job)
        
        # 🔥 修复2：禁止 COMPLETED job 出现在 READY / WAITING / PROCESSING
        # 防御性检查：确保没有 COMPLETED 状态的工件在 jobs 列表中
        for job in list(self.jobs):
            if job.status == JobStatus.COMPLETED:
                print(f"[修复2错误] t={self.current_time:.2f}: 发现 COMPLETED 状态的工件 {job.id} 仍在 jobs 列表中，强制移除")
                self.completed_jobs.append(job)
                self.jobs.remove(job)
    
    def _complete_operation(self, machine: Machine, exact_completion_time: float = None):
        """
        完成工序
        
        关键约束：只有在机器完成加工时才推进工序索引
        """
        if machine.current_job is not None:
            job = next((j for j in self.jobs if j.id == machine.current_job), None)
            if job:
                # 关键约束：从 schedule_log 中获取正在处理的工序索引
                completed_op_index = None
                processing_record = None
                for rec in reversed(self.schedule_log):
                    if (rec.get('job_id') == job.id and
                        rec.get('machine_id') == machine.id and
                        'end' not in rec):  # 找到没有结束时间的记录（正在处理的工序）
                        completed_op_index = rec.get('op_index')
                        processing_record = rec
                        break
                
                # 如果找不到调度记录，无法确定完成的工序，返回
                if completed_op_index is None or processing_record is None:
                    print(f"[警告] 工件 {job.id} 在机器 {machine.id} 上完成，但找不到调度记录")
                    return
                
                # 记录完成时间到调度日志
                for rec in reversed(self.schedule_log):
                    if (rec.get('job_id') == job.id and
                        rec.get('machine_id') == machine.id and
                        rec.get('op_index') == completed_op_index and
                        'end' not in rec):
                        
                        # 工序结束时间 = 开始时间 + 纯加工时间
                        # 这样等待时间会显示为工序之间的间隔
                        start_time = rec.get('start', self.current_time)
                        processing_time = rec.get('processing_time', 0.0)
                        if processing_time <= 0:
                            processing_time = rec.get('actual_duration', 0.0)
                        
                        if exact_completion_time is not None:
                            # 使用精确计算的完成时间（考虑了剩余时间的精确值）
                            # 但为了保持一致性，我们使用：开始时间 + 纯加工时间
                            rec['end'] = start_time + processing_time
                        else:
                            # 使用开始时间 + 纯加工时间
                            if processing_time > 0:
                                rec['end'] = start_time + processing_time
                            else:
                                rec['end'] = self.current_time
                        
                        # 保存总时间跨度（包括等待、故障等延迟）
                        end_time = rec.get('end', self.current_time)
                        rec['total_duration'] = end_time - start_time  # 总时间跨度（包括所有延迟）
                        # actual_duration 保持为纯加工时间（在_assign_job_to_machine中已设置）
                        # 如果actual_duration不存在，使用processing_time
                        if 'actual_duration' not in rec or rec.get('actual_duration', 0) <= 0:
                            rec['actual_duration'] = rec.get('processing_time', end_time - start_time)
                        
                        # 如果是被中断后恢复完成的，标记为恢复
                        if rec.get('interrupted', False):
                            rec['resumed'] = True
                        break
                
                # 🔥 职责边界：completed_operations 只能在第4阶段（advance阶段）修改
                # 这是时间推进的结果，不是分配的结果
                assert self._in_advance_phase, f"禁止在第3阶段修改 completed_operations！只能在第4阶段修改。当前尝试修改 job {job.id} 的 completed_operations"
                # 标记当前工序为已完成（用于部分顺序约束）
                job.completed_operations.add(completed_op_index)
                
                # 🔥 修复1：current_operation 的唯一合法更新点
                # 必须在 _complete_operation() 中更新，且这个函数只能在 _advance_machine_states() 中被调用
                job.current_operation += 1
                
                # 🔥 检查点4：断言检查 completed_operations 和 current_operation 的一致性
                # 在固定顺序工序模型里，这个断言非常有价值
                # 如果支持"灵活顺序 + 非连续完成"，可以稍微放宽
                assert job.current_operation == len(job.completed_operations), \
                    f"[检查点4错误] t={self.current_time:.2f}: 工件 {job.id} current_operation ({job.current_operation}) != len(completed_operations) ({len(job.completed_operations)})"
                
                # 🔥 修复2：completed == total → 强制 COMPLETED
                # 检查是否所有工序都已完成
                if len(job.completed_operations) >= len(job.operations):
                    # 工件完成
                    self._set_job_status_completed(job)
                    job.completion_time = self.current_time
                    self.completed_jobs.append(job)
                    self.jobs.remove(job)
                else:
                    # 还有未完成的工序，工件返回等待状态
                    # 下一个工序的索引会在创建运输请求时，从 _get_available_operations 中获取
                    self._set_job_status_waiting(job)
                    # 下次分配时，会根据 current_operation 和可用工序确定下一个工序
                    # 记录工件上一台机器（用于确定运输起始位置）
                    # 工件完成工序后，当前位置就是这台机器
                    job._last_machine_id = machine.id
                
                # 🔥 约束J3：加工完成时双向释放
                # 必须同时释放job.current_machine和machine.current_job
                machine.current_job = None  # 🔥 约束J3：释放machine.current_job
                job.current_machine = None  # 🔥 约束J3：同时释放job.current_machine（原子操作）
                self._set_machine_status_idle(machine, reason="加工完成")
                machine.remaining_time = 0.0
                
                # 🔥 约束J3：验证双向释放是否正确
                if job.current_machine is not None or machine.current_job is not None:
                    print(f"[Job约束J3错误] t={self.current_time:.2f}: 双向释放失败！job.current_machine={job.current_machine}, machine.current_job={machine.current_job}, 应该都是None")
                    # 强制修复
                    job.current_machine = None
                    machine.current_job = None
                
                # 改进：记录机器完成工序的精确时间，用于立即分配
                # 这样可以在机器刚完成时立即分配新任务，使用精确完成时间作为开始时间
                if exact_completion_time is not None:
                    machine._last_completion_time = exact_completion_time
                else:
                    machine._last_completion_time = self.current_time
    
    def get_state(self) -> np.ndarray:
        """获取当前状态向量"""
        # 1. 初始化状态列表
        state = []
        
        # 2. 机器状态 (one-hot编码)
        for machine in self.machines:
            # 3. 初始化机器状态
            machine_state = [0, 0, 0, 0]  # [idle, busy, broken, maintenance]
            if machine.status == MachineStatus.IDLE:
                machine_state[0] = 1
            elif machine.status == MachineStatus.BUSY:
                machine_state[1] = 1
            elif machine.status == MachineStatus.BROKEN:
                machine_state[2] = 1
            elif machine.status == MachineStatus.MAINTENANCE:
                machine_state[3] = 1
            state.extend(machine_state)
        
        # 工件状态，get_state() 只处理 self.jobs （待处理工件队列）中的工件
        # 4. 初始化工件状态
        for job in self.jobs:
            # 🔥 修复：必须基于 current_operation 计算进度（唯一和调度逻辑一致的进度定义）
            # ❌ 禁止：用 completed_operations 推断"当前工序"
            # ❌ 禁止：用 progress_normalized 作为机器能力判断依据
            # ❌ 禁止：在 observation 中"替代 current_operation"
            progress_normalized = job.current_operation / max(len(job.operations), 1)
            
            job_state = [
                # 归一化进度（当前工序索引 / 总工序数），基于 current_operation（唯一和调度逻辑一致）
                progress_normalized,
                # 工序优先级
                job.priority,
                # 状态标志（one-hot编码，只编码活跃状态）
                # 注意：COMPLETED和FAILED的工件会从self.jobs中移除，所以不需要编码
                1 if job.status == JobStatus.WAITING else 0,
                1 if job.status == JobStatus.TRANSPORT_PENDING else 0,
                1 if job.status == JobStatus.TRANSPORTING else 0,
                1 if job.status == JobStatus.READY else 0,
                1 if job.status == JobStatus.PROCESSING else 0
            ]
            state.extend(job_state)
        
        # 填充到固定长度（更新：每个工件状态从6维增加到7维：2维特征 + 5维状态one-hot）
        # 2维特征：进度归一化（当前工序索引/总工序数，基于 current_operation，唯一和调度逻辑一致）, priority
        # 5维状态：WAITING, TRANSPORT_PENDING, TRANSPORTING, READY, PROCESSING
        # 注意：COMPLETED和FAILED不需要编码，因为这些状态的工件会从self.jobs中移除
        # 注意：TRANSPORT_PENDING表示等待AGV接单，TRANSPORTING表示AGV正在运输中
        max_state_size = 4 * self.num_machines + 7 * self.max_jobs
        while len(state) < max_state_size:
            state.append(0)
        
        return np.array(state[:max_state_size], dtype=np.float32)

    def _load_initial_jobs_from_config(self, cfg: dict) -> None:
        """
        将配置文件中的 samples 转换为初始待处理工件。
        支持两种方式：
        1. 如果operations中指定了processing_time，直接使用
        2. 如果没有指定，从operation_time_table中查找对应的耗时
        """
        samples = cfg.get("samples", [])
        # 加载工序-耗时对照表
        operation_time_table = cfg.get("operation_time_table", {})
        
        next_id = 0
        for sample in samples:
            ops_in = sample.get("operations", [])
            operations = []
            for op in ops_in:
                # 支持两种格式：
                # 1. 字符串："OP0-0" - 从对照表查找
                # 2. 字典：{"type": "OP0-0"} - 从对照表查找
                # 3. 字典：{"type": "OP0-0", "processing_time": 8} - 直接使用指定值
                
                if isinstance(op, str):
                    # 字符串格式：灵活顺序的工序
                    op_type = op
                    pt = operation_time_table.get(op_type)
                    if pt is None:
                        continue
                    # 灵活顺序工序，没有position约束
                    operations.append({
                        'type': op_type, 
                        'processing_time': float(pt),
                        'position': None  # None表示灵活顺序
                    })
                elif isinstance(op, dict):
                    # 字典格式：支持固定位置或灵活顺序
                    op_type = op.get('type')
                    if op_type is None:
                        continue
                    
                    # 如果显式指定了processing_time，优先使用；否则从对照表查找
                    pt = op.get('processing_time')
                    if pt is None:
                        pt = operation_time_table.get(op_type)
                        if pt is None:
                            continue
                    
                    # 检查是否有position约束（固定位置）
                    position = op.get('position', None)  # None表示灵活顺序
                    
                    operations.append({
                        'type': op_type, 
                        'processing_time': float(pt),
                        'position': position  # 固定位置索引，None表示灵活顺序
                    })
                else:
                    continue
            
            if not operations:
                continue
            
            # 🔥 检查点1：确保 current_operation 在初始化时明确设置为 0
            # 即使是初始化阶段，也要非常明确
            job = Job(
                id=next_id,
                operations=operations,
                current_operation=0,  # 🔥 检查点1：明确初始化 current_operation = 0
                arrival_time=0.0,
                priority=1.0
            )
            self.jobs.append(job)
            next_id += 1
    
    def get_valid_actions(self) -> List[int]:
        """获取有效动作列表"""
        interrupted_actions = []      # 被中断的工序（最高优先级）
        fixed_position_actions = []   # 固定位置工序（第二优先级）
        flexible_actions = []         # 灵活顺序工序（最低优先级）
        
        # 动作空间: [机器ID, 工件索引] 的组合
        # 🔥 修复：建立job.id到动作索引的映射，避免ID和索引碰撞
        # 动作编码：action = machine_id * max_jobs + job_index
        # 其中job_index是self.jobs数组中的索引，用于动作空间编码
        # 但在调用_is_valid_assignment和_assign_job_to_machine时，使用job.id
        
        for machine_id in range(self.num_machines):
            for job_index in range(len(self.jobs)):  # job_index是数组索引，用于动作编码
                job = self.jobs[job_index]  # 通过索引获取job对象
                job_id = job.id  # 获取job的实际ID
                
                if self._is_valid_assignment(machine_id, job_id):  # 使用job.id进行验证
                    action = machine_id * self.max_jobs + job_index  # 动作编码使用索引
                    
                    # 检查是否是被中断的工序（最高优先级）
                    # 🔥 修复：从 schedule_log 获取正在处理的工序（替代已移除的 current_operation）
                    is_interrupted = False
                    if hasattr(job, 'interrupted_remaining_time') and job.interrupted_remaining_time:
                        # 从 schedule_log 中查找正在处理的工序
                        if hasattr(self, 'schedule_log') and self.schedule_log:
                            for rec in reversed(self.schedule_log):
                                if (rec.get('job_id') == job.id and 'end' not in rec):
                                    op_idx = rec.get('op_index')
                                    if op_idx is not None and op_idx in job.interrupted_remaining_time:
                                        is_interrupted = True
                                    break
                    
                    if is_interrupted:
                        interrupted_actions.append(action)
                    else:
                        # 检查是否有固定位置工序可以执行
                        # 获取这个作业当前可以执行的所有工序
                        available_ops = self._get_available_operations(job)
                        has_fixed_position = False #初始化标志，假设这个作业没有固定位置要求
                        #遍历这个作业当前可以执行的所有工序
                        for op_idx in available_ops:
                            #获取当前工序
                            op = job.operations[op_idx]
                            #检查这个工序是否是固定位置工序
                            if op.get('position') is not None:
                                # 检查这个固定位置工序是否可以被当前机器处理
                                if op.get('type') in self.machines[machine_id].capabilities:
                                    has_fixed_position = True #如果这个固定位置工序可以被当前机器处理，则设置标志为True
                                    break
                        #如果这个作业有固定位置工序，则添加到固定位置动作列表
                        if has_fixed_position:
                            fixed_position_actions.append(action)
                        else: #如果这个作业没有固定位置工序，则添加到灵活顺序动作列表
                            flexible_actions.append(action)
        
        # 按优先级排序：被中断的工序 > 固定位置工序 > 灵活顺序工序
        valid_actions = interrupted_actions + fixed_position_actions + flexible_actions
        
        # 添加"等待"动作
        valid_actions.append(self.num_machines * self.max_jobs)
        
        return valid_actions
    
    def _is_valid_assignment(self, machine_id: int, job_id: int) -> bool:
        """
        检查机器-工件分配是否有效
        
        Args:
            machine_id: 机器ID（数组索引）
            job_id: 工件ID（job.id，不是数组索引）
        
        🔥 修复：统一使用job.id，移除索引兼容逻辑
        """
        # 检查机器ID是否在有效范围内
        if machine_id >= len(self.machines):
            return False
        
        # 🔥 修复：通过job.id查找工件，不再使用数组索引
        job = next((j for j in self.jobs if j.id == job_id), None)
        if job is None:
            return False
        
        machine = self.machines[machine_id]
        
        # 检查机器是否空闲且未故障
        if machine.status != MachineStatus.IDLE:
            return False
        
        # 检查机器是否在故障期间（额外检查故障日志，确保故障期间不能分配任务）
        for failure in getattr(self, 'machine_failure_log', []):
            if (failure['machine_id'] == machine_id and 
                failure['start'] <= self.current_time < failure['end']):
                # 机器当前在故障期间，不能分配任务
                return False
        
        # 🔥 两阶段提交：检查锁定状态（必须在合法性判断中检查）
        if job.is_locked:
            return False
        
        # 🔥 改动1：检查Machine锁定状态（防止同一时间步两个Job被分配到同一Machine）
        # 如果没有 Machine.is_locked，会出现同一时间步两个 job 都被 commit 到同一 machine
        # 导致一个机器同时加工两个工件（甘特图冲突）
        if machine.is_locked:
                return False
        
        # 检查工件状态：允许WAITING（生成运输请求）或READY（已运输到位，可以开始加工）
        if job.status not in [JobStatus.WAITING, JobStatus.READY]:
            return False
        
        # 🔥 约束J1：加工时间互斥 - 如果job正在加工，禁止再次分配
        # 检查方式1：如果job.current_machine不为None，禁止再次分配
        if job.current_machine is not None:
            return False
        
        # 检查方式2：如果job.status == PROCESSING，禁止分配
        if job.status == JobStatus.PROCESSING:
            return False
        
        # 修复：检查该工件是否正在其他机器上处理（防止同一工件的不同工序并行处理）
        # 关键：一个工件的不同工序不能同时执行，必须等上一个工序完成
        for m in self.machines:
            if m.current_job == job.id and m.id != machine_id:
                # 该工件正在其他机器上处理，不能再次分配
                return False
        
        # 额外检查：如果工件状态是TRANSPORT_PENDING或TRANSPORTING，说明正在运输中
        # 不能再次分配（即使current_job检查通过，也要确保状态一致）
        # 注意：TRANSPORT_PENDING表示等待AGV接单，TRANSPORTING表示AGV正在运输中
        if job.status in [JobStatus.TRANSPORT_PENDING, JobStatus.TRANSPORTING]:
            # 工件正在运输中，不能再次分配
            return False
        
        # 检查是否有可执行的工序（考虑部分顺序约束）
        available_ops = self._get_available_operations(job)
        if not available_ops:
            return False
        
        # 检查机器是否能处理任一可执行的工序
        # 优先检查固定位置工序（available_ops中固定位置工序在前）
        for op_idx in available_ops:
            op = job.operations[op_idx]
            if op.get('type') in machine.capabilities:
                return True
        
        return False
    
    def _get_available_operations(self, job: Job) -> List[int]:
        """
        获取当前可以执行的工序索引列表（考虑部分顺序约束）
        
        🔥 修复3：所有"可执行工序"的推导必须基于 current_operation
        - 绝对禁止用 len(completed_operations) 或 max(completed_operations) + 1 作为"当前工序"的来源
        - 必须使用 job.current_operation
        
        规则：
        1. position表示该工序是工件的第几个工序（从0开始）
           - position: 0 表示第1个工序
           - position: 1 表示第2个工序
           - 以此类推
        2. 固定位置工序必须在对应的顺序位置执行
           - 如果当前工序索引是N，下一个必须是position=N的固定位置工序（如果存在）
           - 灵活顺序工序不会影响固定位置工序的顺序位置
        3. 灵活顺序工序可以在任意时间执行（只要满足固定位置约束）
        
        优先级：
        - 固定位置工序优先于灵活顺序工序
        - 固定位置工序按position值从小到大排序
        
        Returns:
            可执行的工序索引列表（固定位置工序在前，灵活顺序工序在后）
        """
        # 🔥 修复3：必须基于 current_operation，不能用 len(completed_operations)
        current_op_index = job.current_operation  # 当前正在处理的工序索引
        
        fixed_position_ops = []  # 固定位置工序
        flexible_ops = []        # 灵活顺序工序
        
        for idx, op in enumerate(job.operations):
            # 跳过已完成的工序
            if idx in job.completed_operations:
                continue
            
            position = op.get('position', None)
            
            if position is not None:
                # 固定位置的工序
                # position表示该工序必须是工件的第(position+1)个工序
                # 🔥 修复3：如果当前工序索引是current_op_index，下一个必须是position=current_op_index的工序
                if position == current_op_index:
                    # 这个固定位置工序正好是下一个应该执行的工序
                    fixed_position_ops.append(idx)
                elif position < current_op_index:
                    # 这个固定位置工序应该已经执行了，但还没执行（可能是错误状态）
                    # 关键修复：不应该允许执行，因为这违反了顺序约束
                    # 如果允许执行，会导致顺序混乱（例如OP2-3在OP0-0之前执行）
                    # 应该跳过，或者至少不应该添加到可用工序列表
                    # 如果确实需要处理这种情况，应该在更高层进行错误恢复
                    pass  # 不添加到可用工序列表，保持顺序约束
                # position > current_op_index 的固定位置工序还不能执行
            else:
                # 灵活顺序的工序：可以在任意时间执行
                # 🔥 修复3：但需要检查：如果下一个应该是固定位置工序（position=current_op_index），
                # 则灵活顺序工序不能执行
                next_fixed_position = None
                for other_idx, other_op in enumerate(job.operations):
                    if other_idx in job.completed_operations:
                        continue
                    other_position = other_op.get('position', None)
                    if other_position == current_op_index:
                        next_fixed_position = other_idx
                        break
                
                # 如果下一个应该是固定位置工序，灵活顺序工序不能执行
                if next_fixed_position is None:
                    flexible_ops.append(idx)
        
        # 对固定位置工序按position排序
        fixed_position_ops.sort(key=lambda idx: job.operations[idx].get('position', float('inf')))
        
        # 返回：固定位置工序在前，灵活顺序工序在后
        return fixed_position_ops + flexible_ops
    
    def get_next_collectable_operation(self, job: Job) -> Optional[int]:
        """
        获取下一个应该收集的工序索引（用于 Manager 收集任务）
        
        原则：
        - Environment：定义"哪些工序合法" + "下一个应该收集哪个"
        - Manager：只决定"是否释放"
        
        规则：
        1. 如果存在固定位置工序（position == completed_count），返回第一个固定位置工序
        2. 否则，如果存在灵活顺序工序，返回第一个灵活顺序工序
        3. 如果都不存在，返回 None
        
        Args:
            job: 工件对象
            
        Returns:
            下一个应该收集的工序索引，如果不存在则返回 None
        """
        available_ops = self._get_available_operations(job)
        if not available_ops:
            return None
        
        # _get_available_operations 已经返回了排序后的列表：
        # 固定位置工序在前，灵活顺序工序在后
        # 第一个就是下一个应该收集的工序
        next_op_idx = available_ops[0]
        
        # 验证：确保只返回一个工序（同一工件只能有一个任务）
        # 这个逻辑已经在 _get_available_operations 中处理了
        return next_op_idx
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """执行一步动作"""
        self.episode_step += 1
        reward = 0.0
        done = False
        info = {}
        
        # 解析动作
        if action == self.num_machines * self.max_jobs:
            # 等待动作
            pass
        else: #动作解码
            machine_id = action // self.max_jobs
            job_index = action % self.max_jobs  # job_index是数组索引，用于动作解码
            
            # 🔥 修复：从动作索引转换为job.id，避免ID和索引碰撞
            if job_index >= len(self.jobs):
                # 动作索引超出范围，跳过
                pass
            else:
                job = self.jobs[job_index]  # 通过索引获取job对象
                job_id = job.id  # 获取job的实际ID
            
            # 允许READY状态的工件被分配（已运输到位）
                if self._is_valid_assignment(machine_id, job_id):  # 使用job.id进行验证
                # 如果是READY状态，直接开始加工；如果是WAITING状态，会在execute_allocation_plan中生成运输请求
                    if job.status == JobStatus.READY:
                        self._assign_job_to_machine(machine_id, job_id)  # 使用job.id
                reward += 10.0  # 成功分配奖励
        
        # 原则4：状态自愈钩子 - 检查所有 TRANSPORT_PENDING 状态的工件是否有对应的活跃请求
        # 这不是 hack，这是离散事件系统的标准做法
        self.reconcile_transport_state()
        
        # 🔥 两阶段提交：在一个时间步内，先收集所有决策，再统一处理
        # 1. 决策阶段：收集所有待处理的分配（只收集，不执行）
        # 清空缓冲区（新时间步开始）
        self.pending_machine_assignments.clear()
        self.pending_transport_assignments.clear()
        
        # 🔥 4阶段架构：一个time step内，只允许一个地方推进状态
        # 阶段1：决策阶段（collect）- 不能改状态
        # 阶段2：冻结阶段（lock）- 不能改状态
        # 阶段3：提交分配阶段（commit assignments）- 可以改状态（分配相关的状态）
        # 阶段4：推进时间阶段（advance simulation）- 可以改状态（时间推进相关的状态）
        
        # ========== 阶段1：决策阶段（collect）- 只收集，不执行 ==========
        # 处理运输请求（只收集AGV分配，不执行）
        if len(self.transport_queue.pending_requests) > 0 or len(self.transport_queue.active_requests) > 0:
            print(f"[TransportDebug] t={self.current_time:.2f}, 处理运输请求: 待处理={len(self.transport_queue.pending_requests)}, 进行中={len(self.transport_queue.active_requests)}")
        self._collect_transport_assignments()  # 只收集，不执行
        
        # Machine 层主动拉取 READY 工件（只收集，不执行）
        # 在重构中移除了 READY 进入 TaskPool 的逻辑，但 Machine 层需要主动处理 READY 状态的工件
        self._assign_ready_jobs_to_idle_machines()  # 只收集，不执行
        
        # ========== 阶段2：冻结阶段（lock）- 立即锁定资源 ==========
        self._freeze_pending_assignments()
        
        # ========== 阶段3：提交分配阶段（commit assignments）- 统一更新分配相关的状态 ==========
        self._commit_pending_assignments()
        
        # ========== 阶段4：推进时间阶段（advance simulation）- 推进时间并更新状态 ==========
        # 🔥 所有时间推进相关的状态更新都在这里执行：
        # - _advance_transport() - 推进运输进度
        # - _advance_machine_states() - 推进机器加工进度
        # - completed_operations 更新
        # - transport 完成
        
        # 🔥 职责边界：第4阶段只允许时间推进相关的状态修改
        # ✅ 允许：completed_operations
        # ✅ 允许：PROCESSING → WAITING/COMPLETED
        # ✅ 允许：TRANSPORTING → READY
        # ❌ 禁止：READY → PROCESSING（只能第3阶段）
        # ❌ 禁止：IDLE → BUSY（只能第3阶段）
        
        # 🔥 顺序依赖（硬约束）：执行顺序必须固定，永远不要改变！
        # 原因：
        # 1. 先推进运输（advance_transport）：让工件到达机器（TRANSPORTING → READY）
        #    - 如果先推进机器，机器完成加工后，工件可能立即被调度，但此时运输可能还没完成
        # 2. 再推进机器（advance_machine）：完成工序（PROCESSING → WAITING/COMPLETED）
        #    - 如果先推进运输，工件到达机器（READY），然后机器完成加工，这样逻辑更合理
        # 3. 最后更新时间：确保所有advance都基于当前时间步
        # 
        # 如果顺序不同，会导致：
        # - READY 在同一时间步被 machine 立即消耗（如果先 advance_machine）
        # - machine 完成后立即被当成 READY 再次调度（如果顺序错误）
        # 
        # ✅ 唯一正确顺序（永远不要反过来）：
        # 1. advance_transport
        # 2. advance_machine
        # 3. 更新时间
        
        # 🔥 步骤1：先推进运输进度（让工件到达机器）
        self._advance_transport()  # 推进运输进度：TRANSPORTING → READY
        
        # 🔥 步骤2：再推进机器加工进度（完成工序）
        # 🔥 关键：在advance阶段开始前，记录机器的初始状态和剩余时间
        # 用于正确计算机器利用率（不能用advance后的状态）
        machine_initial_states = []
        for idx, machine in enumerate(self.machines):
            machine_initial_states.append({
                'was_busy': machine.status == MachineStatus.BUSY,
                'remaining_time_at_start': machine.remaining_time if machine.status == MachineStatus.BUSY else 0.0
            })
        
        self._advance_machine_states()  # 推进机器加工进度：PROCESSING → WAITING/COMPLETED
        
        # 🔥 步骤3：最后更新时间（确保所有advance都基于当前时间步）
        self.current_time += self.time_step
        
        # 🔥 统计当前时间步机器忙碌时长（用于平均利用率）
        # 必须在第4阶段结束后计算，此时所有状态更新已完成，current_time已更新
        # 🔥 关键修复：使用时间步开始时的状态，而不是结束时的状态
        # 因为机器可能在时间步中途完成工序，状态变为IDLE，但实际在前半段是BUSY的
        # 确保属性已初始化
        if not hasattr(self, 'machine_busy_time'):
            self.machine_busy_time = [0.0] * self.num_machines
        if not hasattr(self, 'machine_utilization'):
            self.machine_utilization = [0.0] * self.num_machines
        
        # 🔥 正确统计：使用时间步开始时的状态和剩余时间
        # 不能用advance后的状态，必须用"本时间步开始时的状态 + 剩余时间"
        for idx, machine in enumerate(self.machines):
            initial_state = machine_initial_states[idx]
            if initial_state['was_busy']:
                # 机器在时间步开始时是BUSY的
                # 实际忙碌时间 = min(剩余时间, time_step)
                # 这样即使机器在时间步中途完成，也能正确统计前半段的忙碌时间
                remaining_time_at_start = initial_state['remaining_time_at_start']
                busy_time = min(self.time_step, remaining_time_at_start)
                self.machine_busy_time[idx] += busy_time
        
        # 计算机器利用率（基于更新后的current_time）
        elapsed_time = self.current_time if self.current_time > 0 else self.time_step
        if elapsed_time > 0:
            for idx in range(self.num_machines):
                self.machine_utilization[idx] = self.machine_busy_time[idx] / elapsed_time
        
        # 🔥 职责边界：清除第4阶段标志
        self._in_advance_phase = False
        self._in_commit_phase = False
        
        # 🔥 锁的生命周期：在advance阶段结束后统一解锁所有资源
        # 锁的作用是保护整个时间步，包括advance阶段
        # 如果在commit阶段就解锁，advance阶段可能有其他函数（如debug/helper/filter）
        # 看到job未锁，会错误地认为job可以再次被收集
        # 
        # 正确生命周期：
        # - lock：freeze阶段开始
        # - unlock：advance阶段结束之后（这里）
        for assignment in self.pending_machine_assignments:
            job_id = assignment['job_id']
            machine_id = assignment['machine_id']
            job = next((j for j in self.jobs if j.id == job_id), None)
            machine = self.machines[machine_id] if machine_id < len(self.machines) else None
            if job and job.is_locked:
                job.is_locked = False
                job.locked_by = None
                print(f"[锁生命周期] t={self.current_time:.2f}: 解锁工件 {job_id}（advance阶段结束后）")
            if machine and machine.is_locked:
                machine.is_locked = False
                print(f"[锁生命周期] t={self.current_time:.2f}: 解锁机器 {machine_id}（advance阶段结束后）")
        
        for assignment in self.pending_transport_assignments:
            agv_id = assignment['agv_id']
            if agv_id < len(self.agvs):
                agv = self.agvs[agv_id]
                if agv.is_locked:
                    agv.is_locked = False
                    print(f"[锁生命周期] t={self.current_time:.2f}: 解锁AGV {agv_id}（advance阶段结束后）")
        
        # 计算奖励
        reward += self._calculate_reward()
        
        # 检查终止条件：
        # 1. 超过时间范围
        # 2. 所有任务完成（包括等待和处理中的任务）
        # 3. 没有待处理的事件（通过外部传入的event_stream检查）
        all_jobs_completed = (len(self.jobs) == 0 and 
                             all(m.status != MachineStatus.BUSY for m in self.machines))
        
        if self.current_time >= self.time_horizon:
            done = True
            self._calculate_final_metrics()
        elif all_jobs_completed:
            # 所有任务完成，但需要检查是否还有待处理的事件
            # 如果外部传入的event_stream，会在外部检查
            # 这里先标记为完成，由外部决定是否真的结束
            done = True
            self._calculate_final_metrics()
        
        # 🔥 4阶段架构：时间已在第4阶段推进，这里不再重复更新
        # self.current_time += self.time_step  # 已移到第4阶段
        self.total_reward += reward
        
        # 获取新状态
        next_state = self.get_state()
        
        # 确保性能指标属性已初始化
        if not hasattr(self, 'makespan'):
            self.makespan = 0.0
        if not hasattr(self, 'total_tardiness'):
            self.total_tardiness = 0.0
        if not hasattr(self, 'completed_jobs'):
            self.completed_jobs = []
        if not hasattr(self, 'failed_jobs'):
            self.failed_jobs = []
        if not hasattr(self, 'machine_utilization'):
            self.machine_utilization = [0.0] * self.num_machines
        
        info = {
            'makespan': self.makespan,
            'total_tardiness': self.total_tardiness,
            'machine_utilization': self.machine_utilization.copy(),
            'completed_jobs': len(self.completed_jobs),
            'failed_jobs': len(self.failed_jobs)
        }
        
        return next_state, reward, done, info
    
    def _assign_job_to_machine(self, machine_id: int, job_id: int):
        """
        将工件分配给机器（开始加工）
        
        注意：此方法只处理READY状态的工件（已运输到位）
        重要：必须使用运输请求中指定的机器ID和工序索引，不能重新选择机器
        
        Args:
            machine_id: 机器ID（数组索引）
            job_id: 工件ID（job.id，不是数组索引）
        
        🔥 修复：统一使用job.id，移除索引兼容逻辑，避免静默数据破坏
        """
        machine = self.machines[machine_id]
        
        # 🔥 修复：统一使用job.id，不再兼容数组索引
        # job_id必须是job.id，通过id查找工件
        job = next((j for j in self.jobs if j.id == job_id), None)
        if job is None:
            print(f"[错误] t={self.current_time:.2f}: 找不到ID为{job_id}的工件")
            return  # 找不到工件，直接返回
        
        # 🔥 两阶段提交：检查锁定状态（必须在合法性判断中检查）
        if job.is_locked:
            print(f"[Job锁定] t={self.current_time:.2f}: 工件 {job.id} 已被锁定（locked_by={job.locked_by}），禁止再次分配")
            return
        
        # 🔥 约束J1：加工时间互斥 - 如果job正在加工，禁止再次分配
        # 检查方式1：如果job.current_machine不为None，禁止再次分配
        if job.current_machine is not None:
            print(f"[Job约束J1] t={self.current_time:.2f}: 工件 {job.id} 正在机器 {job.current_machine} 上加工，禁止再次分配到机器 {machine_id}")
            return
        
        # 检查方式2：如果job.status == PROCESSING，禁止分配
        if job.status == JobStatus.PROCESSING:
            print(f"[Job约束J1] t={self.current_time:.2f}: 工件 {job.id} 状态为PROCESSING，禁止再次分配")
            return
        
        # 只处理READY状态的工件（已运输到位）
        if job.status != JobStatus.READY:
            return
        
        # 关键检查：确保该工件没有正在其他机器上处理（防止同一工件的不同工序并行处理）
        # 一个工件的不同工序不能同时执行，必须等上一个工序完成
        for m in self.machines:
            if m.current_job == job.id and m.id != machine_id:
                # 该工件正在其他机器上处理，不能再次分配
                print(f"[Job约束J1] t={self.current_time:.2f}: 工件 {job.id} 正在机器 {m.id} 上处理，禁止再次分配到机器 {machine_id}")
                return
        
        # 关键约束：对于 READY 状态的工件，应该从运输记录中获取工序索引
        # 查找该工件该工序的运输记录，获取 operation_index
        selected_op_idx = None
        if hasattr(self, 'transport_log') and self.transport_log:
            for transport in reversed(self.transport_log):
                if (transport['job_id'] == job.id and 
                    transport['target_machine_id'] == machine_id and
                    'end' in transport and transport['end'] <= self.current_time):
                    # 找到该工件运输到这个机器的运输记录，使用其工序索引
                    selected_op_idx = transport.get('op_index')
                    break
        
        if selected_op_idx is None:
            # 🔥 修复：如果找不到运输记录，使用第一个可用工序（替代已移除的 current_operation）
            # 这不应该发生，因为 READY 状态应该是在运输完成后设置的
            # 但如果发生了，使用第一个可用工序作为后备
                available_ops = self._get_available_operations(job)
        if available_ops:
                    selected_op_idx = available_ops[0]
        else:
                # 无法确定工序索引，返回
                return
        
        # 获取可执行的工序（考虑部分顺序约束）
        # available_ops 已经按优先级排序：固定位置工序在前，灵活顺序工序在后
        available_ops = self._get_available_operations(job)
        if not available_ops:
            return
        
        # 验证该工序是否可执行
        if selected_op_idx not in available_ops:
            # 工序不可执行（可能依赖未完成的工序），返回错误
            return
        
        # 验证机器是否能处理该工序
        # 这是关键检查：确保工件在正确的机器上（运输请求中指定的机器）
        op = job.operations[selected_op_idx]
        operation_type = op.get('type') if isinstance(op, dict) else op
        if operation_type not in machine.capabilities:
            # 机器不能处理该工序，这不应该发生，因为在创建运输请求时已经检查过
            # 但如果发生了，说明存在逻辑不一致（例如历史代码遗留的错误运输记录）
            print(f"错误：工件 {job.id} 的工序 {selected_op_idx} 类型 {operation_type} 不能在机器 {machine_id} 上处理")
            print(f"  可能原因：运输请求中的目标机器ID与工序类型不匹配")
            print(f"  机器 {machine_id} 的能力: {machine.capabilities}")
            # 直接返回，拒绝本次分配
            return
        
        # 使用指定的工序索引（不能重新选择）
        
        if selected_op_idx is None:
            return
        
        # 关键约束：开始加工时，使用 selected_op_idx 进行加工
        current_op = job.operations[selected_op_idx]
        # 统一使用 processing_time 字段
        # 配置时长：从配置中读取的原始处理时间（不考虑机器效率，这是标准配置时间）
        original_processing_time = float(current_op.get('processing_time', 0.0))
        # 修复：移除机器效率参数，默认全部为1.0（不再除以efficiency）
        base_processing_time = original_processing_time
        
        # 检查是否是中断后恢复的工序
        is_resumed = False
        remaining_time = None
        for rec in reversed(self.schedule_log):
            if (rec.get('job_id') == job.id and
                rec.get('op_index') == selected_op_idx and
                rec.get('interrupted', False)):
                is_resumed = True
                remaining_time = rec.get('remaining_time', None)
                break
        
        # 🔥 两阶段提交：决策阶段 - 只收集到缓冲区，不执行
        # 🔥 唯一性校验：检查该工件是否已经在缓冲区中
        for existing in self.pending_machine_assignments:
            if existing['job_id'] == job_id:
                print(f"[两阶段提交-错误] t={self.current_time:.2f}: 工件 {job_id} 已在缓冲区中 (机器={existing['machine_id']})，拒绝重复添加 (机器={machine_id})")
                return  # 拒绝重复添加
        
        # 收集分配信息到缓冲区，等待统一处理
        self.pending_machine_assignments.append({
            'machine_id': machine_id,
            'job_id': job_id,
            'operation_id': selected_op_idx,
            'processing_time': remaining_time if (is_resumed and remaining_time is not None) else base_processing_time,
            'is_resumed': is_resumed,
            'original_processing_time': original_processing_time
        })
        
        print(f"[两阶段提交-决策] t={self.current_time:.2f}: 收集机器分配 (机器={machine_id}, 工件={job_id}, 工序={selected_op_idx}) 到缓冲区")
        return  # 🔥 只收集，不执行，等待统一处理
    
    def _calculate_reward(self) -> float:
        """计算奖励函数"""
        reward = 0.0
        
        # 完成工件奖励 = 完成工件数 * 50.0
        reward += len(self.completed_jobs) * 50.0
        
        # 机器利用率奖励
        # 机器利用率奖励 = 机器利用率 * 5.0
        # 机器利用率 = 忙碌机器数 / 总机器数
        # 这个奖励项平衡了"尽可能多分配"和"合理分配"之间的矛盾
        busy_machines = sum(1 for m in self.machines if m.status == MachineStatus.BUSY)
        utilization_reward = (busy_machines / len(self.machines)) * 5.0
        reward += utilization_reward
        
        # 惩罚等待时间
        # 等待时间奖励 = 等待工件数 * -2.0
        waiting_jobs = sum(1 for j in self.jobs if j.status == JobStatus.WAITING)
        reward -= waiting_jobs * 2.0
        
        # 惩罚机器故障
        # 机器故障惩罚 = 故障机器数 * 10.0
        broken_machines = sum(1 for m in self.machines if m.status == MachineStatus.BROKEN)
        reward -= broken_machines * 10.0
        
        return reward
    
    def _calculate_final_metrics(self):
        """计算最终性能指标"""
        if self.completed_jobs:
            self.makespan = max(job.completion_time for job in self.completed_jobs)
            
            # 计算总延迟时间
            for job in self.completed_jobs:
                total_time = 0.0
                for op in job.operations:
                    # 统一使用 processing_time 字段
                    total_time += float(op.get('processing_time', 0.0))
                due_date = job.arrival_time + total_time
                tardiness = max(0, job.completion_time - due_date)
                self.total_tardiness += tardiness
        
        # 计算机器利用率
        # 确保属性已初始化
        if not hasattr(self, 'machine_busy_time'):
            self.machine_busy_time = [0.0] * self.num_machines
        if not hasattr(self, 'machine_utilization'):
            self.machine_utilization = [0.0] * self.num_machines
        
        elapsed_time = self.current_time if self.current_time > 0 else self.time_step
        for i in range(self.num_machines):
            self.machine_utilization[i] = self.machine_busy_time[i] / max(elapsed_time, 1e-6)
    
    def reset(self) -> np.ndarray:
        """重置环境"""
        # 保存配置路径、时间步长和AGV数量
        config_path = getattr(self, '_config_path', None)
        time_step = getattr(self, 'time_step', 0.1)
        num_agvs = getattr(self, 'num_agvs', 1)
        self.__init__(self.num_machines, self.max_jobs, self.operation_types, self.time_horizon, time_step, config_path, num_agvs)
        return self.get_state()
    
    def get_schedule_data(self) -> List[Dict]:
        """
        获取调度数据用于生成甘特图
        
        Returns:
            调度数据列表，每个元素包含：job_id, machine_id, start, end, op_index, op_type等
        """
        schedule_data = []
        
        # 添加机器故障时间段到甘特图（先添加，确保在甘特图中正确显示）
        if hasattr(self, 'machine_failure_log') and self.machine_failure_log:
            for failure in self.machine_failure_log:
                # 计算实际故障持续时间（end - start）
                failure_start = failure['start']
                failure_end = failure['end']
                failure_duration = failure_end - failure_start
                
                # 确保故障时长正确（如果计算出的duration为0或负数，使用repair_time重新计算）
                if failure_duration <= 0:
                    repair_time = failure.get('repair_time', 0.0)
                    failure_duration = repair_time
                    failure_end = failure_start + repair_time
                
                schedule_data.append({
                    'job_id': -1,  # 使用-1表示机器故障
                    'machine_id': failure['machine_id'],
                    'op_index': -1,
                    'op_type': '故障',
                    'machine_capabilities': [],
                    'start': failure_start,
                    'end': failure_end,
                    'duration': failure_duration,  # 使用实际计算的持续时间
                    'original_duration': failure.get('repair_time', failure_duration),
                    'actual_duration': failure_duration,
                    'interrupted': False,
                    'is_failure': True  # 标记为故障
                })
        
        # 添加机器维护时间段
        if hasattr(self, 'machine_maintenance_log') and self.machine_maintenance_log:
            for maintenance in self.machine_maintenance_log:
                maint_start = maintenance['start']
                maint_end = maintenance['end']
                duration = max(0.0, maint_end - maint_start)
                schedule_data.append({
                    'job_id': -2,  # 使用-2 表示维护
                    'machine_id': maintenance['machine_id'],
                    'op_index': -1,
                    'op_type': '维护',
                    'machine_capabilities': [],
                    'start': maint_start,
                    'end': maint_end,
                    'duration': duration,
                    'original_duration': duration,
                    'actual_duration': duration,
                    'interrupted': False,
                    'is_maintenance': True
                })
        
        # 添加AGV运输任务到甘特图
        # 运输任务显示在目标机器上，作为独立的条形
        # 注意：需要确保同一AGV或同一目标机器上的运输任务不重叠
        if hasattr(self, 'transport_log') and self.transport_log:
            # 去重：确保每个工件-工序组合只有一个运输任务
            # 关键修复：一个工序只能有一个运输任务，只按(job_id, op_index)去重
            # 如果同一个工件-工序有多个运输任务（可能因为Machine Agent改变选择或运输请求被重新创建），
            # 保留时间最早的（或最合理的）
            unique_transports = {}  # {(job_id, op_index): transport}
            
            for transport in self.transport_log:
                # 修复：只按工件ID和工序索引去重，不包含目标机器ID
                # 因为一个工序只能有一个运输任务，即使目标机器不同，也应该只保留一个
                key = (transport['job_id'], transport['op_index'])
                
                if key not in unique_transports:
                    # 第一次遇到这个组合，直接添加
                    unique_transports[key] = transport
                else:
                    # 已存在，选择时间更合理的（优先选择非零时间的运输任务）
                    existing = unique_transports[key]
                    existing_duration = existing['end'] - existing['start']
                    new_duration = transport['end'] - transport['start']
                    
                    # 如果新运输任务不是零时间，或者现有的是零时间，则替换
                    if new_duration > 0 and existing_duration == 0:
                        unique_transports[key] = transport
                    elif new_duration == 0 and existing_duration > 0:
                        # 保持现有的非零时间运输任务
                        pass
                    else:
                        # 都是零时间或都是非零时间，选择开始时间更早的
                        if transport['start'] < existing['start']:
                            unique_transports[key] = transport
            
            # 按目标机器分组AGV任务（因为AGV任务显示在目标机器上）
            # 同时考虑AGV ID，确保同一AGV的任务不重叠
            transports_by_machine = {}  # {machine_id: [transports]}
            transports_by_agv = {}  # {agv_id: [transports]}，用于检查同一AGV的任务不重叠
            
            for transport in unique_transports.values():
                target_machine_id = transport['target_machine_id']
                agv_id = transport.get('agv_id', -1)
                
                # 按目标机器分组
                if target_machine_id not in transports_by_machine:
                    transports_by_machine[target_machine_id] = []
                transports_by_machine[target_machine_id].append(transport)
                
                # 按AGV ID分组（如果AGV ID有效）
                if agv_id >= 0:
                    if agv_id not in transports_by_agv:
                        transports_by_agv[agv_id] = []
                    transports_by_agv[agv_id].append(transport)
            
            # 处理每个目标机器上的AGV任务，确保不重叠
            for target_machine_id, transports in transports_by_machine.items():
                # 按开始时间排序（如果开始时间相同，按结束时间排序）
                transports.sort(key=lambda x: (x['start'], x['end']))
                
                # 确保同一目标机器上的AGV任务不重叠
                # 如果下一个任务的开始时间 < 上一个任务的结束时间，调整开始时间
                for i in range(1, len(transports)):
                    prev_end = transports[i-1]['end']
                    curr_start = transports[i]['start']
                    
                    if curr_start < prev_end:
                        # 调整当前任务的开始时间，确保不重叠
                        transports[i]['start'] = prev_end
                        # 重新计算结束时间（保持运输时长不变）
                        transport_duration = transports[i]['end'] - curr_start
                        transports[i]['end'] = prev_end + transport_duration
                
                # 添加到schedule_data
                for transport in transports:
                    transport_start = transport['start']
                    transport_end = transport['end']
                    transport_duration = transport_end - transport_start
                    source_location = transport['source_location']
                    source_str = f"机器{source_location}" if source_location >= 0 else "仓库"
                    
                    schedule_data.append({
                        'job_id': transport['job_id'],
                        'machine_id': target_machine_id,  # 显示在目标机器上
                        'op_index': transport['op_index'],
                        'op_type': f"运输→机器{target_machine_id}",  # 标识为运输任务
                        'machine_capabilities': [],
                        'start': transport_start,
                        'end': transport_end,
                        'duration': transport_duration,
                        'original_duration': transport_duration,
                        'actual_duration': transport_duration,
                        'interrupted': False,
                        'is_transport': True,  # 标记为运输任务
                        'source_location': source_location,
                        'agv_id': transport.get('agv_id', -1)
                    })
        
        # 先收集所有工序数据
        operations_by_machine = {}  # {machine_id: [operations]}
        
        for rec in self.schedule_log:
            # 如果记录没有结束时间，使用当前时间
            end_time = rec.get('end', self.current_time)
            
            # 检查是否有后续恢复记录（同一工件同一工序，但resumed=True）
            is_resumed = rec.get('resumed', False)
            is_interrupted = rec.get('interrupted', False)
            
            # 修复：实际时长 = 结束时间 - 开始时间（总时间跨度）
            actual_execution_duration = end_time - rec['start']
            rec['actual_duration'] = actual_execution_duration
            
            # 计算显示时长（用于甘特图条形长度）
            # 使用纯加工时间（processing_time），这样等待时间会显示为工序之间的间隔
            processing_time = rec.get('processing_time', 0.0)
            if processing_time <= 0:
                processing_time = rec.get('actual_duration', 0.0)
            if processing_time <= 0:
                # 如果没有纯加工时间，回退到配置时长
                original_duration = rec.get('original_duration', 0.0)
                if original_duration > 0:
                    processing_time = original_duration
                else:
                    processing_time = actual_execution_duration
            
            # 条形长度 = 纯加工时间
            duration = processing_time
            
            # 获取工序类型（如 "OP0-0"），如果没有则使用索引
            op_type = rec.get('op_type', f'OP{rec.get("op_index", 0)}')
            
            # 工序开始时间：实际开始加工的时间（运输完成时间，如果有运输）
            # 工序结束时间：开始时间 + 纯加工时间
            # 这样等待时间会显示为工序之间的间隔
            task_start = rec['start']  # 实际开始加工的时间
            task_end = task_start + processing_time  # 开始时间 + 纯加工时间
            
            machine_id = rec['machine_id']
            if machine_id not in operations_by_machine:
                operations_by_machine[machine_id] = []
            
            operations_by_machine[machine_id].append({
                'job_id': rec['job_id'],
                'machine_id': machine_id,
                'op_index': rec.get('op_index', 0),
                'op_type': op_type,  # 工序类型（如 "OP0-0"）
                'machine_capabilities': rec.get('machine_capabilities', []),  # 机器能力
                'start': task_start,  # 实际开始加工的时间（运输完成时间，如果有运输）
                'end': task_end,  # 开始时间 + 纯加工时间
                'duration': duration,  # 显示时长（纯加工时间，用于甘特图条形长度）
                'original_duration': rec.get('original_duration', 0.0),  # 配置时长：从配置中读取的原始处理时间
                'actual_duration': processing_time,  # 纯加工时间
                'processing_time': processing_time,  # 纯加工时间（用于可视化）
                'interrupted': rec.get('interrupted', False),
                'resumed': is_resumed
            })
        
        # 对每个机器上的工序进行排序，并确保不重叠
        # 同时确保工序开始时间 = 对应AGV运输任务的结束时间
        # 收集所有机器的运输任务和工序，统一处理
        all_machine_tasks = {}  # {machine_id: {'transports': [...], 'operations': [...]}}
        
        # 收集所有运输任务
        for item in schedule_data:
            if item.get('is_transport', False):
                machine_id = item.get('machine_id')
                if machine_id not in all_machine_tasks:
                    all_machine_tasks[machine_id] = {'transports': [], 'operations': []}
                all_machine_tasks[machine_id]['transports'].append(item)
        
        # 收集所有工序
        for machine_id, operations in operations_by_machine.items():
            if machine_id not in all_machine_tasks:
                all_machine_tasks[machine_id] = {'transports': [], 'operations': []}
            all_machine_tasks[machine_id]['operations'] = operations
        
        # 清空schedule_data中的运输任务和工序，稍后重新添加排序后的
        schedule_data = [item for item in schedule_data 
                        if not (item.get('is_transport', False) or 
                               (not item.get('is_transport', False) and 
                                item.get('machine_id') in all_machine_tasks))]
        
        # 对每个机器统一处理运输任务和工序
        for machine_id, tasks in all_machine_tasks.items():
            transports = tasks['transports']
            operations = tasks['operations']
            
            # 按开始时间排序
            operations.sort(key=lambda x: x['start'])
            transports.sort(key=lambda x: (x['start'], x['end']))
            
            # 对于每个工序，查找对应的运输任务，确保开始时间 = 运输结束时间
            for op in operations:
                job_id = op['job_id']
                op_index = op['op_index']
                
                # 查找对应的运输任务（同一工件、同一工序索引）
                for transport in transports:
                    if (transport['job_id'] == job_id and 
                        transport['op_index'] == op_index):
                        # 找到对应的运输任务，确保工序开始时间 = 运输结束时间（严格等于，不重叠）
                        transport_end = transport['end']
                        if op['start'] < transport_end:
                            # 如果工序开始时间早于运输结束时间，调整为运输结束时间
                            op['start'] = transport_end
                            op['end'] = transport_end + op['processing_time']
                        elif abs(op['start'] - transport_end) > 0.01:
                            # 如果工序开始时间晚于运输结束时间（有等待），保持原样
                            op['end'] = op['start'] + op['processing_time']
                        else:
                            # 时间已经相等（或非常接近），确保结束时间正确
                            op['end'] = op['start'] + op['processing_time']
                        break
            
            # 将运输任务和工序合并，按时间顺序排序
            # 确保运输任务在对应工序之前显示
            machine_all_tasks = []
            
            # 添加运输任务
            for transport in transports:
                machine_all_tasks.append({
                    'type': 'transport',
                    'start': transport['start'],
                    'end': transport['end'],
                    'data': transport
                })
            
            # 添加工序
            for op in operations:
                machine_all_tasks.append({
                    'type': 'operation',
                    'start': op['start'],
                    'end': op['end'],
                    'data': op
                })
            
            # 按开始时间排序，如果开始时间相同，运输任务优先
            machine_all_tasks.sort(key=lambda x: (x['start'], 0 if x['type'] == 'transport' else 1))
            
            # 检查并修复时间重叠：确保运输任务和工序不重叠
            for i in range(len(machine_all_tasks)):
                if i > 0:
                    prev_task = machine_all_tasks[i-1]
                    curr_task = machine_all_tasks[i]
                    
                    # 如果当前任务开始时间 < 上一个任务结束时间，调整
                    if curr_task['start'] < prev_task['end']:
                        # 如果是工序，且前一个是运输任务，则工序应该从运输结束时间开始
                        if curr_task['type'] == 'operation' and prev_task['type'] == 'transport':
                            # 工序应该从运输结束时间开始
                            curr_task['start'] = prev_task['end']
                            curr_task['data']['start'] = prev_task['end']
                            curr_task['data']['end'] = prev_task['end'] + curr_task['data']['processing_time']
                        elif curr_task['type'] == 'transport' and prev_task['type'] == 'operation':
                            # 运输任务在工序之后，调整运输任务
                            duration = curr_task['end'] - curr_task['data']['start']
                            curr_task['data']['start'] = prev_task['end']
                            curr_task['data']['end'] = prev_task['end'] + duration
                        else:
                            # 其他情况，调整当前任务开始时间
                            curr_task['start'] = prev_task['end']
                            if curr_task['type'] == 'transport':
                                # 调整运输任务，保持时长不变
                                duration = curr_task['end'] - curr_task['data']['start']
                                curr_task['data']['start'] = prev_task['end']
                                curr_task['data']['end'] = prev_task['end'] + duration
                            else:
                                # 调整工序
                                curr_task['data']['start'] = prev_task['end']
                                curr_task['data']['end'] = prev_task['end'] + curr_task['data']['processing_time']
                        curr_task['end'] = curr_task['data']['end']
            
            # 添加排序后的任务到schedule_data
            for task in machine_all_tasks:
                schedule_data.append(task['data'])
        
        return schedule_data
    
    def render(self):
        """
        渲染环境状态
        
        输出逻辑说明：
        1. 所有 print 语句会立即执行（计算状态并输出）
        2. 但由于 Python 的输出缓冲，多个 print 的输出可能被收集在缓冲区中
        3. 直到遇到 input() 或缓冲区满时，才会一次性刷新到终端
        4. 这就是为什么你看到所有输出一次性出现的原因
        
        注意：这不是"后台计算"，而是输出缓冲机制
        """
        import sys
        # 使用 flush=True 立即刷新输出，避免缓冲
        print(f"\n=== 时间: {self.current_time:.1f} ===", flush=True)
        print(f"总奖励: {self.total_reward:.2f}", flush=True)
        print(f"已完成工件: {len(self.completed_jobs)}", flush=True)
        print(f"等待工件: {len(self.jobs)}", flush=True)
        print(f"故障机器: {sum(1 for m in self.machines if m.status == MachineStatus.BROKEN)}", flush=True)
        
        print("\n机器状态:", flush=True)
        for machine in self.machines:
            status_str = {
                MachineStatus.IDLE: "空闲",
                MachineStatus.BUSY: "忙碌",
                MachineStatus.BROKEN: "故障",
                MachineStatus.MAINTENANCE: "维护"
            }[machine.status]
            print(f"  机器 {machine.id}: {status_str} (剩余时间: {machine.remaining_time:.1f})", flush=True)
        
        print("\n工件状态:", flush=True)
        if len(self.jobs) == 0:
            print("  无等待或加工中的工件", flush=True)
        else:
            for job in self.jobs:  # 显示所有工件
                status_str = {
                    JobStatus.WAITING: "等待",
                    JobStatus.TRANSPORT_PENDING: "等待AGV",
                    JobStatus.TRANSPORTING: "运输中",
                    JobStatus.READY: "已到位",
                    JobStatus.PROCESSING: "加工中",
                    JobStatus.COMPLETED: "完成",
                    JobStatus.FAILED: "失败"
                }[job.status]
                # 🔥 修复：显示已完成工序数（替代已移除的 current_operation）
                completed_count = len(job.completed_operations) if job.completed_operations else 0
                print(f"  工件 {job.id}: {status_str} (已完成工序: {completed_count}/{len(job.operations)})", flush=True)