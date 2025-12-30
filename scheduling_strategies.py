"""
调度策略和决策逻辑模块
实现多种调度算法和决策规则
"""

import numpy as np
import random
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import heapq
from collections import defaultdict
from flexible_shop_environment import MachineStatus, JobStatus

class SchedulingStrategy(Enum):
    """调度策略枚举"""
    FCFS = "first_come_first_served"  # 先到先服务
    SPT = "shortest_processing_time"  # 最短处理时间
    LPT = "longest_processing_time"   # 最长处理时间
    EDD = "earliest_due_date"         # 最早截止日期
    CR = "critical_ratio"             # 关键比率
    PRIORITY = "priority_based"       # 基于优先级
    RANDOM = "random"                 # 随机调度
    RL = "reinforcement_learning"     # 强化学习

@dataclass
class SchedulingDecision:
    """调度决策类"""
    job_id: int
    machine_id: int
    start_time: float
    end_time: float
    priority: float
    strategy_used: SchedulingStrategy
    confidence: float = 1.0

class SchedulingStrategies:
    """调度策略集合"""
    
    def __init__(self, environment):
        """
        初始化调度策略
        
        Args:
            environment: 车间环境实例
        """
        self.env = environment
        self.decision_history = []
        self.performance_metrics = defaultdict(list)
        
    def select_job_machine_pair(self, 
                               strategy: SchedulingStrategy,
                               available_jobs: List,
                               available_machines: List) -> Optional[Tuple[int, int]]:
        """
        选择工件-机器对
        
        Args:
            strategy: 调度策略
            available_jobs: 可用工件列表
            available_machines: 可用机器列表
            
        Returns:
            (job_id, machine_id) 或 None
        """
        if not available_jobs or not available_machines:
            return None
        
        if strategy == SchedulingStrategy.FCFS:
            return self._first_come_first_served(available_jobs, available_machines)
        elif strategy == SchedulingStrategy.SPT:
            return self._shortest_processing_time(available_jobs, available_machines)
        elif strategy == SchedulingStrategy.LPT:
            return self._longest_processing_time(available_jobs, available_machines)
        elif strategy == SchedulingStrategy.EDD:
            return self._earliest_due_date(available_jobs, available_machines)
        elif strategy == SchedulingStrategy.CR:
            return self._critical_ratio(available_jobs, available_machines)
        elif strategy == SchedulingStrategy.PRIORITY:
            return self._priority_based(available_jobs, available_machines)
        elif strategy == SchedulingStrategy.RANDOM:
            return self._random_selection(available_jobs, available_machines)
        else:
            return self._random_selection(available_jobs, available_machines)
    
    def _first_come_first_served(self, jobs: List, machines: List) -> Optional[Tuple[int, int]]:
        """先到先服务策略"""
        # 按到达时间排序
        sorted_jobs = sorted(jobs, key=lambda x: x.arrival_time)
        
        for job in sorted_jobs:
            job_idx = self._job_index(job)
            if job_idx is None:
                continue
            for machine_id in machines:
                if self._is_valid_assignment(job, machine_id):
                    return job_idx, machine_id
        
        return None
    
    def _shortest_processing_time(self, jobs: List, machines: List) -> Optional[Tuple[int, int]]:
        """最短处理时间策略"""
        job_machine_times = []
        
        for job in jobs:
            available_indices = self._get_available_op_indices(job)
            job_idx = self._job_index(job)
            if job_idx is None:
                continue
            for op_idx in available_indices:
                op = job.operations[op_idx]
                processing_time = op.get('processing_time', 0.0)
                for machine_id in machines:
                    if op.get('type') in self.env.machines[machine_id].capabilities:
                        machine = self.env.machines[machine_id]
                        # 修复：移除机器效率参数，默认全部为1.0（不再除以efficiency）
                        adjusted_time = processing_time
                        job_machine_times.append((adjusted_time, job_idx, machine_id))
        
        if job_machine_times:
            job_machine_times.sort()
            return job_machine_times[0][1], job_machine_times[0][2]
        
        return None
    
    def _longest_processing_time(self, jobs: List, machines: List) -> Optional[Tuple[int, int]]:
        """最长处理时间策略"""
        job_machine_times = []
        
        for job in jobs:
            available_indices = self._get_available_op_indices(job)
            job_idx = self._job_index(job)
            if job_idx is None:
                continue
            for op_idx in available_indices:
                op = job.operations[op_idx]
                processing_time = op.get('processing_time', 0.0)
                for machine_id in machines:
                    if op.get('type') in self.env.machines[machine_id].capabilities:
                        machine = self.env.machines[machine_id]
                        # 修复：移除机器效率参数，默认全部为1.0（不再除以efficiency）
                        adjusted_time = processing_time
                        job_machine_times.append((adjusted_time, job_idx, machine_id))
        
        if job_machine_times:
            job_machine_times.sort(reverse=True)
            return job_machine_times[0][1], job_machine_times[0][2]
        
        return None
    
    def _earliest_due_date(self, jobs: List, machines: List) -> Optional[Tuple[int, int]]:
        """最早截止日期策略"""
        job_due_dates = []
        
        for job in jobs:
            remaining_ops = self._get_remaining_operations(job)
            if not remaining_ops:
                continue
            remaining_time = sum(op.get('processing_time', 0.0) for op in remaining_ops)
            due_date = job.arrival_time + remaining_time + random.uniform(50, 200)
            job_due_dates.append((due_date, job))
        
        if job_due_dates:
            job_due_dates.sort(key=lambda x: x[0])
            _, earliest_job = job_due_dates[0]
            job_idx = self._job_index(earliest_job)
            if job_idx is None:
                return None
            for machine_id in machines:
                if self._is_valid_assignment(earliest_job, machine_id):
                    return job_idx, machine_id
        
        return None
    
    def _critical_ratio(self, jobs: List, machines: List) -> Optional[Tuple[int, int]]:
        """关键比率策略"""
        job_ratios = []
        
        for job in jobs:
            remaining_ops = self._get_remaining_operations(job)
            if not remaining_ops:
                continue
            remaining_time = sum(op.get('processing_time', 0.0) for op in remaining_ops)
            if remaining_time <= 0:
                continue
            due_date = job.arrival_time + remaining_time + random.uniform(50, 200)
            time_remaining = due_date - self.env.current_time
            critical_ratio = time_remaining / remaining_time
            job_ratios.append((critical_ratio, job))
        
        if job_ratios:
            job_ratios.sort(key=lambda x: x[0])
            _, most_critical_job = job_ratios[0]
            job_idx = self._job_index(most_critical_job)
            if job_idx is None:
                return None
            for machine_id in machines:
                if self._is_valid_assignment(most_critical_job, machine_id):
                    return job_idx, machine_id
        
        return None
    
    def _priority_based(self, jobs: List, machines: List) -> Optional[Tuple[int, int]]:
        """基于优先级策略"""
        # 按优先级排序
        sorted_jobs = sorted(jobs, key=lambda x: x.priority, reverse=True)
        
        for job in sorted_jobs:
            job_idx = self._job_index(job)
            if job_idx is None:
                continue
            for machine_id in machines:
                if self._is_valid_assignment(job, machine_id):
                    return job_idx, machine_id
        
        return None
    
    def _random_selection(self, jobs: List, machines: List) -> Optional[Tuple[int, int]]:
        """随机选择策略"""
        valid_pairs = []
        
        for job in jobs:
            job_idx = self._job_index(job)
            if job_idx is None:
                continue
            for machine_id in machines:
                if self._is_valid_assignment(job, machine_id):
                    valid_pairs.append((job_idx, machine_id))
        
        if valid_pairs:
            return random.choice(valid_pairs)
        
        return None
    
    def _get_available_op_indices(self, job) -> List[int]:
        """获取当前工件可执行的工序索引（兼容部分顺序约束）。"""
        if hasattr(self.env, '_get_available_operations'):
            return self.env._get_available_operations(job)
        # 🔥 修复：使用 completed_operations 推断下一个工序（替代已移除的 current_operation）
        completed_ops = getattr(job, 'completed_operations', set()) or set()
        if completed_ops:
            next_op = max(completed_ops) + 1
            if next_op < len(job.operations):
                return [next_op]
        elif len(job.operations) > 0:
            # 如果没有已完成工序，第一个工序应该是0
            return [0]
        return []

    def _get_remaining_operations(self, job) -> List[Dict]:
        """获取尚未完成的工序列表。"""
        completed = getattr(job, 'completed_operations', set()) or set()
        return [op for idx, op in enumerate(job.operations) if idx not in completed]

    def _is_valid_assignment(self, job, machine_id: int) -> bool:
        """检查工件-机器分配是否有效"""
        if machine_id >= len(self.env.machines):
            return False
        
        machine = self.env.machines[machine_id]
        
        # 检查机器状态
        if machine.status != MachineStatus.IDLE:
            return False
        
        # 检查工件状态
        if job.status != JobStatus.WAITING:
            return False
        
        # 检查是否有可执行工序
        available_indices = self._get_available_op_indices(job)
        if not available_indices:
            return False
        
        # 检查机器能力
        for op_idx in available_indices:
            op = job.operations[op_idx]
            if op.get('type') in machine.capabilities:
                return True
        
        return False

    def _job_index(self, job) -> Optional[int]:
        for idx, j in enumerate(self.env.jobs):
            if j is job:
                return idx
        return None

class AdaptiveScheduler:
    """自适应调度器"""
    
    def __init__(self, environment):
        """
        初始化自适应调度器
        
        Args:
            environment: 车间环境实例
        """
        self.env = environment
        self.strategies = SchedulingStrategies(environment)
        self.strategy_performance = defaultdict(list)
        self.current_strategy = SchedulingStrategy.FCFS
        
        # 自适应参数
        self.strategy_weights = {
            SchedulingStrategy.FCFS: 1.0,
            SchedulingStrategy.SPT: 1.0,
            SchedulingStrategy.LPT: 1.0,
            SchedulingStrategy.EDD: 1.0,
            SchedulingStrategy.CR: 1.0,
            SchedulingStrategy.PRIORITY: 1.0
        }
        
        self.adaptation_rate = 0.1
        self.performance_window = 50
    
    def select_adaptive_strategy(self) -> SchedulingStrategy:
        """自适应选择调度策略"""
        # 根据当前环境状态选择策略
        current_state = self._analyze_environment_state()
        
        if current_state['high_priority_jobs'] > 0:
            return SchedulingStrategy.PRIORITY
        elif current_state['tight_deadlines'] > 0:
            return SchedulingStrategy.EDD
        elif current_state['machine_utilization'] < 0.5:
            return SchedulingStrategy.LPT
        else:
            return SchedulingStrategy.SPT
    
    def _analyze_environment_state(self) -> Dict:
        """分析环境状态"""
        high_priority_jobs = sum(1 for j in self.env.jobs if j.priority > 1.5)
        tight_deadlines = sum(1 for j in self.env.jobs if self._is_tight_deadline(j))
        machine_utilization = sum(1 for m in self.env.machines if m.status == MachineStatus.BUSY) / len(self.env.machines)
        
        return {
            'high_priority_jobs': high_priority_jobs,
            'tight_deadlines': tight_deadlines,
            'machine_utilization': machine_utilization,
            'total_jobs': len(self.env.jobs)
        }
    
    def _is_tight_deadline(self, job) -> bool:
        """检查工件是否有紧急截止日期"""
        # 🔥 修复：使用 completed_operations 计算剩余工序（替代已移除的 current_operation）
        completed_ops = getattr(job, 'completed_operations', set()) or set()
        remaining_ops = [op for idx, op in enumerate(job.operations) if idx not in completed_ops]
        
        if not remaining_ops:
            return False
        
        remaining_time = sum(op.get('processing_time', 0.0) for op in remaining_ops)
        estimated_due_date = job.arrival_time + remaining_time + 50  # 假设截止日期
        time_remaining = estimated_due_date - self.env.current_time
        
        return time_remaining < remaining_time * 1.5
    
    def update_strategy_performance(self, strategy: SchedulingStrategy, performance: float):
        """更新策略性能"""
        self.strategy_performance[strategy].append(performance)
        
        # 保持性能窗口大小
        if len(self.strategy_performance[strategy]) > self.performance_window:
            self.strategy_performance[strategy].pop(0)
        
        # 更新策略权重
        self._update_strategy_weights()
    
    def _update_strategy_weights(self):
        """更新策略权重"""
        for strategy in self.strategy_performance:
            if self.strategy_performance[strategy]:
                avg_performance = np.mean(self.strategy_performance[strategy])
                self.strategy_weights[strategy] = avg_performance
    
    def get_best_strategy(self) -> SchedulingStrategy:
        """获取最佳策略"""
        if not any(self.strategy_performance.values()):
            return SchedulingStrategy.FCFS
        
        best_strategy = max(self.strategy_weights, key=self.strategy_weights.get)
        return best_strategy

class MultiObjectiveScheduler:
    """多目标调度器"""
    
    def __init__(self, environment):
        """
        初始化多目标调度器
        
        Args:
            environment: 车间环境实例
        """
        self.env = environment
        self.strategies = SchedulingStrategies(environment)
        
        # 目标权重
        self.objective_weights = {
            'makespan': 0.3,
            'tardiness': 0.3,
            'machine_utilization': 0.2,
            'throughput': 0.2
        }
    
    def evaluate_solution(self, solution: List[Tuple[int, int]]) -> Dict[str, float]:
        """评估调度方案"""
        # 模拟执行调度方案并计算目标值
        makespan = self._calculate_makespan(solution)
        tardiness = self._calculate_tardiness(solution)
        utilization = self._calculate_machine_utilization(solution)
        throughput = self._calculate_throughput(solution)
        
        return {
            'makespan': makespan,
            'tardiness': tardiness,
            'machine_utilization': utilization,
            'throughput': throughput
        }
    
    def _calculate_makespan(self, solution: List[Tuple[int, int]]) -> float:
        """计算完工时间"""
        # 简化计算
        return len(solution) * 10.0
    
    def _calculate_tardiness(self, solution: List[Tuple[int, int]]) -> float:
        """计算延迟时间"""
        # 简化计算
        return len(solution) * 5.0
    
    def _calculate_machine_utilization(self, solution: List[Tuple[int, int]]) -> float:
        """计算机器利用率"""
        if not solution:
            return 0.0
        
        used_machines = set(machine_id for _, machine_id in solution)
        return len(used_machines) / len(self.env.machines)
    
    def _calculate_throughput(self, solution: List[Tuple[int, int]]) -> float:
        """计算吞吐量"""
        return len(solution)
    
    def pareto_optimal_solutions(self, solutions: List[List[Tuple[int, int]]]) -> List[List[Tuple[int, int]]]:
        """寻找帕累托最优解"""
        pareto_front = []
        
        for solution in solutions:
            is_dominated = False
            solution_objectives = self.evaluate_solution(solution)
            
            for other_solution in solutions:
                if solution == other_solution:
                    continue
                
                other_objectives = self.evaluate_solution(other_solution)
                
                # 检查是否被支配
                if self._is_dominated(solution_objectives, other_objectives):
                    is_dominated = True
                    break
            
            if not is_dominated:
                pareto_front.append(solution)
        
        return pareto_front
    
    def _is_dominated(self, obj1: Dict[str, float], obj2: Dict[str, float]) -> bool:
        """检查obj1是否被obj2支配"""
        # 假设所有目标都是最小化
        better_in_all = True
        better_in_some = False
        
        for objective in self.objective_weights:
            if obj2[objective] > obj1[objective]:
                better_in_all = False
            elif obj2[objective] < obj1[objective]:
                better_in_some = True
        
        return better_in_all and better_in_some

class RealTimeScheduler:
    """实时调度器"""
    
    def __init__(self, environment):
        """
        初始化实时调度器
        
        Args:
            environment: 车间环境实例
        """
        self.env = environment
        self.strategies = SchedulingStrategies(environment)
        self.scheduling_queue = []
        self.urgent_threshold = 0.8
        
    def handle_real_time_events(self, events: List) -> List[SchedulingDecision]:
        """处理实时事件"""
        decisions = []
        
        for event in events:
            if event.event_type.value == 'urgent_order':
                decision = self._handle_urgent_order(event)
                if decision:
                    decisions.append(decision)
            elif event.event_type.value == 'machine_failure':
                decisions.extend(self._handle_machine_failure(event))
        
        return decisions
    
    def _handle_urgent_order(self, event) -> Optional[SchedulingDecision]:
        """处理紧急订单"""
        # 创建紧急调度决策
        if hasattr(event, 'parameters'):
            priority = event.parameters.get('priority', 3.0)
            
            # 寻找可用机器
            available_machines = [m.id for m in self.env.machines 
                                if m.status == MachineStatus.IDLE]
            
            if available_machines:
                return SchedulingDecision(
                    job_id=-1,  # 新工件ID
                    machine_id=available_machines[0],
                    start_time=self.env.current_time,
                    end_time=self.env.current_time + 30,  # 估计时间
                    priority=priority,
                    strategy_used=SchedulingStrategy.PRIORITY,
                    confidence=0.9
                )
        
        return None
    
    def _handle_machine_failure(self, event) -> List[SchedulingDecision]:
        """处理机器故障"""
        decisions = []
        
        if hasattr(event, 'parameters'):
            failed_machine_id = event.parameters.get('machine_id')
            
            # 重新分配受影响的工件
            affected_jobs = self._find_affected_jobs(failed_machine_id)
            
            for job in affected_jobs:
                # 寻找替代机器
                alternative_machine = self._find_alternative_machine(job)
                if alternative_machine is not None:
                    decision = SchedulingDecision(
                        job_id=job.id,
                        machine_id=alternative_machine,
                        start_time=self.env.current_time,
                        end_time=self.env.current_time + 30,
                        priority=job.priority,
                        strategy_used=SchedulingStrategy.FCFS,
                        confidence=0.8
                    )
                    decisions.append(decision)
        
        return decisions
    
    def _find_affected_jobs(self, machine_id: int) -> List:
        """查找受影响的工件（依据机器当前加工的工件）"""
        affected_jobs = []
        machine = self.env.machines[machine_id] if machine_id < len(self.env.machines) else None
        if not machine:
            return affected_jobs
        if machine.current_job is None:
            return affected_jobs
        job = next((j for j in self.env.jobs if j.id == machine.current_job), None)
        if job and job.status == JobStatus.PROCESSING:
            affected_jobs.append(job)
        return affected_jobs
    
    def _find_alternative_machine(self, job) -> Optional[int]:
        """寻找替代机器（依据机器能力匹配工序类型）"""
        # 🔥 修复：从 schedule_log 获取正在处理的工序（替代已移除的 current_operation）
        current_op_index = None
        if hasattr(self.env, 'schedule_log') and self.env.schedule_log:
            for rec in reversed(self.env.schedule_log):
                if (rec.get('job_id') == job.id and 'end' not in rec):
                    current_op_index = rec.get('op_index')
                    break
        
        # 如果找不到正在处理的工序，尝试获取下一个可收集的工序
        if current_op_index is None:
            if hasattr(self.env, 'get_next_collectable_operation'):
                try:
                    current_op_index = self.env.get_next_collectable_operation(job)
                except:
                    pass
        
        if current_op_index is None or current_op_index >= len(job.operations):
            return None
        
        current_op = job.operations[current_op_index]
        op_type = current_op.get('type') if isinstance(current_op, dict) else current_op
        for m in self.env.machines:
            if m.status == MachineStatus.IDLE and op_type in m.capabilities:
                return m.id
        return None