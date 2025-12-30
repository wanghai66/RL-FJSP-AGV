"""
多智能体架构任务调度演示
使用TaskAgent和MachineAgent进行层级决策
支持动态事件处理
"""

import argparse
import json
import numpy as np
import time
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

from flexible_shop_environment import FlexibleShopEnvironment, JobStatus, MachineStatus, AGVStatus
from multi_agent_manager import MultiAgentManager
from dqn_agent import DQNAgent
from dynamic_events import FileEventStream, EventHandler
from visualization import RealTimeVisualizer, PerformanceAnalyzer, GanttChartVisualizer
from interactive_event_injector import InteractiveEventInjector


def load_environment(config_path: str) -> FlexibleShopEnvironment:
    """加载环境配置"""
    config_file = Path(config_path).resolve()
    if not config_file.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with config_file.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    env = FlexibleShopEnvironment(
        num_machines=cfg.get("num_machines", 30),
        max_jobs=cfg.get("max_jobs", 20),
        operation_types=cfg.get("operation_types", None),
        time_horizon=cfg.get("time_horizon", 1000.0),
        config_path=str(config_file)
    )
    return env


def build_task_selection_agent(manager: MultiAgentManager, config: Dict) -> DQNAgent:
    """构建Task Selection Agent"""
    # 计算TaskAgent的状态空间大小
    global_state_size = manager.get_global_state_size()
    # TaskAgent状态 = 全局状态 + 任务池状态（max_task_features个任务 × 4维 + 2维元信息）
    task_pool_state_size = manager.get_task_pool_state_size()  # 使用管理器的方法获取任务池状态维度
    task_state_size = global_state_size + task_pool_state_size

    # 动作空间：假设最大工件数 * 最大工序数
    max_operations_per_job = 10  # 根据config.json，最多7个工序，这里取10作为上限
    task_action_size = config.get("max_jobs", 20) * max_operations_per_job

    return DQNAgent(
        state_size=task_state_size,
        action_size=task_action_size,
        learning_rate=config.get("learning_rate", 0.001),
        gamma=config.get("gamma", 0.95),
        epsilon=config.get("epsilon", 1.0),
        epsilon_min=config.get("epsilon_min", 0.05),
        epsilon_decay=config.get("epsilon_decay", 0.995),
        memory_size=config.get("memory_size", 10000),
        batch_size=config.get("batch_size", 128),
        target_update=config.get("target_update", 100),
        agent_id="task_selector",
        agent_type="task_selector"
    )


def build_machine_selection_agent(manager: MultiAgentManager, config: Dict) -> DQNAgent:
    """构建Machine Selection Agent"""
    # 计算MachineAgent的状态空间大小
    # 计算MachineAgent的状态空间大小 = 全局状态 + 机器状态 + 任务特征
    global_state_size = manager.get_global_state_size() #获取全局状态维度
    machine_state_size = manager.env.num_machines  # 机器mask
    task_features_size = 3  # [job_id_norm, op_index, priority]
    machine_selector_state_size = global_state_size + machine_state_size + task_features_size

    # 约束2：Machine Agent 必须允许「拒绝」
    # 动作空间 = num_machines + 1（最后一个动作表示"拒绝"）
    machine_action_size = manager.env.num_machines + 1

    return DQNAgent(
        state_size=machine_selector_state_size,
        action_size=machine_action_size,
        learning_rate=config.get("learning_rate", 0.001),
        gamma=config.get("gamma", 0.95),
        epsilon=0.8,  # MachineAgent的探索率可以稍低
        epsilon_min=config.get("epsilon_min", 0.05),
        epsilon_decay=0.997,
        memory_size=config.get("memory_size", 10000),
        batch_size=config.get("batch_size", 128),
        target_update=config.get("target_update", 100),
        agent_id="machine_selector",
        agent_type="machine_selector"
    )


def _validate_allocation_plan(env: FlexibleShopEnvironment, plan: Dict[str, Any]) -> Tuple[bool, str]:
    """
    约束3：env 必须是"最终裁判"（agent 决策可能被拒绝）
    
    严格验证分配计划，检查：
    1. 工序顺序
    2. 机器能力
    3. AGV可用性
    4. 资源冲突
    
    Args:
        env: 环境实例
        plan: 分配计划
        
    Returns:
        (是否有效, 拒绝原因)
    """
    task = plan.get("task")
    machine_id = plan.get("machine_action")
    
    if task is None or machine_id is None:
        return False, "任务或机器ID为空"
    
    # 获取工件和机器
    job = next((j for j in env.jobs if j.id == task.job_id), None)
    if job is None:
        return False, f"工件 {task.job_id} 不存在"
    
    if machine_id >= len(env.machines):
        return False, f"机器ID {machine_id} 超出范围"
    
    machine = env.machines[machine_id]
    
    # 验证1：检查工序顺序
    available_ops = env._get_available_operations(job)
    if task.operation_index not in available_ops:
        return False, f"工序 {task.operation_index} 不可执行（违反工序顺序约束）"
    
    # 验证2：检查机器能力
    op = job.operations[task.operation_index]
    operation_type = op.get('type') if isinstance(op, dict) else op
    if operation_type not in machine.capabilities:
        return False, f"机器 {machine_id} 不能处理工序类型 {operation_type}"
    
    # 验证3：检查机器状态
    if machine.status != MachineStatus.IDLE:
        return False, f"机器 {machine_id} 不是空闲状态"
    
    # 验证4：检查工件状态
    # 核心原则：execute_allocation_plan 只处理 WAITING 状态，生成运输请求
    # READY 状态应该由 Machine 主动拉取，不应该通过 execute_allocation_plan 处理
    if job.status != JobStatus.WAITING:
        return False, f"工件 {job.id} 状态不正确（当前: {job.status}），execute_allocation_plan 只处理 WAITING 状态"
    
    # 验证5：检查资源冲突（同一工件不能同时在多个机器上处理）
    for m in env.machines:
        if m.current_job == job.id and m.id != machine_id:
            return False, f"工件 {job.id} 正在机器 {m.id} 上处理，不能同时分配到机器 {machine_id}"
    
    # 验证6：检查是否已有运输请求（防止重复）
    for req in env.transport_queue.pending_requests + env.transport_queue.active_requests:
        if (req.job_id == job.id and 
            req.operation_index == task.operation_index):
            return False, f"工件 {job.id} 的工序 {task.operation_index} 已有运输请求"
    
    # 验证7：检查AGV可用性（如果需要运输）
    if job.status == JobStatus.WAITING:
        # 时间轴模型：使用 available_time <= current_time 作为判断标准
        # available_time 已经完全编码了"是否空闲"，status 只是表现层
        available_agvs = [agv for agv in env.agvs if agv.available_time <= env.current_time]
        if not available_agvs:
            return False, "没有可用的AGV"
    
    return True, "验证通过"


def handle_failed_transport_requests(env: FlexibleShopEnvironment, task_pool=None):
    """
    处理失败或取消的运输请求（调度层）
    
    核心原则：Transport 只能汇报结果，不能决定重试
    由调度层决定如何处理失败请求：
    - 回退 job.status 到 WAITING
    - 将任务重新放入 TaskPool（允许重试）
    - 或标记为永久失败
    
    Args:
        env: 环境实例
        task_pool: 任务池（可选，用于重新添加任务）
    """
    from flexible_shop_environment import JobStatus
    from task_pool import TaskAction
    
    # 获取失败和取消的请求
    failed_requests = env.transport_queue.failed_requests.copy()
    cancelled_requests = env.transport_queue.cancelled_requests.copy()
    
    all_failed_requests = failed_requests + cancelled_requests
    
    # 处理完的请求从列表中移除（避免重复处理）
    processed_requests = []
    
    for req in all_failed_requests:
        # 获取对应的工件
        job = next((j for j in env.jobs if j.id == req.job_id), None)
        if job is None:
            processed_requests.append(req)
            continue
        
        # 调度层决定：回退 job.status 到 WAITING（允许重试）
        # 确保状态转换合法：TRANSPORT_PENDING → WAITING 和 TRANSPORTING → WAITING
        # 必须使用 _set_job_status_waiting() 以确保通过状态验证
        if job.status in {JobStatus.TRANSPORT_PENDING, JobStatus.TRANSPORTING}:
            # 使用统一的状态设置方法，确保通过状态跃迁验证
            env._set_job_status_waiting(job)
            reason = req.fail_reason if req.status == "failed" else req.cancel_reason
            print(f"[调度层处理] t={env.current_time:.2f}: 处理{'失败' if req.status == 'failed' else '取消'}的运输请求 J{req.job_id}O{req.operation_index}，原因={reason}，工件状态回退为WAITING，允许重试")
            
            # 可选：将任务重新放入 TaskPool（如果需要重试）
            # 注意：这取决于具体的重试策略
            # 如果任务池存在且需要重试，可以重新添加任务
            if task_pool is not None:
                # 重新创建任务并添加到任务池（允许 Task Agent 重新选择）
                op = job.operations[req.operation_index] if req.operation_index < len(job.operations) else None
                if op is not None:
                    operation_type = op.get('type') if isinstance(op, dict) else op
                    processing_time = None
                    if hasattr(env, 'operation_time_table') and env.operation_time_table:
                        processing_time = env.operation_time_table.get(operation_type, 0.0)
                    
                    retry_task = TaskAction(
                        job_id=req.job_id,
                        operation_index=req.operation_index,
                        priority=job.priority,
                        release_time=env.current_time,
                        metadata={
                            'operation_type': operation_type,
                            'processing_time': processing_time or 0.0,
                            'due_date': getattr(job, 'due_date', None),
                            'is_retry': True  # 标记为重试任务
                        }
                    )
                    # 使用 job_getter 确保只添加 WAITING 状态的任务
                    def get_job_by_id(job_id: int):
                        return next((j for j in env.jobs if j.id == job_id), None)
                    task_pool.add_task(retry_task, job_getter=get_job_by_id)
                    print(f"[调度层处理] t={env.current_time:.2f}: 将失败任务 J{req.job_id}O{req.operation_index} 重新添加到任务池，允许重试")
        
        processed_requests.append(req)
    
    # 从失败/取消列表中移除已处理的请求（避免重复处理）
    for req in processed_requests:
        if req in env.transport_queue.failed_requests:
            env.transport_queue.failed_requests.remove(req)
        if req in env.transport_queue.cancelled_requests:
            env.transport_queue.cancelled_requests.remove(req)


def execute_allocation_plan(env: FlexibleShopEnvironment, plan: Dict[str, Any], task_pool=None) -> bool:
    """
    执行分配计划到环境
    
    约束3：env 必须是"最终裁判"（agent 决策可能被拒绝）
    在执行前进行严格验证，如果不满足条件，拒绝执行
    
    新设计：不再直接开始加工，而是生成运输请求并放入transport_queue
    
    Args:
        env: 环境实例
        plan: 分配计划，包含 task 和 machine_action（现在表示"机器+运输信息"）
        task_pool: 任务池（可选，用于处理失败请求）
        
    Returns:
        是否成功执行（成功创建运输请求）
    """
    # 核心原则：Transport 只能汇报结果，不能决定重试
    # 在执行新分配之前，先处理失败或取消的运输请求
    handle_failed_transport_requests(env, task_pool)
    
    # 原则4：状态自愈钩子 - 检查所有 TRANSPORT_PENDING 状态的工件是否有对应的活跃请求
    # 这不是 hack，这是离散事件系统的标准做法
    env.reconcile_transport_state()
    
    from transport_module import TransportRequest
    from flexible_shop_environment import AGVStatus
    
    # 约束3：env 作为"最终裁判"，严格验证分配计划
    is_valid, reject_reason = _validate_allocation_plan(env, plan)
    if not is_valid:
        # 验证失败，拒绝执行
        # 注意：这里不给reward，因为reward应该在multi_agent_manager中根据验证结果给出
        return False
    
    task = plan.get("task")
    machine_id = plan.get("machine_action")
    
    # 获取工件和机器
    job = next((j for j in env.jobs if j.id == task.job_id), None)
    if job is None:
        return False
    
    if machine_id >= len(env.machines):
        return False
    
    machine = env.machines[machine_id]
    
    # 检查分配是否有效
    if machine.status != MachineStatus.IDLE:
        return False
    
    # 核心原则：execute_allocation_plan 只处理 WAITING 状态，生成运输请求
    # READY 状态应该由 Machine 主动拉取（通过 _assign_ready_jobs_to_idle_machines）
    if job.status != JobStatus.WAITING:
        print(f"[执行分配调试] 工件{job.id}状态不是WAITING: {job.status.value}，execute_allocation_plan 只处理 WAITING 状态")
        return False
    
    # 修复：检查该工件是否正在其他机器上处理（防止同一工件的不同工序并行处理）
    # 关键：一个工件的不同工序不能同时执行，必须等上一个工序完成
    for m in env.machines:
        if m.current_job == job.id and m.id != machine_id:
            # 该工件正在其他机器上处理，不能再次分配
            return False
    
    # 额外检查：如果工件状态是PROCESSING或TRANSPORT_PENDING，说明正在处理中
    # 不能再次分配（即使current_job检查通过，也要确保状态一致）
    # 注意：TRANSPORT_PENDING表示等待AGV接单，TRANSPORTING表示AGV正在运输中
    if job.status in [JobStatus.PROCESSING, JobStatus.TRANSPORT_PENDING, JobStatus.TRANSPORTING]:
        # 工件正在处理中（加工、运输或等待运输），不能再次分配
            return False
    
    # 检查工序是否可执行
    available_ops = env._get_available_operations(job)
    if task.operation_index not in available_ops:
        return False
    
    # 检查机器是否能处理该工序
    # 这是关键检查：确保Machine Agent选择的机器能够处理该工序
    op = job.operations[task.operation_index]
    operation_type = op.get('type') if isinstance(op, dict) else op
    
    if operation_type not in machine.capabilities:
        # 如果机器不能处理该工序，打印错误信息并返回False
        print(f"错误：工件 {job.id} 的工序 {task.operation_index} 类型 {operation_type} 不能在机器 {machine_id} 上处理")
        print(f"  机器 {machine_id} 的能力: {machine.capabilities}")
        print(f"  可能原因：Machine Agent选择了错误的机器，或候选机器列表包含错误的机器")
        return False
    
    # 修复：防止重复创建运输请求
    # 检查是否已经存在相同工序的运输请求（pending或active状态）
    # 关键：只检查工序索引，不检查目标机器ID
    # 因为如果已经有相同工序的运输请求，说明该工序已经被分配，不应该重复创建
    # 即使目标机器不同，也不应该创建新的运输请求（Machine Agent应该保持一致的选择）
    existing_transport = None
    for req in env.transport_queue.pending_requests + env.transport_queue.active_requests:
        if (req.job_id == job.id and 
            req.target_machine_id == machine_id and
            req.operation_index == task.operation_index):
            existing_transport = req
            break
    
    # 如果已经存在相同工序的运输请求，不重复创建
    if existing_transport is not None:
        # 如果目标机器相同，可能是重复调用，直接返回False
        # 如果目标机器不同，说明Machine Agent改变了选择，但之前的运输请求还在pending或active状态
        # 这种情况下不应该创建新的运输请求，应该等待之前的运输请求完成或取消
        return False
    
    # 修复：检查transport_log中是否已经有相同工序的运输记录（已完成）
    # 关键：检查是否有相同工序的运输记录，无论目标机器ID是否匹配
    # 如果已经有相同工序的运输记录，说明该工序已经被分配，不应该重复创建运输请求
    # 如果目标机器不同，说明Machine Agent改变了选择，应该拒绝或使用原来的目标机器
    if hasattr(env, 'transport_log') and env.transport_log:
        for transport in reversed(env.transport_log):
            if (transport['job_id'] == job.id and 
                transport['op_index'] == task.operation_index):
                # 找到相同工序的运输记录
                transport_target_machine = transport['target_machine_id']
                transport_end_time = transport.get('end', float('inf'))
                transport_completed = transport_end_time <= env.current_time
                
                # 关键检查：如果运输记录的目标机器与当前machine_id不一致
                if transport_target_machine != machine_id:
                    # Machine Agent改变了选择，但运输记录已经存在
                    # 如果运输已完成，工件应该在transport_target_machine上，不应该在machine_id上开始加工
                    if transport_completed:
                        return False
                    else:
                        # 运输未完成，但目标机器不同，说明Machine Agent改变了选择
                        # 这种情况下不应该创建新的运输请求，应该等待之前的运输完成
                        return False
                
                # 目标机器匹配，继续检查运输状态
                has_processing = False
                if hasattr(env, 'schedule_log') and env.schedule_log:
                    for rec in reversed(env.schedule_log):
                        if (rec.get('job_id') == job.id and
                            rec.get('machine_id') == machine_id and
                            rec.get('op_index') == task.operation_index):
                            has_processing = True
                            break
                
                # 如果已经开始加工，不应该重复创建运输请求
                if has_processing:
                    return False
                
                # 区分WAITING状态的两种情况：
                # 1. "已完成等待"：transport_log中有运输记录，且运输已完成，但工件状态仍是WAITING（状态更新失败）
                # 2. "未完成等待"：transport_log中没有运输记录，或运输未完成，需要创建新的运输请求
                if transport_completed:
                    # 运输已完成：工件应该在目标机器上
                    # 核心原则：READY 状态应该由 Machine 主动拉取，不应该通过 execute_allocation_plan 处理
                    # 如果工件状态是 READY，说明运输已完成，应该由 _assign_ready_jobs_to_idle_machines 处理
                    if job.status == JobStatus.READY:
                        print(f"[执行分配调试] 工件{job.id}状态是READY，应该由 Machine 主动拉取，跳过 execute_allocation_plan")
                        return False
                    # 原则2：READY只能由TransportRequest产生
                    # 如果工件状态是WAITING，说明运输请求未正确完成
                    # 不应该直接设置READY，应该检查运输请求状态或重新创建运输请求
                    elif job.status == JobStatus.WAITING:
                        # 运输已完成，但工件状态仍为WAITING，说明状态更新异常
                        # 这种情况不应该发生，如果发生说明TransportRequest完成时没有正确更新状态
                        print(f"[状态异常] 工件{job.id}运输已完成但状态为WAITING，跳过处理")
                        return False
                    else:
                        # 其他状态（TRANSPORT_PENDING等），不应该创建新的运输请求
                        return False
                else:
                    # 运输未完成：不应该创建新的运输请求，等待运输完成
                    return False
                break
    # 额外检查：如果工件状态是READY，检查是否已经在目标机器上
    # 如果已经在目标机器上，应该直接开始加工而不是创建新的运输请求
    # 关键：如果工件在READY状态，但不在目标机器上，说明Machine Agent改变了选择，应该拒绝
    # 核心原则：execute_allocation_plan 只处理 WAITING 状态，生成运输请求
    # READY 状态应该由 Machine 主动拉取（通过 _assign_ready_jobs_to_idle_machines）
    # 如果工件状态是 READY，说明运输已完成，应该由 Machine 主动拉取，不应该通过 execute_allocation_plan 处理
    if job.status == JobStatus.READY:
        print(f"[执行分配调试] 工件{job.id}状态是READY，应该由 Machine 主动拉取，跳过 execute_allocation_plan")
        return False
    
    # 修复：确保每个工序都有AGV运输任务
    # 根据新定义：
    # 1. AGV运输起始位置：该AGV上一个运输任务的目标位置
    # 2. AGV运输目标位置：Machine Agent选择的机器位置
    # 3. 关键：起始位置和目标位置中间经过工件上一个工序完成的机器位置（取工件）
    
    # 获取工件当前位置（工件上一个工序完成的机器位置）
    job_location = -1  # 默认在仓库（第一个工序从仓库出发）
    
    # 方法1：从schedule_log中查找该工件上一个工序（task.operation_index - 1）完成所在的机器位置
    prev_op_index = task.operation_index - 1 if task.operation_index > 0 else -1
    if prev_op_index >= 0:
        if hasattr(env, 'schedule_log') and env.schedule_log:
            for rec in reversed(env.schedule_log):
                if (rec.get('job_id') == job.id and 
                    rec.get('op_index') == prev_op_index and
                    'end' in rec):  # 确保工序已完成
                    job_location = rec.get('machine_id', -1)
                    break
    
    # 方法2：如果schedule_log中没找到，尝试使用job._last_machine_id
    if job_location == -1 and hasattr(job, '_last_machine_id'):
        if prev_op_index >= 0 and prev_op_index in job.completed_operations:
            job_location = job._last_machine_id
    
    # 方法3：如果还是没找到，且工件状态是READY，从transport_log中查找
    if job_location == -1 and job.status == JobStatus.READY:
        if hasattr(env, 'transport_log') and env.transport_log:
            for transport in reversed(env.transport_log):
                if (transport['job_id'] == job.id and 
                    transport['op_index'] == task.operation_index):
                    job_location = transport['target_machine_id']
                    break
    
    # 如果工件已经在目标机器上（job_location == machine_id），记录一个零时间的运输任务
    # 否则，生成正常的运输请求
    if job_location == machine_id:
        # 工件已经在目标机器上，记录一个零时间的运输任务（用于甘特图显示）
        # 这样可以确保每个工序前面都有AGV操作
        transport_request = TransportRequest(
            job_id=job.id,
            operation_index=task.operation_index,
            source_location=job_location,  # 工件位置（用于记录，实际AGV起始位置在分配时确定）
            target_machine_id=machine_id,
            priority=job.priority,
            create_time=env.current_time
        )
        # 零时间运输：立即完成
        env.transport_queue.assign_agv(transport_request, -1, env.current_time, env.current_time)
        env.transport_queue.start_transport(transport_request)
        env.transport_queue.complete_transport(transport_request)
        
        # 记录到transport_log（零时间运输）
        env.transport_log.append({
            'job_id': job.id,
            'op_index': task.operation_index,
            'source_location': job_location,
            'target_machine_id': machine_id,
            'start': env.current_time,
            'end': env.current_time,  # 零时间
            'agv_id': -1,
            'priority': job.priority,
            'create_time': env.current_time
        })
        
        # 原则2：READY只能由TransportRequest产生
        # 原则4：零距离运输是「同一request的两次推进」
        # 对于零时间运输，工件已经在目标机器，应该：
        # 1. 设置状态为TRANSPORT_PENDING（模拟已创建运输请求）
        # 2. 创建零时间运输请求并立即完成，触发完成回调设置READY
        
        # 原则：TRANSPORT_PENDING的唯一写入者是TransportRequestFactory
        # 对于零时间运输，也需要通过Factory创建请求
        from transport_module import TransportRequestFactory, TransportRequest, TransportPhase
        
        # 使用Factory创建零时间运输请求（Factory会设置TRANSPORT_PENDING状态）
        # 原则4：状态推进的前提 = 请求真实存在
        transport_request = TransportRequestFactory.create_transport_request(
            job=job,
            operation_index=task.operation_index,
            source_location=job_location,
            target_machine_id=machine_id,
            priority=job.priority,
            create_time=env.current_time,
            transport_queue=env.transport_queue,
            set_job_status_callback=env._set_job_status_transport_pending
        )
        
        # 检查请求是否成功创建（原则4：状态与请求原子绑定）
        if transport_request is None:
            # 请求创建失败，状态未设置，返回False
            print(f"[零距离运输] t={env.current_time:.2f}: 工件{job.id}工序{task.operation_index}创建运输请求失败，无法执行零距离运输")
            return False
        
        # 注意：Factory已经设置了TRANSPORT_PENDING状态（只有在成功创建请求时）
        # 下面继续处理零时间运输的特殊逻辑（设置请求的完成状态）
        
        # 关键修复：零距离运输也应该通过 _process_transport_requests 统一处理
        # 原则：READY 状态的唯一写入路径是 _process_transport_requests
        # 1. 将请求添加到 active_requests（如果还没有）
        if transport_request not in env.transport_queue.active_requests:
            # 如果请求还在 pending_requests 中，移动到 active_requests
            if transport_request in env.transport_queue.pending_requests:
                env.transport_queue.pending_requests.remove(transport_request)
            env.transport_queue.active_requests.append(transport_request)
            transport_request.assigned_agv_id = -1  # 零时间运输，不需要AGV
            transport_request.status = "transporting"
            # 设置工件状态为 TRANSPORTING（如果还是 TRANSPORT_PENDING）
            if job.status == JobStatus.TRANSPORT_PENDING:
                env._set_job_status_transporting(job)
        
        # 2. 设置路径节点，标记为已完成（零距离运输的特殊处理）
        # 原则4：零距离运输是「同一request的两次推进」
        from transport_module import PathNode
        transport_request.path_nodes = [
            PathNode(location=job_location, arrival_time=env.current_time),
            PathNode(location=machine_id, arrival_time=env.current_time)  # 零距离，立即到达
        ]
        transport_request.current_path_index = 0  # 从第一个节点开始
        transport_request.phase = TransportPhase.TO_DROPOFF  # 零距离，直接进入TO_DROPOFF
        transport_request.pickup_end_time = env.current_time
        transport_request.transport_start_time = env.current_time
        transport_request.transport_end_time = env.current_time
        transport_request.dropoff_end_time = env.current_time
        
        # 3. 标记为已完成（current_path_index >= len(path_nodes)）
        # 这样 _process_transport_requests 会识别为已完成并设置 READY
        transport_request.current_path_index = len(transport_request.path_nodes)
        
        # 4. 调用 _process_transport_requests 统一处理（包括设置 READY）
        # 这样确保 READY 状态的唯一写入路径
        env._process_transport_requests()
        
        # 添加到transport_log（用于甘特图）
        env.transport_log.append({
            'job_id': job.id,
            'op_index': task.operation_index,
            'source_location': job_location,
            'target_machine_id': machine_id,
            'start': env.current_time,
            'end': env.current_time,
            'agv_id': -1,  # 零时间运输
            'priority': job.priority,
            'create_time': env.current_time
        })
        
        # 核心原则：READY 状态应该由 Machine 主动拉取，不应该在这里直接分配
        # 零时间运输完成后，工件状态变为 READY，应该由 _assign_ready_jobs_to_idle_machines 处理
        # 这里只返回成功创建运输请求，不直接开始加工
        print(f"[零距离运输] t={env.current_time:.2f}: 工件{job.id}工序{task.operation_index}零时间运输完成，已通过_process_transport_requests统一处理，等待Machine主动拉取")
        return True
    
    # 对于WAITING或READY状态的工件，需要生成运输请求
    # （READY状态但不在目标机器上，仍需要运输）
    # 原则：TRANSPORT_PENDING的唯一写入者是TransportRequestFactory
    # execute_allocation_plan只是触发者，不直接设置状态
    from transport_module import TransportRequestFactory
    
    # 使用TransportRequestFactory创建运输请求
    # Factory负责创建请求并设置TRANSPORT_PENDING状态
    # 原则4：状态推进的前提 = 请求真实存在
    transport_request = TransportRequestFactory.create_transport_request(
        job=job,
        operation_index=task.operation_index,
        source_location=job_location,  # 工件位置（用于记录，实际AGV起始位置在分配时确定）
        target_machine_id=machine_id,  # 目标机器：Machine Agent选择的机器
        priority=job.priority,
        create_time=env.current_time,
        transport_queue=env.transport_queue,
        set_job_status_callback=env._set_job_status_transport_pending
    )
    
    # 检查请求是否成功创建（原则4：状态与请求原子绑定）
    if transport_request is None:
        # 请求创建失败，状态未设置，返回False
        print(f"[执行分配计划] t={env.current_time:.2f}: 工件{job.id}工序{task.operation_index}创建运输请求失败")
        return False
    
    # 标记任务为已提交（已生成运输请求）
    if hasattr(task, 'metadata'):
        task.metadata['transport_requested'] = True
    
    return True


def multi_agent_demo(
    config_path: str = "config.json",
    events_path: Optional[str] = None,
    max_task_features: Optional[int] = None,
    enable_training: bool = True,
    enable_visualization: bool = True,
    num_steps: Optional[int] = None,
    load_model_path: Optional[str] = None,
    save_model_path: Optional[str] = None,
    save_interval: int = 1000
) -> None:
    """
    多智能体架构任务调度演示
    
    Args:
        config_path: 配置文件路径
        events_path: 事件文件路径（如果为None，从config中读取）
        max_task_features: 任务池状态中最多考虑的任务数量（None时从config读取或使用默认值5）
        enable_training: 是否启用训练（True=训练模式，False=推理模式）
        enable_visualization: 是否启用可视化
        num_steps: 最大步数（如果为None，使用time_horizon计算）
        load_model_path: 加载模型路径（如果提供，会加载预训练模型）
        save_model_path: 保存模型路径（如果提供，会定期保存模型）
        save_interval: 模型保存间隔（每N步保存一次）
    """
    print("=" * 60)
    print("多智能体架构任务调度演示")
    print("=" * 60)
    
    # 1. 加载配置
    config_file = Path(config_path).resolve()
    if not config_file.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with config_file.open("r", encoding="utf-8") as f:
        config = json.load(f)
    
    # 2. 加载环境
    print("\n1. 初始化车间环境...")
    env = load_environment(config_path)
    
    # 3. 加载事件流
    if events_path is None:
        events_file_config = config.get("events_file", None)
        if events_file_config:
            events_path = (config_file.parent / events_file_config).resolve()
        else:
            events_path = None  # 未配置事件文件
    else:
        events_path = Path(events_path).resolve()
    
    # 为了支持交互式事件注入器，始终创建 FileEventStream（即使文件不存在）
    print("2. 初始化动态事件处理...")
    if events_path and events_path.exists():
        event_stream = FileEventStream(str(events_path))
        print(f"   从文件加载事件: {events_path}")
    else:
        # 创建一个临时空文件路径，FileEventStream 会处理文件不存在的情况
        import tempfile
        temp_events_file = tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False)
        temp_events_file.write('{"events": []}')
        temp_events_file.close()
        event_stream = FileEventStream(temp_events_file.name)
        print("   未配置事件文件，仅使用交互式事件注入器")
    
    event_handler = EventHandler(env, event_stream)
    
    # 4. 创建多智能体管理器
    print("3. 初始化多智能体管理器...")
    # 从配置文件或参数中获取 max_task_features
    if max_task_features is None:
        max_task_features = config.get("multi_agent", {}).get("max_task_features", 5)
    
    # 从配置文件中获取 pool_meta_size（任务池元信息维度）
    pool_meta_size = config.get("multi_agent", {}).get("pool_meta_size", 2)
    
    manager = MultiAgentManager(
        environment=env,
        max_task_features=max_task_features,
        pool_meta_size=pool_meta_size
    )
    
    # 5. 创建Agent
    print("4. 初始化Agent...")
    task_agent = build_task_selection_agent(manager, config)
    machine_agent = build_machine_selection_agent(manager, config)
    
    # 加载预训练模型（如果提供）
    if load_model_path:
        load_path = Path(load_model_path).resolve()
        if load_path.exists():
            print(f"   从 {load_path} 加载预训练模型...")
            try:
                # 尝试加载Task Agent模型
                task_model_path = load_path.parent / f"{load_path.stem}_task_agent.pth"
                if task_model_path.exists():
                    task_agent.load(str(task_model_path))
                    print(f"   ✓ Task Agent模型已加载")
                
                # 尝试加载Machine Agent模型
                machine_model_path = load_path.parent / f"{load_path.stem}_machine_agent.pth"
                if machine_model_path.exists():
                    machine_agent.load(str(machine_model_path))
                    print(f"   ✓ Machine Agent模型已加载")
                
                # 如果指定的是目录，尝试加载默认名称的模型
                if load_path.is_dir():
                    task_model_path = load_path / "task_agent.pth"
                    machine_model_path = load_path / "machine_agent.pth"
                    if task_model_path.exists():
                        task_agent.load(str(task_model_path))
                        print(f"   ✓ Task Agent模型已加载")
                    if machine_model_path.exists():
                        machine_agent.load(str(machine_model_path))
                        print(f"   ✓ Machine Agent模型已加载")
                
                # 推理模式：设置epsilon为最小值（不再探索）
                if not enable_training:
                    task_agent.epsilon = task_agent.epsilon_min
                    machine_agent.epsilon = machine_agent.epsilon_min
                    print(f"   推理模式：探索率已设置为最小值（Task: {task_agent.epsilon}, Machine: {machine_agent.epsilon}）")
            except Exception as e:
                print(f"   将使用随机初始化的模型")
        else:
            print(f"   将使用随机初始化的模型")
    
    manager.set_task_agent(task_agent)
    manager.set_machine_agent(machine_agent)
    
    print(f"   TaskAgent: 状态维度={task_agent.state_size}, 动作空间={task_agent.action_size}")
    print(f"   MachineAgent: 状态维度={machine_agent.state_size}, 动作空间={machine_agent.action_size}")
    print(f"   训练模式: {'启用' if enable_training else '禁用（推理模式）'}")
    
    # 6. 创建可视化器（可选）
    visualizer = None
    if enable_visualization:
        print("5. 初始化可视化系统...")
        visualizer = RealTimeVisualizer(env)
    
    performance_analyzer = PerformanceAnalyzer()
    
    # 7. 创建交互式事件注入器（可选）
    event_injector = None
    if config.get("enable_interactive_events", False):
        print("6. 初始化交互式事件注入器...")
        if event_stream:
            event_injector = InteractiveEventInjector(event_stream, env)
            event_injector.start()
    
    # 8. 开始调度循环
    print("\n开始调度...")
    print("=" * 60)
    
    # 记录程序开始时间
    program_start_time = time.time()
    last_performance_log_time = program_start_time
    last_performance_log_step = 0
    
    env.reset()
    step = 0
    time_step = getattr(env, 'time_step', 0.01)
    time_horizon = getattr(env, 'time_horizon', 1000.0)
    
    if num_steps is None:
        max_steps = int(time_horizon / time_step) + 10000
    else:
        max_steps = num_steps
    
    # 记录上一次的空闲机器集合（用于检测机器刚变为空闲）
    last_idle_machines = {m.id for m in env.machines if m.status == MachineStatus.IDLE}
    
    while step < max_steps:
        current_time = env.current_time
        
        # 处理动态事件
        if event_stream and event_handler:
            events = event_stream.get_due_events(current_time)
            for event in events:
                result = event_handler.handle_event(event)
                if result["success"]:
                    print(f"时间 {current_time:.2f}: {event.event_type.value} - {result['message']}")
                    
                    # 改进：如果工件被取消，清理任务池中该工件的所有任务
                    if event.event_type.value == 'job_cancellation':
                        job_id = event.parameters.get('job_id')
                        if job_id is not None:
                            manager.task_pool.remove_job_tasks(job_id)
        
        # 改进：每个时间步多次决策，直到没有空闲机器或没有可分配任务
        # 这样可以更充分地利用空闲机器，减少延迟
        max_decisions_per_step = 10  # 每个时间步最多决策次数（防止无限循环）
        decision_count = 0
        total_executed = 0
        
        # 改进：检测是否有机器刚变为空闲（用于立即分配）
        # 注意：机器状态在env.step()之后更新，所以我们在决策循环中检测
        idle_machines_before = {m.id for m in env.machines if m.status == MachineStatus.IDLE}
        
        while decision_count < max_decisions_per_step:
            # 检测是否有机器刚变为空闲
            idle_machines_now = {m.id for m in env.machines if m.status == MachineStatus.IDLE}
            newly_idle_machines = idle_machines_now - idle_machines_before
            immediate_allocation = len(newly_idle_machines) > 0  # 有机器刚变为空闲，启用立即分配
        
        # 层级协调：获取分配计划
            # 改进：当有机器刚变为空闲时，启用立即分配模式，移除最小释放间隔限制
            coordination_summary = manager.coordinate_hierarchical_step(
                current_time, 
                force_release=immediate_allocation,
                immediate_allocation=immediate_allocation
            )
            
            # 更新空闲机器集合
            idle_machines_before = idle_machines_now
            
            # 执行分配计划
            executed_count = 0
            allocation_plans = coordination_summary.get("allocation_plans", [])
            if allocation_plans:
                print(f"[执行分配调试] 时间 {current_time:.2f}: 有 {len(allocation_plans)} 个分配计划需要执行")
            for plan in allocation_plans:
                # 调试：输出分配计划详情
                task = plan.get("task")
                machine_action = plan.get("machine_action")
                print(f"[执行分配调试] 执行分配计划: 工件{task.job_id}工序{task.operation_index} -> 机器{machine_action}")
                
                # 执行分配（创建运输请求）
                success = execute_allocation_plan(env, plan, task_pool=manager.task_pool)
                
                # 调试：输出执行结果
                if success:
                    print(f"[执行分配调试] 分配计划执行成功: 工件{task.job_id}工序{task.operation_index}")
                else:
                    print(f"[执行分配调试] 分配计划执行失败: 工件{task.job_id}工序{task.operation_index}")
                
                # 约束3：env 作为"最终裁判"，如果验证失败，给 Agent 负 reward
                if not success:
                    # 验证失败，给 Machine Agent 负 reward（如果存在）
                    if manager.machine_agent and hasattr(manager.machine_agent, 'remember'):
                        task = plan.get("task")
                        machine_action = plan.get("machine_action")
                        if task and machine_action is not None:
                            try:
                                # 构建状态（使用候选机器列表）
                                candidate_machines = manager._get_candidate_machines(task)
                                machine_state = manager._build_machine_selector_state(task, candidate_machines)
                                # 负 reward：验证失败
                                negative_reward = -5.0
                                next_machine_state = machine_state  # 状态不变
                                done = False
                                manager.machine_agent.remember(
                                    machine_state, machine_action, negative_reward, next_machine_state, done
                                )
                            except Exception:
                                pass  # 如果构建状态失败，跳过
                
                if success:
                    executed_count += 1
                    task = plan["task"]
                    # 核心思想：任务一旦被消费（生成运输请求成功），立即从任务池移除
                    # 现在execute_allocation_plan()只负责创建运输请求并将工件状态改为TRANSPORT_PENDING
                    # 运输和开始加工会在后续的env.step()和_process_transport_requests()中完成
                    # 对于任务池来说，一旦成功创建运输请求，就视为该任务已被消费，应从任务池中移除
                    manager.task_pool.remove_task(task)
            
            total_executed += executed_count
            decision_count += 1
            
            # 如果没有执行任何分配，或者没有空闲机器，停止决策
            if executed_count == 0:
                break
            
            # 检查是否还有空闲机器
            idle_machines = [m for m in env.machines if m.status == MachineStatus.IDLE]
            if not idle_machines:
                break
        
        # 更新环境状态
        wait_action = env.num_machines * env.max_jobs
        next_state, reward, done, info = env.step(wait_action)
        
        # 改进：在env.step()之后检测机器刚变为空闲，立即分配任务
        # 机器完成工序是在env.step()内部的_update_machine_states()中完成的
        current_idle_machines = {m.id for m in env.machines if m.status == MachineStatus.IDLE}
        newly_idle_after_step = current_idle_machines - last_idle_machines
        
        # 如果有机器刚变为空闲，立即触发分配（在当前时间步内，不等待下一个时间步）
        if newly_idle_after_step:
            # 立即分配：在当前时间步内再次尝试分配
            immediate_coordination = manager.coordinate_hierarchical_step(
                env.current_time,
                force_release=True,
                immediate_allocation=True
            )
            # 执行立即分配
            for plan in immediate_coordination.get("allocation_plans", []):
                success = execute_allocation_plan(env, plan, task_pool=manager.task_pool)
                if success:
                    task = plan["task"]
                    # 检查工件状态：如果进入PROCESSING状态，才标记为已执行
                    job = next((j for j in env.jobs if j.id == task.job_id), None)
                    if job and job.status == JobStatus.PROCESSING:
                        # 工件已开始加工，标记任务为已执行（从任务池移除）
                        manager.task_pool.mark_task_executed(task)
                        total_executed += 1
        
        # 更新记录的空闲机器集合
        last_idle_machines = current_idle_machines
        
        # 记录性能指标
        performance_metrics = {
            "makespan": env.makespan,
            "tardiness": env.total_tardiness,
            "utilization": np.mean(env.machine_utilization) if len(env.machine_utilization) > 0 else 0.0,
            "throughput": len(env.completed_jobs),
            "reward": reward,
        }
        performance_analyzer.record_metrics(performance_metrics, step)
        
        # 更新可视化
        if visualizer and step % 10 == 0:
            try:
                visualizer.update_visualization(step, env.total_reward)
            except Exception:
                pass
        
        # 显示进度
        if step % 100 == 0:
            collected_count = len(coordination_summary.get('collected_tasks', []))
            released_count = len(coordination_summary.get('released_tasks', []))
            selected_count = len(coordination_summary.get('selected_tasks', []))
            allocation_count = len(coordination_summary.get('allocation_plans', []))
            idle_machines = len([m for m in env.machines if m.status == MachineStatus.IDLE])
            
            # 统计工件状态分布
            waiting_count = sum(1 for j in env.jobs if j.status == JobStatus.WAITING)
            transport_pending_count = sum(1 for j in env.jobs if j.status == JobStatus.TRANSPORT_PENDING)
            transporting_count = sum(1 for j in env.jobs if j.status == JobStatus.TRANSPORTING)
            ready_count = sum(1 for j in env.jobs if j.status == JobStatus.READY)
            processing_count = sum(1 for j in env.jobs if j.status == JobStatus.PROCESSING)
            
            # 统计运输队列状态
            transport_pending_requests = len(env.transport_queue.pending_requests)
            transport_active_requests = len(env.transport_queue.active_requests)
            
            # 统计AGV状态
            agv_idle_count = sum(1 for agv in env.agvs if agv.status == AGVStatus.IDLE)
            agv_busy_count = sum(1 for agv in env.agvs if agv.status == AGVStatus.BUSY)
            agv_total = len(env.agvs)
            
            # 统计AGV的当前请求
            agv_with_request = sum(1 for agv in env.agvs if agv.current_request is not None)
            
            # 注意：transporting_count 现在统计的是 TRANSPORTING 状态的工件数
            # transport_active_requests 是正在运输的请求数（可能包含 TRANSPORTING 和部分 TRANSPORT_PENDING）
            
            # 计算运行时间统计
            elapsed_real_time = time.time() - program_start_time
            elapsed_since_last_log = time.time() - last_performance_log_time
            steps_since_last_log = step - last_performance_log_step
            
            # 计算性能指标
            steps_per_second = steps_since_last_log / elapsed_since_last_log if elapsed_since_last_log > 0 else 0
            
            print(f"步数 {step:5d} | 时间 {current_time:7.2f} | "
                  f"完成工件 {len(env.completed_jobs):2d} | "
                  f"待处理工件 {len(env.jobs):2d} | "
                  f"空闲机器 {idle_machines:2d} | "
                  f"收集任务 {collected_count:2d} | "
                  f"释放任务 {released_count:2d} | "
                  f"选中任务 {selected_count:2d} | "
                  f"分配计划 {allocation_count:2d} | "
                  f"执行分配 {executed_count:2d} | "
                  f"任务池待处理 {coordination_summary.get('pending_tasks', 0):2d} | "
                  f"AGV空闲/忙碌/总数 {agv_idle_count}/{agv_busy_count}/{agv_total} | "
                  f"运输待处理/进行中 {transport_pending_requests}/{transport_active_requests} | "
                  f"运行时间 {elapsed_real_time:.1f}s | "
                  f"速度 {steps_per_second:.1f}步/s")
            
            # 更新性能日志时间戳
            last_performance_log_time = time.time()
            last_performance_log_step = step
            
        
        # 训练Agent（如果启用）
        # 优化：增加训练频率，提高GPU利用率
        # 可以每N步训练一次，或者当经验足够时多次训练
        if enable_training:
            # 训练频率：每步都训练（如果经验足够）
            # 或者可以改为每N步训练一次：if step % train_frequency == 0:
            if len(task_agent.memory) > task_agent.batch_size:
                # 可以多次训练以提高GPU利用率
                train_times = min(3, len(task_agent.memory) // task_agent.batch_size)  # 最多训练3次
                for _ in range(train_times):
                    task_agent.replay()
            if len(machine_agent.memory) > machine_agent.batch_size:
                train_times = min(3, len(machine_agent.memory) // machine_agent.batch_size)
                for _ in range(train_times):
                    machine_agent.replay()
            
            # 定期保存模型（如果指定了保存路径）
            if save_model_path and step > 0 and step % save_interval == 0:
                save_path = Path(save_model_path)
                save_path.mkdir(parents=True, exist_ok=True)
                
                task_model_file = save_path / f"task_agent_step_{step}.pth"
                machine_model_file = save_path / f"machine_agent_step_{step}.pth"
                
                task_agent.save(str(task_model_file))
                machine_agent.save(str(machine_model_file))
                
                # 同时保存最新模型
                task_agent.save(str(save_path / "task_agent_latest.pth"))
                machine_agent.save(str(save_path / "machine_agent_latest.pth"))
                
                if step % (save_interval * 10) == 0:  # 每10次保存打印一次
                    print(f"\n[模型保存] 步数 {step}: 模型已保存到 {save_path}")
        
        # 检查终止条件
        all_jobs_done = len(env.jobs) == 0 and (len(env.completed_jobs) + len(env.failed_jobs) > 0)
        all_machines_idle = all(m.status.value in ["idle", "broken"] for m in env.machines)
        no_pending_events = True
        if event_stream:
            no_pending_events = not event_stream.has_pending_events(current_time)
        
        should_end = all_jobs_done and all_machines_idle and no_pending_events
        
        if done or should_end:
            if should_end:
                print(f"\n调度完成！所有任务和事件已处理完毕。")
            else:
                print(f"\n调度完成！")
            break
        
        # 非阻塞检查交互式事件注入
        if event_injector and event_injector.running:
            try:
                if event_injector.check_for_input_i():
                    print(f"\n[时间 {current_time:.2f}] 检测到输入 'i'，进入交互式事件注入模式...")
                    event_injector.prompt_and_inject_event()
            except (EOFError, KeyboardInterrupt):
                pass
            except Exception as e:
                pass
        
        step += 1
    
    # 计算总运行时间
    total_real_time = time.time() - program_start_time
    total_sim_time = env.current_time
    
    # 显示最终结果
    print("\n" + "=" * 60)
    print("调度结果")
    print("=" * 60)
    print(f"完成工件数: {len(env.completed_jobs)}")
    print(f"失败工件数: {len(env.failed_jobs)}")
    print(f"总奖励: {env.total_reward:.2f}")
    print(f"完工时间（所有工件完成）: {env.makespan:.2f} 分钟 ({env.makespan/60:.2f} 小时)")
    print(f"平均机器利用率: {np.mean(env.machine_utilization):.2f}")
    print(f"总延迟时间: {env.total_tardiness:.2f}")
    print("\n" + "-" * 60)
    print("程序运行时间统计")
    print("-" * 60)
    print(f"总运行时间: {total_real_time:.2f} 秒 ({total_real_time/60:.2f} 分钟)")
    print(f"总仿真时间: {total_sim_time:.2f} 分钟 ({total_sim_time/60:.2f} 小时)")
    print(f"总步数: {step}")
    
    # 生成性能报告
    report = performance_analyzer.generate_performance_report()
    print(f"\n{report}")
    
    # 保存可视化结果（在保存前更新一次，确保显示最终状态）
    if enable_visualization and visualizer:
        # 强制更新一次可视化，确保显示最终状态（包括所有已完成的工件和空闲的机器）
        try:
            visualizer.update_visualization(step, env.total_reward)
        except Exception:
            pass
        visualizer.save("multi_agent_demo_results.png")
        print("\n可视化结果已保存到: multi_agent_demo_results.png")
    
    # 生成甘特图
    if hasattr(env, "schedule_log") and env.schedule_log:
        gantt_viz = GanttChartVisualizer()
        gantt_file = config_file.parent / "gantt_multi_agent.html"
        success = gantt_viz.generate_gantt_from_environment(env, str(gantt_file))
        if success:
            print(f"甘特图已保存到: {gantt_file}")
            
            # 保存调度日志和运输日志
            debug_dir = config_file.parent / "debug_outputs"
            debug_dir.mkdir(exist_ok=True)
            schedule_log_path = debug_dir / "schedule_log_multi_agent.json"
            with schedule_log_path.open("w", encoding="utf-8") as f:
                json.dump(env.schedule_log, f, ensure_ascii=False, indent=2)
            print(f"调度日志已保存到: {schedule_log_path}")
            
            # 保存运输日志
            if hasattr(env, "transport_log") and env.transport_log:
                transport_log_path = debug_dir / "transport_log_multi_agent.json"
                with transport_log_path.open("w", encoding="utf-8") as f:
                    json.dump(env.transport_log, f, ensure_ascii=False, indent=2)
                print(f"运输日志已保存到: {transport_log_path}")
    
    print("\n演示完成！")
    
    # 训练模式：保存最终模型
    if enable_training and save_model_path:
        save_path = Path(save_model_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        final_task_model = save_path / "task_agent_final.pth"
        final_machine_model = save_path / "machine_agent_final.pth"
        
        task_agent.save(str(final_task_model))
        machine_agent.save(str(final_machine_model))
        
        print(f"\n最终模型已保存:")
        print(f"  Task Agent: {final_task_model}")
        print(f"  Machine Agent: {final_machine_model}")
    
    return env


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="多智能体架构任务调度演示")
    parser.add_argument("--config", type=str, default="config.json", help="配置文件路径")
    parser.add_argument("--events", type=str, default=None, help="事件文件路径")
    parser.add_argument("--max-task-features", type=int, default=None, help="任务池状态中最多考虑的任务数量（默认从配置文件读取或使用5）")
    parser.add_argument("--no-training", action="store_true", help="禁用训练（推理模式）")
    parser.add_argument("--no-visualization", action="store_true", help="禁用可视化")
    parser.add_argument("--steps", type=int, default=None, help="最大步数（默认根据time_horizon计算）")
    parser.add_argument("--load-model", type=str, default=None, help="加载预训练模型路径（目录或文件前缀）")
    parser.add_argument("--save-model", type=str, default=None, help="保存模型路径（目录）")
    parser.add_argument("--save-interval", type=int, default=1000, help="模型保存间隔（步数）")
    
    args = parser.parse_args()
    
    multi_agent_demo(
        config_path=args.config,
        events_path=args.events,
        max_task_features=args.max_task_features,
        enable_training=not args.no_training,
        enable_visualization=not args.no_visualization,
        num_steps=args.steps,
        load_model_path=args.load_model,
        save_model_path=args.save_model,
        save_interval=args.save_interval
    )
