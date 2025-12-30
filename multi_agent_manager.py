"""
多智能体管理器
支持任务/机器双层架构（Task Selection Agent + Machine Selection Agent）
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple, Any

from dqn_agent import BaseAgent
from flexible_shop_environment import FlexibleShopEnvironment, MachineStatus, JobStatus
from task_pool import TaskPool, TaskAction


class StateExtractor:
    """
    状态提取器
    负责从全局环境中提取全局状态（用于Task Agent和Machine Agent）
    """
    
    def __init__(self, environment: FlexibleShopEnvironment):
        """
        初始化状态提取器
        
        Args:
            environment: 车间环境实例
        """
        self.env = environment
    
    def get_global_state(self) -> np.ndarray:
        """
        提取全局状态
        包含所有机器和工件的全局信息
        
        Returns:
            全局状态向量
        """
        # 使用环境的完整状态作为全局状态
        return self.env.get_state()
    
    def get_leader_state(self) -> np.ndarray:
        """
        获取全局状态（兼容性方法，已废弃，请使用 get_global_state）
        
        Returns:
            全局状态向量
        """
        return self.get_global_state()


class MultiAgentManager:
    """
    多智能体管理器
    管理Task Selection Agent和Machine Selection Agent的协调工作
    """
    
    def __init__(self, 
                 environment: FlexibleShopEnvironment,
                 *,
                 task_agent: Optional[BaseAgent] = None,
                 machine_agent: Optional[BaseAgent] = None,
                 max_task_features: int = 5,
                 pool_meta_size: int = 2):
        """
        初始化多智能体管理器
        
        Args:
            environment: 车间环境实例
            task_agent: Task Selection智能体（可选）
            machine_agent: Machine Selection智能体（可选）
            max_task_features: 任务池状态中最多考虑的任务数量（默认5）
                              - 小规模场景（<20工件）：3-5
                              - 中规模场景（20-50工件）：7-10
                              - 大规模场景（>50工件）：15-20
            pool_meta_size: 任务池元信息的维度数量（默认2）
                           - 2: 包含可用任务数量、任务池占用率
                           - 可以扩展更多元信息维度
        """
        self.env = environment
        
        # 层级式Agent
        self.task_agent = task_agent
        self.machine_agent = machine_agent
        self.task_pool = TaskPool(max_pool_size=50)
        
        # 任务池状态配置
        self.max_task_features = max_task_features
        self.pool_meta_size = pool_meta_size
        
        # 用于检测机器状态变化
        self._last_idle_machines: set = set()

        # Agent注册表，便于扩展更多角色
        self.agent_registry: Dict[str, Dict[str, BaseAgent]] = {}
        self._register_builtin_agents()
        
        # 状态提取器
        self.state_extractor = StateExtractor(environment)

    # ------------------------------------------------------------------
    # Agent注册/管理
    # ------------------------------------------------------------------
    def _register_builtin_agents(self) -> None:
        self.agent_registry.setdefault("task_selector", {})
        self.agent_registry.setdefault("machine_selector", {})

        if self.task_agent is not None:
            self.agent_registry["task_selector"][self.task_agent.agent_id] = self.task_agent

        if self.machine_agent is not None:
            self.agent_registry["machine_selector"][self.machine_agent.agent_id] = self.machine_agent

    def register_agent(self, role: str, agent: BaseAgent, identifier: Optional[str] = None) -> None:
        """
        注册自定义Agent
        
        Args:
            role: 角色名称（task_selector/machine_selector/others）
            agent: Agent实例
            identifier: 唯一标识（默认使用 agent.agent_id）
        """
        identifier = identifier or agent.agent_id
        self.agent_registry.setdefault(role, {})
        self.agent_registry[role][identifier] = agent

        if role == "task_selector":
            self.task_agent = agent
        elif role == "machine_selector":
            self.machine_agent = agent

    def set_task_agent(self, agent: BaseAgent) -> None:
        """设置Task Selection智能体"""
        self.task_agent = agent
        self.register_agent("task_selector", agent)

    def set_machine_agent(self, agent: BaseAgent) -> None:
        """设置Machine Selection智能体"""
        self.machine_agent = agent
        self.register_agent("machine_selector", agent)
    
    def train_agents(self) -> Dict[str, Optional[float]]:
        """
        训练所有Agent
        
        Returns:
            损失字典 {agent_id: loss}
        """
        losses = {}
        
        # 训练Task/Machine Agent
        if self.task_agent is not None:
            loss = self.task_agent.replay()
            losses[self.task_agent.agent_id] = loss
        if self.machine_agent is not None:
            loss = self.machine_agent.replay()
            losses[self.machine_agent.agent_id] = loss

        return losses
    
    def get_global_state_size(self) -> int:
        """获取全局状态空间大小"""
        return self.state_extractor.get_global_state().shape[0]
    
    def get_task_pool_state_size(self) -> int:
        """
        获取任务池状态维度
        
        Returns:
            任务池状态向量维度 = max_task_features × 4 + pool_meta_size
            - max_task_features × 4: 任务特征（每个任务4维）
            - pool_meta_size: 任务池元信息维度（默认2：释放任务数量、任务池占用率）
        """
        return self.max_task_features * 4 + self.pool_meta_size
    
    def get_leader_state_size(self) -> int:
        """获取全局状态空间大小（兼容性方法，已废弃，请使用 get_global_state_size）"""
        return self.get_global_state_size()

    # ------------------------------------------------------------------
    # 阶段2：任务/机器协调骨架
    # ------------------------------------------------------------------
    def collect_available_tasks_from_environment(self, current_time: float) -> List[TaskAction]:
        """
        从环境中收集所有可用的工件任务到任务池
        
        流程：环境中的等待工件 → 提取可执行工序 → 转换为TaskAction → 添加到任务池
        
        Args:
            current_time: 当前时间
            
        Returns:
            收集到的任务列表 (collected_tasks)
            
        说明：
            - 这是"收集任务(collected_tasks)"的定义位置
            - 遍历所有等待状态的工件(JobStatus.WAITING)
            - 提取每个工件的可执行工序
            - 为每个可执行工序创建TaskAction对象
            - 返回TaskAction列表，这些任务会被添加到任务池
        """
        available_tasks = []
        
        # 调试：记录被跳过的工件信息
        skipped_jobs_info = {
            'not_waiting': [],
            'processing': [],
            'not_arrived': [],
            'no_available_ops': []
        }
        
        # 遍历所有等待状态的工件
        # 缺失3：TaskAgent 绝对不允许在 TRANSPORT_PENDING 时看到任务
        # 只收集 WAITING 状态的任务，确保同一工序不会被重复释放，避免多 request 竞争同一 job
        # 铁律1：READY 状态不应该被 TaskAgent 处理
        # READY 一旦出现，就不再是调度任务，而是执行候选
        # READY 状态由 Machine 层主动拉取（通过 _assign_ready_jobs_to_idle_machines）
        # 关键：不收集正在处理中的工件（PROCESSING、TRANSPORTING、TRANSPORT_PENDING、READY）
        # 一个工件的不同工序不能同时执行，必须等上一个工序完成
        for job in self.env.jobs:
            if job.status != JobStatus.WAITING:
                # 🔥 修复：获取正确的工序信息
                # current_operation 已废弃，不能用来判断当前工序
                # 应该从 schedule_log 或运输请求中获取
                actual_operation = None  # 正在处理的工序
                next_operation = None    # 下一个要处理的工序
                
                if job.status == JobStatus.PROCESSING:
                    # 从 schedule_log 中获取正在处理的工序
                    if hasattr(self.env, 'schedule_log') and self.env.schedule_log:
                        for rec in reversed(self.env.schedule_log):
                            if (rec.get('job_id') == job.id and 'end' not in rec):
                                actual_operation = rec.get('op_index')
                                break
                
                elif job.status in [JobStatus.READY, JobStatus.TRANSPORT_PENDING, JobStatus.TRANSPORTING]:
                    # 从运输请求中获取工序索引
                    for req in (self.env.transport_queue.active_requests + 
                               self.env.transport_queue.pending_requests):
                        if req.job_id == job.id:
                            actual_operation = req.operation_index
                            break
                    # 如果没有找到，尝试获取下一个可收集的工序
                    if actual_operation is None:
                        try:
                            next_operation = self.env.get_next_collectable_operation(job)
                        except:
                            pass
                
                elif job.status == JobStatus.WAITING:
                    # 获取下一个可收集的工序
                    try:
                        next_operation = self.env.get_next_collectable_operation(job)
                    except:
                        pass
                
                skipped_jobs_info['not_waiting'].append({
                    'job_id': job.id,
                    'status': job.status.value,
                    'actual_operation': actual_operation,  # 实际正在处理的工序
                    'next_operation': next_operation,  # 下一个要处理的工序
                    'completed_operations': list(job.completed_operations) if job.completed_operations else []
                })
                continue
            
            # 额外检查：如果工件正在其他机器上处理，不应该收集其任务
            # 防止同一工件的不同工序并行处理
            job_processing = False
            processing_machine_id = None
            for m in self.env.machines:
                if m.current_job == job.id:
                    job_processing = True
                    processing_machine_id = m.id
                    break
            
            if job_processing:
                # 该工件正在处理中，跳过
                skipped_jobs_info['processing'].append({
                    'job_id': job.id,
                    'machine_id': processing_machine_id
                })
                continue
            
            # 修复：只收集已到达的工件（arrival_time <= current_time）
            # 新添加的工件（如工件15在15.0添加）不应该在15.0之前被收集和分配
            if job.arrival_time > current_time:
                skipped_jobs_info['not_arrived'].append({
                    'job_id': job.id,
                    'arrival_time': job.arrival_time,
                    'current_time': current_time
                })
                continue
            
            # 获取下一个应该收集的工序
            # 原则：Environment 定义"哪些工序合法" + "下一个应该收集哪个"
            # Manager 只决定"是否释放"
            try:
                next_op_idx = self.env.get_next_collectable_operation(job)
            except AttributeError:
                # 如果没有该方法，回退到旧逻辑
                try:
                    available_ops = self.env._get_available_operations(job)
                    next_op_idx = available_ops[0] if available_ops else None
                except AttributeError:
                    # 如果连 _get_available_operations 都没有，使用 completed_operations 推断
                    completed_ops = job.completed_operations if job.completed_operations else set()
                    if completed_ops:
                        # 推断下一个工序：max(completed_ops) + 1
                        next_op_idx = max(completed_ops) + 1
                        if next_op_idx >= len(job.operations):
                            next_op_idx = None
                    else:
                        # 如果没有已完成工序，第一个工序应该是0
                        next_op_idx = 0 if len(job.operations) > 0 else None
            
            # 如果没有可收集的工序，跳过
            if next_op_idx is None:
                completed_count = len(job.completed_operations) if job.completed_operations else 0
                skipped_jobs_info['no_available_ops'].append({
                    'job_id': job.id,
                    'completed_count': completed_count,
                    'operations': [
                        {
                            'index': i,
                            'position': op.get('position', None) if isinstance(op, dict) else None,
                            'type': op.get('type', op) if isinstance(op, dict) else op,
                            'completed': i in (job.completed_operations if job.completed_operations else set())
                        }
                        for i, op in enumerate(job.operations)
                    ]
                })
                continue
            
            # 验证工序索引有效性
            if next_op_idx >= len(job.operations):
                continue
            
            # 为下一个应该收集的工序创建TaskAction
            # 关键：每个工件只创建一个任务（由 Environment 决定是哪个工序）
            op_idx = next_op_idx
            op = job.operations[op_idx]
            
            # 提取工序类型（兼容字符串和字典格式）
            if isinstance(op, dict):
                operation_type = op.get('type', '')
                processing_time = op.get('processing_time', None)
            elif isinstance(op, str):
                operation_type = op
                processing_time = None
            else:
                operation_type = str(op) if op else ''
                processing_time = None
            
            # 如果工序字典中没有处理时间，从operation_time_table中查找
            if processing_time is None and operation_type:
                if hasattr(self.env, 'operation_time_table') and self.env.operation_time_table:
                    processing_time = self.env.operation_time_table.get(operation_type, 0.0)
                else:
                    processing_time = 0.0
            
            task_action = TaskAction(
                job_id=job.id,
                operation_index=op_idx,
                priority=job.priority,
                release_time=current_time,
                metadata={
                    'operation_type': operation_type,
                    'processing_time': processing_time or 0.0,
                    'due_date': getattr(job, 'due_date', None)  # 将due_date放入metadata
                }
            )
            available_tasks.append(task_action)
        
        # 调试：打印被跳过的工件信息和AGV状态
        if skipped_jobs_info['not_waiting'] or skipped_jobs_info['processing'] or skipped_jobs_info['not_arrived'] or skipped_jobs_info['no_available_ops']:
            total_skipped = len(skipped_jobs_info['not_waiting']) + len(skipped_jobs_info['processing']) + len(skipped_jobs_info['not_arrived']) + len(skipped_jobs_info['no_available_ops'])
            if total_skipped > 0:
                # 统计AGV状态
                agv_idle = sum(1 for agv in self.env.agvs if agv.status.value == 'idle')
                agv_busy = sum(1 for agv in self.env.agvs if agv.status.value == 'busy')
                agv_total = len(self.env.agvs)
                transport_pending = len(self.env.transport_queue.pending_requests)
                transport_active = len(self.env.transport_queue.active_requests)
                
                print(f"\n[调试] 收集任务时跳过了 {total_skipped} 个工件：")
                print(f"  AGV状态: 空闲={agv_idle}, 忙碌={agv_busy}, 总数={agv_total}")
                print(f"  运输队列: 待处理={transport_pending}, 进行中={transport_active}")
                if skipped_jobs_info['not_waiting']:
                    print(f"  状态不是WAITING/READY ({len(skipped_jobs_info['not_waiting'])} 个):")
                    for info in skipped_jobs_info['not_waiting']:
                        # 🔥 修复：显示正确的工序信息
                        status_str = f"状态={info['status']}"
                        completed_str = f"已完成工序={info['completed_operations']}"
                        
                        # 显示正在处理的工序或下一个要处理的工序
                        if info.get('actual_operation') is not None:
                            operation_str = f"正在处理工序={info['actual_operation']}"
                        elif info.get('next_operation') is not None:
                            operation_str = f"下一个工序={info['next_operation']}"
                        else:
                            # 🔥 修复：从 completed_operations 推断（替代已移除的 current_operation）
                            completed_ops = info.get('completed_operations', [])
                            if completed_ops:
                                inferred_next = max(completed_ops) + 1
                                operation_str = f"推断下一个工序={inferred_next}"
                            else:
                                operation_str = "无法确定工序"
                        
                        print(f"    工件 {info['job_id']}: {status_str}, {operation_str}, {completed_str}")
                if skipped_jobs_info['processing']:
                    print(f"  正在处理中: {[(info['job_id'], info['machine_id']) for info in skipped_jobs_info['processing']]}")
                if skipped_jobs_info['not_arrived']:
                    not_arrived_list = [(info['job_id'], f"arrival={info['arrival_time']:.2f}") for info in skipped_jobs_info['not_arrived']]
                    print(f"  未到达: {not_arrived_list}")
                if skipped_jobs_info['no_available_ops']:
                    print(f"  没有可执行工序 ({len(skipped_jobs_info['no_available_ops'])} 个):")
                    for info in skipped_jobs_info['no_available_ops']:
                        print(f"    工件 {info['job_id']}: completed_count={info['completed_count']}")
                        print(f"      工序详情:")
                        for op_info in info['operations']:
                            status = "✓已完成" if op_info['completed'] else "○未完成"
                            print(f"        工序 {op_info['index']}: position={op_info['position']}, type={op_info['type']}, {status}")
        
        return available_tasks
    
    def coordinate_hierarchical_step(self,
                                     current_time: float,
                                     *,
                                     force_release: bool = False,
                                     immediate_allocation: bool = False) -> Dict[str, Any]:
        """
        层级协调步骤：环境任务 → 任务池 → Task Agent主动查询和选择 → Machine Agent分配
        
        新流程（RL友好）：
        1. 从环境收集可用工件任务到任务池
        2. Task Agent 主动查询任务池（get_available_tasks）
        3. Task Agent 决定选择哪个任务
        4. Machine Agent 为选中的任务选择机器
        5. 执行分配计划（生成运输请求）
        6. 任务一旦被消费（生成运输请求成功），立即从任务池移除（remove_task）
        
        核心思想：TaskPool 永远只包含"尚未被消费的任务"
        任务一旦被消费（生成运输请求成功），生命周期结束，必须移除
        
        返回一个描述协调结果的字典，后续可用于实际执行/训练
        """
        coordination_summary: Dict[str, Any] = {
            "collected_tasks": [],
            "released_tasks": [],
            "selected_task": None,
            "allocation_plan": None,
            "pending_tasks": self.task_pool.pending_count()
        }

        # 1. 从环境收集可用任务到任务池
        available_tasks = self.collect_available_tasks_from_environment(current_time)
        
        # 缺失3：TaskAgent 绝对不允许在 TRANSPORT_PENDING 时看到任务
        # 传递 job_getter 给 add_task，确保只添加 WAITING 状态的任务
        def get_job_by_id(job_id: int):
            return next((j for j in self.env.jobs if j.id == job_id), None)
        
        for task in available_tasks:
            self.task_pool.add_task(task, job_getter=get_job_by_id)
        coordination_summary["collected_tasks"] = available_tasks
        
        # 清理无效任务（工件已取消或已完成的任务）
        valid_job_ids = {job.id for job in self.env.jobs}
        cleaned_count = self.task_pool.cleanup_invalid_tasks(valid_job_ids)
        
        # 关键修复：清理非 WAITING 状态工件的任务
        # READY、TRANSPORT_PENDING、TRANSPORTING 状态的工件不应在 TaskPool 中有任务
        # 因为这些状态的工件已经进入运输或加工流程，应该由 Machine 层处理
        waiting_job_ids = {job.id for job in self.env.jobs if job.status == JobStatus.WAITING}
        cleaned_non_waiting = self.task_pool.cleanup_non_waiting_tasks(waiting_job_ids)
        if cleaned_non_waiting > 0:
            print(f"[TaskPool清理] 清理了 {cleaned_non_waiting} 个非 WAITING 状态工件的任务")

        # 2. Task Agent 主动查询任务池（获取可行动作列表）
        # 获取空闲机器（用于可行性检查）
        current_idle_machines = {
            m.id for m in self.env.machines 
            if m.status == MachineStatus.IDLE
        }
        self._last_idle_machines = current_idle_machines
        
        # Task Agent 查询可用任务（Action Mask）
        # 缺失3：传递 job_getter，确保只返回 WAITING 状态的任务
        def get_job_by_id(job_id: int):
            return next((j for j in self.env.jobs if j.id == job_id), None)
        
        available_tasks_from_pool = self.task_pool.get_available_tasks(
            current_time,
            idle_machines=current_idle_machines if current_idle_machines else None,
            candidate_machines_getter=self._get_candidate_machines if self.machine_agent else None,
            job_getter=get_job_by_id  # 确保只返回 WAITING 状态的任务
        )
        
        # 3. Task Agent 决定选择任务（决定何时释放、释放哪个）
        idle_machines_list = [m for m in self.env.machines if m.status == MachineStatus.IDLE]
        num_idle_machines = len(idle_machines_list)
        
        # ============================================================
        # 术语定义说明：
        # ============================================================
        # selected_tasks (选中任务)
        #   定义位置：本方法中，通过task_agent.act选择
        #   含义：Task Selection Agent从任务池可用任务中选择的任务列表
        #   来源：Task Agent 主动查询任务池，决定选择哪些任务
        #   类型：List[TaskAction]
        selected_tasks = []
        
        # allocation_plans (分配计划)
        #   定义位置：本方法中，在Machine Agent选择机器后构建
        #   含义：Machine Selection Agent为选中任务分配的机器计划列表
        #   结构：每个计划包含 {"task": TaskAction, "candidate_machines": List[int], "machine_action": int}
        #   来源：Machine Agent为每个selected_task选择机器，构建分配计划
        #   类型：List[Dict]
        allocation_plans = []
        
        # Task Agent 主动查询和选择任务
        if self.task_agent is not None and available_tasks_from_pool and num_idle_machines > 0:
            # 构建任务选择状态（包含所有可用任务，供 Agent 决策）
            task_state = self._build_task_selector_state(available_tasks_from_pool)
            
            # Task Agent 决定选择多少个任务（不超过空闲机器数）
            # 注意：Agent 可以决定不选择任何任务（不作为也是一种决策）
            num_to_select = min(len(available_tasks_from_pool), num_idle_machines)
            
            # 选择任务：使用单次选择（循环选择num_to_select个任务）
            # 约束1：Task Agent 的动作必须允许「不释放」
            # 动作索引 = len(available_tasks_from_pool) 表示"不释放"
            NO_OP_ACTION = len(available_tasks_from_pool)
            valid_actions = list(range(len(available_tasks_from_pool))) + [NO_OP_ACTION]
            
            # 🔥 关键修复：生成 Action Mask
            # Action Mask 确保 Agent 只能从有效动作中选择，避免无效动作的噪声
            action_mask = np.zeros(self.task_agent.action_size, dtype=np.float32)
            for action_id in valid_actions:
                if 0 <= action_id < self.task_agent.action_size:
                    action_mask[action_id] = 1.0
            
            # 调试：输出Task Agent的选择信息
            print(f"[Task Agent调试] 时间 {current_time:.2f}: Task Agent开始选择任务")
            print(f"  可用任务数: {len(available_tasks_from_pool)}, 空闲机器数: {num_idle_machines}, 计划选择数: {num_to_select}")
            print(f"  有效动作范围: 0-{len(available_tasks_from_pool)-1}, NO_OP={NO_OP_ACTION}")
            print(f"  Action Mask: {np.sum(action_mask)}/{len(action_mask)} 个动作有效")
            
            if valid_actions:
                # 循环选择多个任务（但 Agent 可以选择不释放）
                for _ in range(num_to_select):
                    if not valid_actions or len(valid_actions) == 1:  # 只剩下 NO_OP 动作
                        break
                    # 🔥 传递 action_mask 给 Agent
                    raw_action = self.task_agent.act(task_state, valid_actions=valid_actions, action_mask=action_mask)
                    print(f"[Task Agent调试] Task Agent选择动作: {raw_action} (NO_OP={NO_OP_ACTION})")
                    
                    # 检查是否是"不释放"动作
                    if raw_action == NO_OP_ACTION:
                        # Agent 选择不释放，记录经验并继续
                        print(f"[Task Agent调试] Task Agent选择不释放任务 (NO_OP_ACTION)")
                        if hasattr(self.task_agent, 'remember'):
                            remaining_tasks = [t for t in available_tasks_from_pool if t not in selected_tasks]
                            next_task_state = self._build_task_selector_state(remaining_tasks)
                            # 不释放的reward为0或小的负值（鼓励Agent在合适的时候释放）
                            reward = -0.1  # 小的负reward，让Agent学习何时应该释放
                            done = False
                            self.task_agent.remember(task_state, NO_OP_ACTION, reward, next_task_state, done)
                        break  # 如果选择不释放，停止选择
                    
                    selected_task = self._select_task_from_released(available_tasks_from_pool, raw_action)
                    if selected_task:
                        selected_tasks.append(selected_task)
                        print(f"[Task Agent调试] Task Agent选中任务: 工件{selected_task.job_id}, 工序{selected_task.operation_index}")
                        # 注意：任务不会在这里移除，而是在执行成功后移除（在 execute_allocation_plan 中）
                        # 从valid_actions中移除已选择的任务（但保留NO_OP动作）
                        task_index = available_tasks_from_pool.index(selected_task)
                        if task_index in valid_actions:
                            valid_actions.remove(task_index)
                            # 🔥 更新 Action Mask：将已选择的任务标记为无效
                            if 0 <= task_index < len(action_mask):
                                action_mask[task_index] = 0.0
                    else:
                        print(f"[Task Agent调试] Task Agent选择的动作 {raw_action} 无法映射到有效任务")
                        # 🔥 如果动作无效，也更新 mask（防御性处理）
                        if 0 <= raw_action < len(action_mask):
                            action_mask[raw_action] = 0.0
        else:
            # 调试：输出为什么Task Agent没有选择任务
            if self.task_agent is None:
                print(f"[Task Agent调试] 时间 {current_time:.2f}: Task Agent未初始化")
            elif not available_tasks_from_pool:
                print(f"[Task Agent调试] 时间 {current_time:.2f}: 没有可用任务 (available_tasks_from_pool为空)")
            elif num_idle_machines == 0:
                print(f"[Task Agent调试] 时间 {current_time:.2f}: 没有空闲机器 (num_idle_machines=0)")
        
            # 存储Task Selection Agent的经验
            if selected_tasks and hasattr(self.task_agent, 'remember'):
                # 更新状态：移除已选择的任务
                remaining_tasks = [t for t in available_tasks_from_pool if t not in selected_tasks]
                next_task_state = self._build_task_selector_state(remaining_tasks)
                
                for selected_task in selected_tasks:
                    try:
                        task_index = available_tasks_from_pool.index(selected_task)
                        reward = self._calculate_task_reward(selected_task)
                        done = False  # 任务选择不会导致episode结束
                        self.task_agent.remember(task_state, task_index, reward, next_task_state, done)
                    except (ValueError, IndexError):
                        # 如果找不到任务索引，跳过
                        continue
        
        # 更新 released_tasks（用于兼容性，实际已由 Agent 决定）
        coordination_summary["released_tasks"] = selected_tasks
        
        # 4. 批量决策：Machine Agent 为每个选中的任务选择机器（使用批量决策提高效率）
        if selected_tasks:
            # 为每个任务获取候选机器
            candidate_machines_list = [self._get_candidate_machines(task) for task in selected_tasks]
            
            if self.machine_agent is not None:
                # 构建批量机器选择状态
                batch_machine_states = self._build_batch_machine_selector_states(
                    selected_tasks, candidate_machines_list
                )
                
                # 批量决策：一次为多个任务选择机器
                if hasattr(self.machine_agent, 'act_batch'):
                    batch_machine_actions = self.machine_agent.act_batch(
                        batch_machine_states, candidate_machines_list
                    )
                else:
                    # 回退到单个选择模式
                    batch_machine_actions = []
                    for task, candidate_machines in zip(selected_tasks, candidate_machines_list):
                        if candidate_machines:
                            machine_state = self._build_machine_selector_state(task, candidate_machines)
                            machine_action = self.machine_agent.act(machine_state, candidate_machines)
                            batch_machine_actions.append(machine_action)
                        else:
                            batch_machine_actions.append(None)
                
                # 构建分配计划（处理机器冲突和同一工件的重复分配）并存储Machine Agent经验
                used_machines = set()
                used_jobs = set()  # 修复：跟踪已分配的工件，防止同一工件的不同工序并行处理
                for task, candidate_machines, machine_action in zip(
                    selected_tasks, candidate_machines_list, batch_machine_actions
                ):
                    final_machine_action = None
                    
                    # 修复：检查该工件是否已经在本次分配中被分配（防止同一工件的不同工序并行处理）
                    if task.job_id in used_jobs:
                        # 该工件已经在本次分配中被分配，跳过
                        continue
                    
                    # 约束2：Machine Agent 必须允许「拒绝」
                    REJECT_ACTION = self.env.num_machines
                    if machine_action == REJECT_ACTION:
                        # Machine Agent 选择拒绝分配，记录经验并跳过
                        if hasattr(self.machine_agent, 'remember'):
                            machine_state = self._build_machine_selector_state(task, candidate_machines)
                            # 拒绝的reward为小的负值（鼓励Agent在合适的时候分配）
                            reward = -0.2
                            done = False
                            # 构建下一个状态（任务仍然可用）
                            next_machine_state = machine_state  # 状态不变
                            self.machine_agent.remember(machine_state, REJECT_ACTION, reward, next_machine_state, done)
                        continue  # 跳过该任务
                    
                    # 关键检查：确保Machine Agent选择的机器在候选机器列表中
                    if machine_action is not None:
                        if machine_action not in candidate_machines:
                            # Machine Agent选择了不在候选列表中的机器
                            job = next((j for j in self.env.jobs if j.id == task.job_id), None)
                            if job and task.operation_index is not None:
                                op = job.operations[task.operation_index]
                                operation_type = op.get('type') if isinstance(op, dict) else op
                                print(f"错误：Machine Agent为工件 {task.job_id} 的工序 {task.operation_index} (类型 {operation_type}) 选择了机器 {machine_action}")
                                print(f"      但机器 {machine_action} 不在候选机器列表中: {candidate_machines}")
                                # 验证候选机器列表中的机器是否真的能处理该工序
                                if candidate_machines:
                                    print(f"      候选机器验证:")
                                    for mid in candidate_machines:
                                        if mid < len(self.env.machines):
                                            machine = self.env.machines[mid]
                                            can_process = operation_type in machine.capabilities
                                            print(f"        机器 {mid}: 能力={machine.capabilities}, 能处理={can_process}")
                                print(f"      请检查Machine Agent的训练或候选机器筛选逻辑")
                    
                    # 关键修复：在创建分配计划之前，再次验证机器能力
                    # 确保machine_action在候选列表中，且能处理该工序
                    if machine_action is not None:
                        # 验证1：机器ID是否在候选列表中
                        if machine_action not in candidate_machines:
                            # Machine Agent选择了不在候选列表中的机器，跳过该任务
                            job = next((j for j in self.env.jobs if j.id == task.job_id), None)
                            if job and task.operation_index is not None:
                                op = job.operations[task.operation_index]
                                operation_type = op.get('type') if isinstance(op, dict) else op
                                print(f"错误：Machine Agent为工件 {task.job_id} 的工序 {task.operation_index} (类型 {operation_type}) 选择了机器 {machine_action}")
                                print(f"      但机器 {machine_action} 不在候选机器列表中: {candidate_machines}")
                                continue
                        
                        # 验证2：机器是否真的能处理该工序（最后一道防线）
                        if machine_action < len(self.env.machines):
                            job = next((j for j in self.env.jobs if j.id == task.job_id), None)
                            if job and task.operation_index is not None:
                                op = job.operations[task.operation_index]
                                operation_type = op.get('type') if isinstance(op, dict) else op
                                machine = self.env.machines[machine_action]
                                if operation_type not in machine.capabilities:
                                    # 机器不能处理该工序，跳过该任务
                                    continue
                        
                        # 验证通过，创建分配计划
                        if machine_action not in used_machines:
                            final_machine_action = machine_action
                            allocation_plans.append({
                                "task": task,
                                "candidate_machines": candidate_machines,
                                "machine_action": machine_action
                            })
                            used_machines.add(machine_action)
                            used_jobs.add(task.job_id)  # 标记该工件已被分配
                            print(f"[Machine Agent调试] 创建分配计划: 工件{task.job_id}工序{task.operation_index} -> 机器{machine_action}")
                        else:
                            # 机器已被使用，尝试选择其他候选机器
                            print(f"[Machine Agent调试] 机器{machine_action}已被使用，跳过工件{task.job_id}工序{task.operation_index}")
                            available_machines = [m for m in candidate_machines if m not in used_machines]
                            if available_machines:
                                # 再次验证可用机器是否能处理该工序
                                verified_available = []
                                job = next((j for j in self.env.jobs if j.id == task.job_id), None)
                                if job and task.operation_index is not None:
                                    op = job.operations[task.operation_index]
                                    operation_type = op.get('type') if isinstance(op, dict) else op
                                    for m_id in available_machines:
                                        if m_id < len(self.env.machines):
                                            machine = self.env.machines[m_id]
                                            if operation_type in machine.capabilities:
                                                verified_available.append(m_id)
                                
                                if verified_available:
                                    # 选择第一个可用机器（或使用优先级）
                                    fallback_machine = verified_available[0]
                                    final_machine_action = fallback_machine
                                    allocation_plans.append({
                                        "task": task,
                                        "candidate_machines": candidate_machines,
                                        "machine_action": fallback_machine
                                    })
                                    used_machines.add(fallback_machine)
                                    used_jobs.add(task.job_id)  # 标记该工件已被分配
                    else:
                        # Machine Agent返回None，跳过该任务
                        pass
                    
                    # 存储Machine Selection Agent的经验
                    # 注意：reward 将在 execute_allocation_plan 执行后根据验证结果更新
                    if final_machine_action is not None and hasattr(self.machine_agent, 'remember'):
                        try:
                            machine_state = self._build_machine_selector_state(task, candidate_machines)
                            # 初始reward（如果验证失败，会在执行后更新为负值）
                            reward = self._calculate_machine_reward(task, final_machine_action)
                            # 下一状态：任务已分配，候选机器可能变化
                            next_machine_state = self._build_machine_selector_state(task, candidate_machines)
                            done = False  # 机器分配不会导致episode结束
                            self.machine_agent.remember(machine_state, final_machine_action, reward, next_machine_state, done)
                        except Exception:
                            # 如果构建状态失败，跳过经验存储
                            continue
            else:
                # 没有Machine Agent，使用贪婪匹配
                used_machines = set()
                used_jobs = set()  # 修复：跟踪已分配的工件，防止同一工件的不同工序并行处理
                for task, candidate_machines in zip(selected_tasks, candidate_machines_list):
                    # 修复：检查该工件是否已经在本次分配中被分配
                    if task.job_id in used_jobs:
                        # 该工件已经在本次分配中被分配，跳过
                        continue
                    
                    available_machines = [m for m in candidate_machines if m not in used_machines]
                    if available_machines:
                        # 选择第一个可用机器
                        machine_action = available_machines[0]
                        allocation_plans.append({
                            "task": task,
                            "candidate_machines": candidate_machines,
                            "machine_action": machine_action
                        })
                        used_machines.add(machine_action)
                        used_jobs.add(task.job_id)  # 标记该工件已被分配
        
        # 更新协调摘要
        coordination_summary["selected_tasks"] = selected_tasks
        coordination_summary["allocation_plans"] = allocation_plans
        
        # 兼容旧代码：保留单个任务和分配计划
        if selected_tasks:
            coordination_summary["selected_task"] = selected_tasks[0]
        if allocation_plans:
            coordination_summary["allocation_plan"] = allocation_plans[0]
        
        coordination_summary["pending_tasks"] = self.task_pool.pending_count()
        return coordination_summary

    # ------------------------------------------------------------------
    # 辅助方法（骨架，可按需完善）
    # ------------------------------------------------------------------
    def _build_task_selector_state(self, available_tasks: List[TaskAction]) -> np.ndarray:
        """
        构建Task Selection Agent的输入状态
        输入：全局状态 + 任务池状态（可用任务列表）
        
        Args:
            available_tasks: 任务池中的可用任务列表（未释放的任务，供 Agent 选择）
            
        Returns:
            Task Agent的状态向量
        """
        # 全局状态
        global_state = self.state_extractor.get_global_state()
        
        # 任务池状态：可用任务特征（最多考虑max_task_features个任务）
        K = self.max_task_features  # 使用配置的任务特征数量
        task_features = []
        for i in range(K):
            if i < len(available_tasks):
                task = available_tasks[i]
                task_features.extend([
                    (task.job_id or 0) / max(1, self.env.max_jobs),  # 归一化job_id
                    (task.operation_index or 0) / 10.0,  # 归一化operation_index
                    task.priority,  # 优先级
                    (self.env.current_time - task.release_time) / self.env.time_horizon  # 等待时间
                ])
            else:
                task_features.extend([0.0, 0.0, 0.0, 0.0])  # 填充0
        
        # 任务池元信息（可配置维度）
        pool_meta = []
        
        # 第1个元信息：可用任务数量（归一化）
        if self.pool_meta_size >= 1:
            pool_meta.append(len(available_tasks) / self.max_task_features)
        
        # 第2个元信息：任务池占用率
        if self.pool_meta_size >= 2:
            pool_meta.append(self.task_pool.pending_count() / self.task_pool.max_pool_size)
        
        # 如果配置了更多元信息维度，用0填充（可扩展）
        while len(pool_meta) < self.pool_meta_size:
            pool_meta.append(0.0)
        
        pool_meta = np.array(pool_meta)
        
        return np.concatenate([global_state, np.array(task_features), pool_meta])
    
    def _select_task_from_released(self, available_tasks: List[TaskAction], raw_action: Any) -> Optional[TaskAction]:
        """
        根据Task Agent的动作从可用任务中选择一个任务
        
        Args:
            available_tasks: 可用任务列表（从任务池查询得到）
            raw_action: Task Agent的原始动作输出（任务索引）
            
        Returns:
            选中的任务，如果动作无效则返回None
        """
        if not available_tasks or raw_action is None:
            return None
        
        # 将动作解码为任务索引
        # 假设动作是任务在可用任务列表中的索引
        try:
            task_index = int(raw_action)
            if 0 <= task_index < len(available_tasks):
                return available_tasks[task_index]
        except (ValueError, TypeError):
            pass
        
        # 如果动作无效，返回None（让 Agent 学习正确的动作）
        # 不再使用 fallback 策略，让 Agent 承担决策责任
        return None
    
    def _build_batch_machine_selector_states(self, 
                                            selected_tasks: List[TaskAction],
                                            candidate_machines_list: List[List[int]]) -> np.ndarray:
        """
        构建批量机器选择状态（用于并行决策）
        
        Args:
            selected_tasks: 选中的任务列表
            candidate_machines_list: 每个任务的候选机器列表
            
        Returns:
            批量状态矩阵（shape: [len(selected_tasks), state_size]）
        """
        states = []
        for task, candidate_machines in zip(selected_tasks, candidate_machines_list):
            state = self._build_machine_selector_state(task, candidate_machines)
            states.append(state)
        
        return np.array(states)

    def _get_candidate_machines(self, task_action: TaskAction) -> List[int]:
        """
        根据任务动作筛选可加工的机器列表
        
        关键修复：优先选择工件已经到达的机器（如果该机器能处理该工序）
        这样可以避免AGV运输到一个机器，但Machine Agent选择另一个机器的问题
        """
        candidates = []

        if task_action.job_id is None:
            return candidates

        # 获取工件
        job = next((j for j in self.env.jobs if j.id == task_action.job_id), None)
        if job is None:
            return candidates

        # 获取任务的工序类型
        operation_type = task_action.metadata.get('operation_type', '')
        if not operation_type and task_action.operation_index is not None:
            # 如果metadata中没有，从工件中获取
            if task_action.operation_index < len(job.operations):
                op = job.operations[task_action.operation_index]
                if isinstance(op, dict):
                    operation_type = op.get('type', '')
                elif isinstance(op, str):
                    operation_type = op
                else:
                    operation_type = str(op) if op else ''
            else:
                print(f"错误：工序索引 {task_action.operation_index} 超出工件 {task_action.job_id} 的工序范围 [0, {len(job.operations)})")
                return candidates

        # 修复：如果没有工序类型信息，不应该返回所有机器
        # 这会导致Machine Agent选择错误的机器
        if not operation_type:
            # 如果无法获取工序类型，返回空列表（不允许分配）
            # 无法获取工序类型，返回空列表
            return candidates
        
        # 验证工序类型获取是否正确
        if task_action.operation_index is not None and task_action.operation_index < len(job.operations):
            op = job.operations[task_action.operation_index]
            expected_type = op.get('type') if isinstance(op, dict) else op
            if expected_type != operation_type:
                operation_type = expected_type  # 使用实际工序类型

        # 筛选能处理该工序类型的机器
        # 移除锁定机制：让Machine Agent每次都从所有能处理该工序的机器中选择
        # execute_allocation_plan中已经有足够的检查防止重复分配
        candidates = []
        for machine_id, machine in enumerate(self.env.machines):
            # 检查机器是否能处理该工序类型（不管机器状态）
            # 使用精确匹配，确保工序类型字符串完全一致
            if operation_type in machine.capabilities:
                candidates.append(machine_id)
        
        # 验证候选机器列表中的机器是否真的能处理该工序
        invalid_candidates = []
        for machine_id in candidates:
            if machine_id < len(self.env.machines):
                machine = self.env.machines[machine_id]
                if operation_type not in machine.capabilities:
                    invalid_candidates.append(machine_id)
        
        if invalid_candidates:
            # 移除无效的候选机器
            candidates = [m for m in candidates if m not in invalid_candidates]
        
        if candidates:
            # 验证候选机器列表中的每个机器是否真的能处理该工序
            verified_candidates = []
            for machine_id in candidates:
                if machine_id < len(self.env.machines):
                    machine = self.env.machines[machine_id]
                    can_process = operation_type in machine.capabilities
                    if can_process:
                        verified_candidates.append(machine_id)
            
            # 如果验证后的候选列表与原始列表不同，使用验证后的列表
            if len(verified_candidates) != len(candidates):
                candidates = verified_candidates
        
        # 验证：确保候选机器列表不为空，且所有候选机器都能处理该工序类型
        if candidates:
            # 验证所有候选机器确实能处理该工序类型
            invalid_candidates = []
            for machine_id in candidates:
                if machine_id >= len(self.env.machines):
                    invalid_candidates.append(machine_id)
                    continue
                machine = self.env.machines[machine_id]
                if operation_type not in machine.capabilities:
                    invalid_candidates.append(machine_id)
            
            if invalid_candidates:
                # 移除无效的候选机器
                candidates = [m for m in candidates if m not in invalid_candidates]
        
        # 关键修复：确保候选机器列表中的机器都在动作空间范围内
        # 获取Machine Agent的动作空间大小
        if hasattr(self.machine_agent, 'action_size'):
            action_size = self.machine_agent.action_size
            # 过滤掉超出动作空间范围的机器ID
            valid_candidates = [m for m in candidates if 0 <= m < action_size]
            if len(valid_candidates) != len(candidates):
                # 有机器被过滤掉，说明动作空间大小设置有问题
                invalid_machines = [m for m in candidates if m not in valid_candidates]
                print(f"错误：候选机器列表中的机器 {invalid_machines} 超出动作空间范围 [0, {action_size})")
                print(f"      动作空间大小可能设置错误，需要至少 {max(candidates) + 1 if candidates else 0} 但当前只有 {action_size}")
                candidates = valid_candidates

        return candidates

    def _build_machine_selector_state(self,
                                      task_action: TaskAction,
                                      candidate_machines: List[int]) -> np.ndarray:
        """
        构建Machine Selection Agent的输入状态
        当前实现：全局状态 + 候选机器one-hot（骨架）
        """
        global_state = self.state_extractor.get_global_state()
        machine_mask = np.zeros(len(self.env.machines), dtype=np.float32)
        for mid in candidate_machines:
            machine_mask[mid] = 1.0

        task_features = np.array([
            (task_action.job_id or 0) / max(1, self.env.max_jobs),
            task_action.operation_index or 0,
            task_action.priority
        ], dtype=np.float32)

        return np.concatenate([global_state, machine_mask, task_features])
    
    def _calculate_task_reward(self, task: TaskAction) -> float:
        """
        计算任务选择奖励
        
        Args:
            task: 选中的任务
            
        Returns:
            奖励值
        """
        reward = 0.0
        
        # 基础奖励：基于任务优先级
        reward += task.priority * 10.0
        
        # 惩罚等待时间：等待时间越长，奖励越低
        wait_time = self.env.current_time - task.release_time
        reward -= wait_time * 0.1
        
        # 奖励归一化（可选）
        reward = max(reward, -100.0)  # 限制最小奖励
        
        return reward
    
    def _calculate_machine_reward(self, task: TaskAction, machine_id: int) -> float:
        """
        计算机器分配奖励
        
        Args:
            task: 分配的任务
            machine_id: 分配的机器ID
            
        Returns:
            奖励值
        """
        reward = 0.0
        
        # 基础奖励：成功分配
        reward += 10.0
        
        # 考虑机器效率：效率越高，奖励越高
        if 0 <= machine_id < len(self.env.machines):
            machine = self.env.machines[machine_id]
            # 修复：移除机器效率参数，默认全部为1.0（不再乘以efficiency）
            # reward *= machine.efficiency
        
        # 考虑任务优先级：优先级越高，奖励越高
        reward *= (1.0 + task.priority * 0.5)
        
        return reward

