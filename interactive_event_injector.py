"""
交互式事件注入器
支持在运行时手动触发突发事件，真正体现"突发性"
"""

import threading
import queue
from typing import Optional, Dict
from dynamic_events import EventType, DynamicEvent, FileEventStream
from flexible_shop_environment import MachineStatus

class InteractiveEventInjector:
    """交互式事件注入器 - 在运行时通过命令行输入触发事件"""
    
    def __init__(self, event_stream: FileEventStream, environment):
        """
        初始化交互式事件注入器
        
        Args:
            event_stream: 事件流实例，用于添加运行时事件
            environment: 车间环境实例，用于获取当前状态
        """
        self.event_stream = event_stream
        self.env = environment
        self.running = False
        self.input_thread = None
        self.input_queue = queue.Queue()
        self._in_interactive_mode = False  # 标记是否在交互模式中
        
        # 真实时间与仿真时间的映射
        import time
        self.real_time_start = None  # 调度开始时的真实时间（秒）
        self.sim_time_start = None  # 调度开始时的仿真时间
        self.time_mapping_initialized = False  # 是否已初始化时间映射
        
        # 事件类型帮助信息
        self.event_help = {
            '1': {
                'type': EventType.MACHINE_FAILURE,
                'name': '机器故障',
                'params': {
                    'machine_id': '机器ID (0-{})',
                    'repair_time': '修复时间 (分钟)',
                    'failure_type': '故障类型 (mechanical/electrical/software)'
                }
            },
            '2': {
                'type': EventType.JOB_ADDITION,
                'name': '新增工件订单',
                'params': {
                    'job_id': '工件ID (可选，不填则自动生成)',
                    'operations': '工序列表（支持两种模式）\n'
                                 '  模式1（简单）：用逗号分隔，如 OP0-0,OP2-2,OP3-4（所有工序为灵活顺序）\n'
                                 '  模式2（详细）：逐个定义，支持固定顺序和灵活顺序\n'
                                 '    - 灵活顺序：直接输入工序类型，如 OP4-3\n'
                                 '    - 固定顺序：输入 工序类型,position，如 OP0-0,0（position从0开始）',
                    'priority': '优先级 (默认1.0)',
                    'due_date': '截止日期 (默认400.0)'
                }
            },
            '3': {
                'type': EventType.JOB_CANCELLATION,
                'name': '取消工件订单',
                'params': {
                    'job_id': '工件ID'
                }
            },
            '4': {
                'type': EventType.MACHINE_REPAIR,
                'name': '机器修复',
                'params': {
                    'machine_id': '机器ID',
                    'repair_time': '修复时长 (分钟)'
                }
            }
        }
    
    def start(self):
        """启动交互式输入监听"""
        if self.running:
            return
        
        self.running = True
        
        # 初始化真实时间与仿真时间的映射
        import time
        self.real_time_start = time.time()  # 记录调度开始时的真实时间（秒）
        self.sim_time_start = self.env.current_time  # 记录调度开始时的仿真时间
        self.time_mapping_initialized = True
        
        # 使用后台线程监听输入（非阻塞）
        self.input_thread = threading.Thread(target=self._input_listener, daemon=True)
        self.input_thread.start()
        self._print_help()
    
    def stop(self):
        """停止交互式输入监听"""
        self.running = False
    
    def _print_help(self):
        """打印帮助信息"""
        print("\n" + "="*60)
        print("交互式事件注入器已启动！")
        print("="*60)
        print("程序将自动运行，不会暂停")
        print("如需注入事件，请在程序运行时直接输入 'i' 然后按回车")
        print("="*60)
        print("支持的事件类型：")
        print("  1 - 机器故障 (machine_failure)")
        print("  2 - 新增工件订单 (job_addition)")
        print("  3 - 取消工件订单 (job_cancellation)")
        print("  4 - 机器修复 (machine_repair)")
        print("  h - 显示帮助信息")
        print("  s - 显示当前状态")
        print("  q - 退出交互模式（继续自动运行）")
        print("="*60)
        print("💡 提示：事件注入支持两种时间模式：")
        print("  - 模式1（默认）：直接指定仿真时间（输入分钟数，如35表示在仿真时间35分钟时发生）")
        print("  - 模式2：使用当前仿真时间（立即发生）")
        print("  - 模式3：基于真实时间映射到仿真时间")
        print("="*60 + "\n")
    
    def _input_listener(self):
        """
        输入监听线程（后台持续监听，非阻塞）
        跨平台实现：在Windows和Linux上都能正常工作
        """
        import sys
        import time
        import platform
        
        # 检测操作系统类型（用于调试信息）
        is_windows = platform.system() == 'Windows'
        
        while self.running:
            try:
                # 只在非交互模式下监听 'i'
                # 如果正在交互模式中，暂停监听，避免与主线程的 input() 冲突
                if hasattr(self, '_in_interactive_mode') and self._in_interactive_mode:
                    time.sleep(0.1)  # 短暂休眠，避免占用CPU
                    continue
                
                # 跨平台输入处理：使用阻塞的 input()，通过 _in_interactive_mode 标志避免冲突
                # 注意：多个线程同时使用 input() 可能会有问题，因此通过标志来避免冲突
                # 如果进入交互模式，后台线程会暂停监听
                # 在Linux和Windows上，input()的行为是一致的
                try:
                    line = input().strip().lower()
                except (EOFError, KeyboardInterrupt):
                    # 输入结束或中断，停止监听（这在Linux和Windows上都适用）
                    break
                
                # 再次检查是否在交互模式中（可能在等待 input() 时进入了交互模式）
                if hasattr(self, '_in_interactive_mode') and self._in_interactive_mode:
                    # 如果已经进入交互模式，忽略这次输入
                    continue
                
                if line == 'i':
                    # 将 'i' 放入队列，主线程会检查并处理
                    self.input_queue.put('i')
                    # 打印调试信息（可选）
                    # print(f"[调试] 后台线程检测到 'i'，已放入队列")
                # 其他输入忽略（只监听 'i'），但会被消耗掉
                # 这可能导致用户在输入 'i' 后立即输入的其他内容被忽略
            except (EOFError, KeyboardInterrupt):
                # 输入结束或中断，停止监听
                break
            except Exception as e:
                # 其他错误，继续监听
                # 打印错误信息以便调试（跨平台）
                import traceback
                print(f"[调试] 后台输入监听错误 ({platform.system()}): {e}")
                traceback.print_exc()
                time.sleep(0.1)  # 出错后短暂休眠，避免快速循环
                pass
    
    def check_for_input_i(self) -> bool:
        """
        非阻塞检查用户是否输入了 'i'（用于触发交互式事件注入）
        通过检查输入队列来判断
        
        Returns:
            bool: 如果检测到用户输入了 'i'，返回 True
        """
        try:
            # 非阻塞检查队列中是否有 'i'
            # 修复：清空队列中所有的 'i'，只返回一次 True
            found_i = False
            while not self.input_queue.empty():
                try:
                    item = self.input_queue.get_nowait()
                    if item == 'i':
                        found_i = True
                        # 继续清空队列，避免重复触发
                except queue.Empty:
                    break
            return found_i
        except Exception:
            # 其他错误，忽略
            pass
        
        return False
    
    def prompt_and_inject_event(self):
        """
        提示用户输入并注入事件
        这是一个阻塞方法，在主线程中调用
        """
        # 标记进入交互模式，暂停后台线程监听
        self._in_interactive_mode = True
        
        print("\n--- 交互式事件注入 ---")
        print("选择事件类型:")
        for key, info in self.event_help.items():
            print(f"  {key} - {info['name']} ({info['type'].value})")
        print("  h - 帮助信息")
        print("  s - 显示当前状态")
        print("  q - 返回自动运行")
        
        # 添加误触保护：循环输入直到有效选项或退出
        while True:
            choice = input("\n请输入选项 (1-4/h/s/q): ").strip().lower()
            
            if choice == 'q':
                print("退出交互模式，继续自动运行...")
                self._in_interactive_mode = False  # 退出交互模式，恢复后台监听
                return
            elif choice == 'h':
                self._show_detailed_help()
                # 显示帮助后，可以选择继续或退出
                continue_choice = input("\n按回车返回事件选择，或输入 'q' 退出: ").strip().lower()
                if continue_choice == 'q':
                    self._in_interactive_mode = False  # 退出交互模式，恢复后台监听
                    return
                # 重新显示选项
                print("\n选择事件类型:")
                for key, info in self.event_help.items():
                    print(f"  {key} - {info['name']} ({info['type'].value})")
                print("  h - 帮助信息")
                print("  s - 显示当前状态")
                print("  q - 返回自动运行")
                continue
            elif choice == 's':
                self._show_current_status()
                # 显示状态后，可以选择继续或退出
                continue_choice = input("\n按回车返回事件选择，或输入 'q' 退出: ").strip().lower()
                if continue_choice == 'q':
                    self._in_interactive_mode = False  # 退出交互模式，恢复后台监听
                    return
                # 重新显示选项
                print("\n选择事件类型:")
                for key, info in self.event_help.items():
                    print(f"  {key} - {info['name']} ({info['type'].value})")
                print("  h - 帮助信息")
                print("  s - 显示当前状态")
                print("  q - 返回自动运行")
                continue
            elif choice in self.event_help:
                self._inject_event_by_type(choice)
                self._in_interactive_mode = False  # 退出交互模式，恢复后台监听
                return  # 成功注入事件后退出
            else:
                print(f"无效选项: {choice}")
                print("请重新输入有效选项 (1-4/h/s/q)，或输入 'q' 退出")
                continue
    
    def _handle_command(self, command: str, params: Optional[str] = None):
        """处理命令（在非阻塞模式下）"""
        if command == 'q':
            print("\n退出交互模式，继续自动运行...")
            self.stop()
        elif command == 'h':
            self._show_detailed_help()
        elif command == 's':
            self._show_current_status()
        elif command in self.event_help:
            if params:
                # 快速模式：解析参数
                self._inject_event_quick(command, params)
            else:
                # 提示模式：需要用户输入
                print(f"\n准备注入: {self.event_help[command]['name']}")
                print("（提示：建议在主循环暂停时使用 prompt_and_inject_event() 方法）")
    
    def _inject_event_by_type(self, choice: str):
        """根据类型注入事件"""
        info = self.event_help[choice]
        event_type = info['type']
        
        # 询问用户使用哪种时间模式
        print(f"\n注入事件: {info['name']}")
        print(f"当前仿真时间: {self.env.current_time:.2f}")
        
        # 显示真实时间信息
        if self.time_mapping_initialized:
            import time
            elapsed_real_time = time.time() - self.real_time_start  # 真实时间流逝（秒）
            elapsed_sim_time = self.env.current_time - self.sim_time_start  # 仿真时间流逝
            
            if elapsed_sim_time > 0:
                time_ratio = elapsed_real_time / elapsed_sim_time  # 真实时间/仿真时间比例
                print(f"已运行真实时间: {elapsed_real_time:.1f} 秒 ({elapsed_real_time/60:.2f} 分钟)")
                print(f"已运行仿真时间: {elapsed_sim_time:.2f}")
                print(f"时间比例: 1 单位仿真时间 ≈ {time_ratio:.4f} 秒真实时间")
            
            print("\n选择事件发生时间模式：")
            print("  1 - 指定仿真时间（直接输入分钟数，如35表示在仿真时间35分钟时发生）")
            print("  2 - 使用当前仿真时间（立即发生）")
            print("  3 - 基于真实时间映射到仿真时间")
            time_mode = input("请选择模式 (1/2/3，默认1): ").strip() or "1"
        else:
            time_mode = "1"
        
        # 确定事件发生时间
        if time_mode == "1":
            # 模式1：直接指定仿真时间
            print("\n直接指定仿真时间：")
            print(f"  当前仿真时间: {self.env.current_time:.2f} 分钟")
            print("  提示：输入目标仿真时间（分钟），事件将在该仿真时间点发生")
            print("  例如：输入35表示在仿真时间35分钟时注入事件")
            
            sim_time_input = input("输入目标仿真时间（分钟，直接回车使用当前仿真时间）: ").strip()
            
            if sim_time_input:
                try:
                    target_sim_time = float(sim_time_input)
                    if target_sim_time < self.env.current_time:
                        print(f"警告：目标仿真时间 ({target_sim_time:.2f} 分钟) 早于当前仿真时间 ({self.env.current_time:.2f} 分钟)")
                        use_current = input("是否使用当前仿真时间？(y/n，默认y): ").strip().lower() or "y"
                        if use_current == 'y':
                            current_time = self.env.current_time
                        else:
                            print("已取消事件注入")
                            return
                    else:
                        current_time = target_sim_time
                        print(f"  目标仿真时间: {target_sim_time:.2f} 分钟")
                except ValueError:
                    print("错误：输入格式无效，使用当前仿真时间")
                    current_time = self.env.current_time
            else:
                # 使用当前仿真时间
                current_time = self.env.current_time
        elif time_mode == "2":
            # 模式2：使用当前仿真时间（立即发生）
            current_time = self.env.current_time
        elif time_mode == "3" and self.time_mapping_initialized:
            # 模式2：基于真实时间映射
            import time
            print("\n基于真实时间的事件注入：")
            print("  提示：输入真实时间（分钟），系统会自动映射到对应的仿真时间")
            print("  例如：如果已运行15分钟真实时间，输入15表示在当前真实时间点注入事件")
            
            real_time_input = input("输入目标真实时间（分钟，直接回车使用当前真实时间）: ").strip()
            
            if real_time_input:
                try:
                    target_real_time_minutes = float(real_time_input)
                    target_real_time_seconds = target_real_time_minutes * 60
                    
                    # 计算从开始到目标真实时间的流逝
                    target_elapsed_real = target_real_time_seconds
                    current_elapsed_real = time.time() - self.real_time_start
                    
                    if target_elapsed_real < current_elapsed_real:
                        print(f"警告：目标真实时间 ({target_real_time_minutes:.2f} 分钟) 早于当前真实时间 ({current_elapsed_real/60:.2f} 分钟)")
                        use_current = input("是否使用当前真实时间？(y/n，默认y): ").strip().lower() or "y"
                        if use_current == 'y':
                            target_elapsed_real = current_elapsed_real
                        else:
                            print("已取消事件注入")
                            return
                    
                    # 计算时间比例并映射到仿真时间
                    elapsed_sim_time = self.env.current_time - self.sim_time_start
                    if elapsed_sim_time > 0 and current_elapsed_real > 0:
                        # 使用当前的时间比例来映射
                        time_ratio = elapsed_sim_time / current_elapsed_real  # 仿真时间/真实时间比例
                        target_elapsed_sim = target_elapsed_real * time_ratio
                        event_sim_time = self.sim_time_start + target_elapsed_sim
                    else:
                        # 如果还没有足够的数据，使用当前仿真时间
                        print("警告：时间映射数据不足，使用当前仿真时间")
                        event_sim_time = self.env.current_time
                    
                    print(f"  目标真实时间: {target_real_time_minutes:.2f} 分钟")
                    print(f"  映射到仿真时间: {event_sim_time:.2f}")
                    current_time = event_sim_time
                except ValueError:
                    print("错误：输入格式无效，使用当前仿真时间")
                    current_time = self.env.current_time
            else:
                # 使用当前真实时间
                current_time = self.env.current_time
        else:
            # 如果time_mapping未初始化，默认使用当前仿真时间
            current_time = self.env.current_time
        
        print(f"事件将在仿真时间 {current_time:.2f} 分钟发生")
        
        params = {}
        
        if event_type == EventType.MACHINE_FAILURE:
            try:
                machine_id = int(input(f"机器ID (0-{len(self.env.machines)-1}): "))
                if machine_id < 0 or machine_id >= len(self.env.machines):
                    print(f"错误：机器ID超出范围 (0-{len(self.env.machines)-1})")
                    return
                
                # 询问是否立即修复
                immediate_repair = input("是否立即修复？(y/n，默认n): ").strip().lower()
                repair_time = 0.0  # 默认不自动修复
                
                if immediate_repair == 'y' or immediate_repair == 'yes':
                    # 如果选择立即修复，输入修复时间（单位：分钟）
                    repair_time = float(input("修复时间 (分钟，默认300.0，即5小时): ") or "300.0")
                    if repair_time <= 0:
                        print("错误：修复时间必须大于0")
                        return
                else:
                    print("机器将保持故障状态，后续可通过'机器修复'事件手动修复")
                
                failure_type = input("故障类型 (mechanical/electrical/software，默认mechanical): ") or "mechanical"
                
                params = {
                    'machine_id': machine_id,
                    'repair_time': repair_time,  # 如果为0，表示不自动修复
                    'failure_type': failure_type,
                    'affected_operations': []  # 可以根据需要添加
                }
            except ValueError as e:
                print(f"输入错误: {e}")
                return
        
        elif event_type == EventType.JOB_ADDITION:
            try:
                job_id_input = input("工件ID (可选，直接回车则自动生成): ").strip()
                if job_id_input:
                    job_id = int(job_id_input)
                    # 检查ID是否已存在
                    existing_ids = [j.id for j in self.env.jobs] + \
                                  [j.id for j in self.env.completed_jobs] + \
                                  (getattr(self.env, 'failed_jobs', []) or [])
                    if job_id in existing_ids:
                        print(f"警告：工件ID {job_id} 已存在，将自动生成新ID")
                        job_id = None
                else:
                    job_id = None
                
                # 选择输入模式
                print("\n工序定义模式：")
                print("  1 - 简单模式（所有工序为灵活顺序，用逗号分隔）")
                print("  2 - 详细模式（逐个定义工序，支持固定顺序和灵活顺序）")
                mode_choice = input("请选择模式 (1/2，默认1): ").strip() or "1"
                
                operations = []
                
                if mode_choice == "1":
                    # 简单模式：只输入工序类型
                    operations_input = input("工序列表 (用逗号分隔，如: OP0-0,OP2-2,OP3-4): ").strip()
                    if not operations_input:
                        print("错误：必须指定工序列表")
                        return
                    operations = [op.strip() for op in operations_input.split(',')]
                
                elif mode_choice == "2":
                    # 详细模式：逐个定义工序
                    print("\n逐个定义工序（输入空行结束）：")
                    print("格式说明：")
                    print("  - 灵活顺序工序：直接输入工序类型，如 OP4-3")
                    print("  - 固定顺序工序：输入 工序类型,position，如 OP0-0,0")
                    print("  - position 从 0 开始，表示该工序是工件的第 (position+1) 个工序")
                    print("  - 示例：OP0-0,0 表示第1个工序，OP2-3,1 表示第2个工序")
                    print("")
                    
                    op_index = 0
                    while True:
                        op_input = input(f"工序 {op_index + 1} (输入空行结束): ").strip()
                        if not op_input:
                            if op_index == 0:
                                print("错误：至少需要定义一个工序")
                                continue
                            break
                        
                        # 解析输入
                        parts = [p.strip() for p in op_input.split(',')]
                        op_type = parts[0]
                        
                        if len(parts) == 1:
                            # 灵活顺序工序（字符串格式）
                            operations.append(op_type)
                        elif len(parts) == 2:
                            # 固定顺序工序（字典格式）
                            try:
                                position = int(parts[1])
                                if position < 0:
                                    print(f"警告：position 必须 >= 0，已视为灵活顺序工序")
                                    operations.append(op_type)
                                else:
                                    operations.append({
                                        'type': op_type,
                                        'position': position
                                    })
                            except ValueError:
                                print(f"警告：position 值无效，已视为灵活顺序工序")
                                operations.append(op_type)
                        else:
                            print(f"警告：输入格式错误，已视为灵活顺序工序")
                            operations.append(op_type)
                        
                        op_index += 1
                
                else:
                    print(f"错误：无效的模式选择 '{mode_choice}'，使用简单模式")
                    operations_input = input("工序列表 (用逗号分隔，如: OP0-0,OP2-2,OP3-4): ").strip()
                    if not operations_input:
                        print("错误：必须指定工序列表")
                        return
                    operations = [op.strip() for op in operations_input.split(',')]
                
                if not operations:
                    print("错误：必须至少定义一个工序")
                    return
                
                priority = float(input("优先级 (默认1.0): ") or "1.0")
                due_date = float(input("截止日期 (默认400.0): ") or "400.0")
                
                params = {
                    'operations': operations,
                    'priority': priority,
                    'due_date': due_date
                }
                if job_id is not None:
                    params['job_id'] = job_id
            except ValueError as e:
                print(f"输入错误: {e}")
                return
        
        elif event_type == EventType.JOB_CANCELLATION:
            try:
                job_id = int(input("工件ID: "))
                params = {
                    'job_id': job_id,
                    'reason': '手动取消'
                }
            except ValueError as e:
                print(f"输入错误: {e}")
                return
        
        elif event_type == EventType.MACHINE_REPAIR:
            try:
                # 查询所有已故障的机器
                broken_machines = []
                for i, machine in enumerate(self.env.machines):
                    if machine.status == MachineStatus.BROKEN:
                        broken_machines.append(i)
                
                # 如果没有故障机器，提示并返回
                if not broken_machines:
                    print("当前没有故障的机器")
                    return
                
                # 显示故障机器列表
                print(f"\n当前已故障的机器列表（共 {len(broken_machines)} 台）：")
                print("-" * 60)
                
                # 尝试从故障日志中获取更多信息
                failure_log = getattr(self.env, 'machine_failure_log', [])
                failure_info_map = {}
                for failure in failure_log:
                    mid = failure.get('machine_id')
                    if mid is not None and 'repaired' not in failure:
                        failure_info_map[mid] = failure
                
                for idx, machine_id in enumerate(broken_machines, 1):
                    failure_info = failure_info_map.get(machine_id, {})
                    failure_time = failure_info.get('start', '未知')
                    failure_type = failure_info.get('failure_type', '未知')
                    duration = failure_info.get('failure_duration', 0.0)
                    
                    print(f"  [{idx}] 机器 {machine_id}")
                    if failure_time != '未知':
                        print(f"      故障时间: {failure_time:.1f}, 故障类型: {failure_type}")
                        if duration > 0:
                            print(f"      故障持续时间: {duration:.1f}")
                    else:
                        print(f"      故障类型: {failure_type}")
                print("-" * 60)
                
                # 让用户选择机器
                while True:
                    choice = input(f"\n请选择要修复的机器 (输入序号 #1-#{len(broken_machines)} 或机器ID，输入 'q' 取消): ").strip()
                    
                    if choice.lower() == 'q':
                        print("已取消修复操作")
                        return
                    
                    # 检查是否是序号格式（#数字）
                    if choice.startswith('#'):
                        try:
                            choice_num = int(choice[1:])  # 去掉 # 符号
                            if 1 <= choice_num <= len(broken_machines):
                                machine_id = broken_machines[choice_num - 1]
                                print(f"已选择序号 {choice_num} 对应的机器 {machine_id}")
                                break
                            else:
                                print(f"序号超出范围，请输入 #1-#{len(broken_machines)}")
                                continue
                        except ValueError:
                            print(f"序号格式错误，请输入 #1-#{len(broken_machines)}")
                            continue
                    else:
                        # 尝试作为机器ID解析（纯数字）
                        try:
                            machine_id = int(choice)
                            if machine_id in broken_machines:
                                print(f"已选择机器 {machine_id}")
                                break
                            else:
                                print(f"机器 {machine_id} 不在故障列表中，请从列表中选择")
                                continue
                        except ValueError:
                            print("输入格式错误，请输入序号（#1）或机器ID（纯数字），或 'q' 取消")
                            continue
                
                # 输入修复时间（修复期间机器无法使用，单位：分钟）
                repair_time = float(input("修复时间 (分钟，默认300.0，即5小时): ") or "300.0")
                if repair_time <= 0:
                    print("错误：修复时间必须大于0")
                    return
                
                params = {
                    'machine_id': machine_id,
                    'repair_time': repair_time  # 修复所需时间
                }
            except ValueError as e:
                print(f"输入错误: {e}")
                return
        
        # 注入事件
        self.event_stream.add_runtime_event(
            event_type=event_type,
            parameters=params,
            current_time=current_time
        )
        
        # 显示真实时间信息
        if self.time_mapping_initialized:
            import time
            elapsed_real_time = time.time() - self.real_time_start
            print(f"✓ 事件已注入: {info['name']} 在仿真时间 {current_time:.2f}")
            print(f"  当前真实时间: {elapsed_real_time/60:.2f} 分钟")
            if current_time > self.env.current_time:
                # 如果事件在未来发生，估算对应的真实时间
                elapsed_sim_time = self.env.current_time - self.sim_time_start
                if elapsed_sim_time > 0 and elapsed_real_time > 0:
                    time_ratio = elapsed_sim_time / elapsed_real_time  # 仿真时间/真实时间比例
                    future_sim_time = current_time - self.env.current_time
                    future_real_time = future_sim_time / time_ratio if time_ratio > 0 else 0
                    print(f"  事件将在约 {future_real_time:.2f} 秒（{future_real_time/60:.2f} 分钟）后发生（基于当前时间比例）")
        else:
            print(f"✓ 事件已注入: {info['name']} 在时间 {current_time:.2f}")
    
    def _show_detailed_help(self):
        """显示详细帮助信息"""
        print("\n" + "="*60)
        print("详细帮助信息")
        print("="*60)
        for key, info in self.event_help.items():
            print(f"\n{key}. {info['name']} ({info['type'].value})")
            print("   参数:")
            for param_name, param_desc in info['params'].items():
                max_machines = len(self.env.machines) - 1 if 'machine_id' in param_desc else None
                desc = param_desc.format(max_machines) if max_machines is not None else param_desc
                print(f"     - {param_name}: {desc}")
        print("="*60 + "\n")
    
    def _show_current_status(self):
        """显示当前状态"""
        print("\n" + "="*60)
        print(f"当前仿真时间: {self.env.current_time:.2f}")
        
        # 显示真实时间信息
        if self.time_mapping_initialized:
            import time
            elapsed_real_time = time.time() - self.real_time_start  # 真实时间流逝（秒）
            elapsed_sim_time = self.env.current_time - self.sim_time_start  # 仿真时间流逝
            
            print(f"已运行真实时间: {elapsed_real_time:.1f} 秒 ({elapsed_real_time/60:.2f} 分钟)")
            print(f"已运行仿真时间: {elapsed_sim_time:.2f}")
            
            if elapsed_sim_time > 0 and elapsed_real_time > 0:
                time_ratio = elapsed_sim_time / elapsed_real_time  # 仿真时间/真实时间比例
                print(f"时间比例: 1 秒真实时间 ≈ {time_ratio:.4f} 单位仿真时间")
                
                # 估算makespan对应的真实时间
                if hasattr(self.env, 'makespan') and self.env.makespan > 0:
                    estimated_total_real_time = self.env.makespan / time_ratio if time_ratio > 0 else 0
                    print(f"估算总真实时间（基于当前makespan）: {estimated_total_real_time/60:.2f} 分钟")
        
        print(f"等待工件数: {len(self.env.jobs)}")
        print(f"已完成工件数: {len(self.env.completed_jobs)}")
        print(f"失败工件数: {len(getattr(self.env, 'failed_jobs', []))}")
        
        print("\n机器状态:")
        for machine in self.env.machines:
            status_str = {
                'idle': '空闲',
                'busy': '忙碌',
                'broken': '故障',
                'maintenance': '维护'
            }.get(machine.status.value, machine.status.value)
            print(f"  机器 {machine.id}: {status_str}")
        
        if self.env.jobs:
            print("\n等待处理的工件:")
            for job in self.env.jobs[:5]:  # 只显示前5个
                # 🔥 修复：显示已完成工序数（替代已移除的 current_operation）
                completed_count = len(job.completed_operations) if job.completed_operations else 0
                print(f"  工件 {job.id}: 已完成工序 {completed_count}/{len(job.operations)}")
        
        print("="*60 + "\n")

