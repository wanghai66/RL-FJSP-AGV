"""
可视化和性能评估模块
提供车间调度的实时可视化和性能分析
"""

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import pandas as pd
import seaborn as sns
from typing import List, Dict, Tuple, Optional
import time
from collections import defaultdict
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.offline as pyo
from flexible_shop_environment import MachineStatus, JobStatus
# # 设置中文字体
# plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
# plt.rcParams['axes.unicode_minus'] = False
from matplotlib.pylab import mpl
mpl.rcParams['font.sans-serif'] = ['SimHei']  # 添加这条可以让图形显示中文
mpl.rcParams['axes.unicode_minus'] = False  # 修复负号显示问题，使用ASCII减号而不是Unicode减号

class PerformanceAnalyzer:
    """性能分析器"""
    
    def __init__(self):
        """初始化性能分析器"""
        self.metrics_history = defaultdict(list)
        self.episode_data = []
        self.comparison_data = {}
        
    def record_metrics(self, metrics: Dict[str, float], episode: int = None):
        """记录性能指标"""
        timestamp = time.time()
        
        for metric_name, value in metrics.items():
            self.metrics_history[metric_name].append({
                'value': value,
                'timestamp': timestamp,
                'episode': episode
            })
    
    def calculate_performance_summary(self) -> Dict[str, float]:
        """计算性能摘要"""
        summary = {}
        
        for metric_name, history in self.metrics_history.items():
            if history:
                values = [record['value'] for record in history]
                summary[f'{metric_name}_mean'] = np.mean(values)
                summary[f'{metric_name}_std'] = np.std(values)
                summary[f'{metric_name}_min'] = np.min(values)
                summary[f'{metric_name}_max'] = np.max(values)
                summary[f'{metric_name}_latest'] = values[-1]
        
        return summary
    
    def compare_strategies(self, strategy_results: Dict[str, List[Dict]]):
        """比较不同策略的性能"""
        self.comparison_data = strategy_results
        
        # 计算每个策略的平均性能
        strategy_means = {}
        for strategy, results in strategy_results.items():
            strategy_means[strategy] = {}
            for metric in ['makespan', 'tardiness', 'utilization', 'throughput']:
                if metric in results[0]:
                    values = [result[metric] for result in results]
                    strategy_means[strategy][metric] = np.mean(values)
        
        return strategy_means
    
    def generate_performance_report(self) -> str:
        """生成性能报告"""
        summary = self.calculate_performance_summary()
        
        report = "=== 性能分析报告 ===\n\n"
        
        # 基本指标
        if 'makespan' in summary:
            report += f"平均完工时间: {summary['makespan_mean']:.2f} ± {summary['makespan_std']:.2f}\n"
        
        if 'tardiness' in summary:
            report += f"平均延迟时间: {summary['tardiness_mean']:.2f} ± {summary['tardiness_std']:.2f}\n"
        
        if 'utilization' in summary:
            report += f"平均机器利用率: {summary['utilization_mean']:.2f} ± {summary['utilization_std']:.2f}\n"
        
        if 'throughput' in summary:
            report += f"平均吞吐量: {summary['throughput_mean']:.2f} ± {summary['throughput_std']:.2f}\n"
        
        # 学习进度
        if 'reward' in summary:
            report += f"\n平均奖励: {summary['reward_mean']:.2f} ± {summary['reward_std']:.2f}\n"
            report += f"最新奖励: {summary['reward_latest']:.2f}\n"
        
        return report

class RealTimeVisualizer:
    """实时可视化器"""
    
    def __init__(self, environment):
        """
        初始化实时可视化器
        
        Args:
            environment: 车间环境实例
        """
        self.env = environment
        # 启用交互模式，避免阻塞
        plt.ion()
        self.fig, self.axes = plt.subplots(2, 2, figsize=(15, 10))
        self.fig.suptitle('动态柔性车间调度实时监控', fontsize=16)
        
        # 初始化子图
        self.setup_subplots()
        try:
            self.fig.set_layout_engine('tight')
        except AttributeError:
            self.fig.tight_layout()

        # 数据存储
        self.time_data = []
        self.makespan_data = []
        self.utilization_data = []
        self.reward_data = []
        
    def setup_subplots(self):
        """设置子图"""
        # 机器状态图
        self.axes[0, 0].set_title('机器状态')
        self.axes[0, 0].set_xlabel('机器ID')
        self.axes[0, 0].set_ylabel('状态')
        
        # 工件进度图
        self.axes[0, 1].set_title('工件进度')
        self.axes[0, 1].set_xlabel('工件ID')
        self.axes[0, 1].set_ylabel('完成进度 (%)')
        
        # 性能指标图
        self.axes[1, 0].set_title('性能指标')
        self.axes[1, 0].set_xlabel('时间')
        self.axes[1, 0].set_ylabel('指标值')
        
        # 奖励曲线图
        self.axes[1, 1].set_title('学习曲线')
        self.axes[1, 1].set_xlabel('时间步')
        self.axes[1, 1].set_ylabel('累积奖励')
        
    def update_visualization(self, step: int, total_reward: float):
        """更新可视化"""
        # 清除旧图
        for ax in self.axes.flat:
            ax.clear()
        
        self.setup_subplots()
        
        # 更新数据
        self.time_data.append(step)
        self.makespan_data.append(self.env.makespan)
        self.utilization_data.append(np.mean(self.env.machine_utilization))
        self.reward_data.append(total_reward)
        
        # 绘制机器状态
        self._plot_machine_status()
        
        # 绘制工件进度
        self._plot_job_progress()
        
        # 绘制性能指标
        self._plot_performance_metrics()
        
        # 绘制学习曲线
        self._plot_learning_curve()
        
        # 使用非阻塞方式更新可视化
        try:
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            # 使用很短的暂停时间，避免阻塞
            plt.pause(0.001)
        except Exception:
            # 如果窗口被关闭或出现错误，继续运行
            pass
    
    def save(self, filepath: str = 'Realtime_snapshot.png'):
        """保存当前可视化快照到文件"""
        try:
            self.fig.savefig(filepath, dpi=200, bbox_inches='tight')
            print(f"可视化快照已保存: {filepath}")
        except Exception as e:
            print(f"保存可视化快照失败: {e}")
    
    def _plot_machine_status(self):
        """绘制机器状态"""
        machine_ids = list(range(len(self.env.machines)))
        status_values = []
        status_colors = []
        
        status_map = {
            MachineStatus.IDLE: (0, '空闲'),
            MachineStatus.BUSY: (1, '忙碌'),
            MachineStatus.BROKEN: (2, '故障'),
            MachineStatus.MAINTENANCE: (3, '维护')
        }
        
        for machine in self.env.machines:
            value, label = status_map[machine.status]
            status_values.append(value)
            status_colors.append(['green', 'blue', 'red', 'orange'][value])
        
        bars = self.axes[0, 0].bar(machine_ids, status_values, color=status_colors)
        self.axes[0, 0].set_ylim(-0.5, 3.5)
        self.axes[0, 0].set_yticks([0, 1, 2, 3])
        self.axes[0, 0].set_yticklabels(['空闲', '忙碌', '故障', '维护'])
        
        # 添加数值标签
        for bar, value in zip(bars, status_values):
            height = bar.get_height()
            self.axes[0, 0].text(bar.get_x() + bar.get_width()/2., height + 0.1,
                               f'{height}', ha='center', va='bottom')
    
    def _plot_job_progress(self):
        """绘制工件进度（包括等待、处理和已完成的工件）"""
        # 获取所有工件：等待中的、处理中的和已完成的
        all_jobs = list(self.env.jobs) + list(self.env.completed_jobs) + list(self.env.failed_jobs)
        
        if not all_jobs:
            self.axes[0, 1].text(0.5, 0.5, '无工件', ha='center', va='center', transform=self.axes[0, 1].transAxes)
            return
        
        # 按ID排序并显示所有工件（最多20个）
        all_jobs.sort(key=lambda j: j.id)
        display_jobs = all_jobs[:20]
        
        job_ids = [job.id for job in display_jobs]
        progress_values = []
        
        for job in display_jobs:
            if len(job.operations) > 0:
                # 修复：优先检查工序完成情况，确保已完成的工件显示100%
                completed_count = len(job.completed_operations) if job.completed_operations else 0
                # 如果所有工序都已完成（无论状态如何），进度应该是100%
                if completed_count >= len(job.operations):
                    progress = 100.0
                # 对于已标记为完成的工件，进度应该是100%
                elif job.status == JobStatus.COMPLETED:
                    progress = 100.0
                else:
                    # 修复：使用已完成的工序数，而不是current_operation
                    # current_operation是当前正在处理的工序索引，会被重置为0
                    # completed_operations是已完成的工序集合，更准确地反映进度
                    progress = (completed_count / len(job.operations)) * 100
            else:
                progress = 0
            progress_values.append(progress)
        
        bars = self.axes[0, 1].bar(job_ids, progress_values, color='skyblue', alpha=0.7)
        self.axes[0, 1].set_ylim(0, 100)
        
        # 添加进度标签
        for bar, progress in zip(bars, progress_values):
            height = bar.get_height()
            self.axes[0, 1].text(bar.get_x() + bar.get_width()/2., height + 1,
                               f'{progress:.1f}%', ha='center', va='bottom', fontsize=8)
    
    def _plot_performance_metrics(self):
        """绘制性能指标"""
        if len(self.time_data) < 2:
            return
        
        # 标准化数据用于显示
        time_norm = np.array(self.time_data)
        # 修复除零警告：检查最大值是否大于0
        makespan_array = np.array(self.makespan_data)
        max_makespan = np.max(makespan_array) if len(makespan_array) > 0 else 1.0
        if max_makespan > 0:
            makespan_norm = makespan_array / max_makespan
        else:
            makespan_norm = makespan_array  # 如果全为0，不进行标准化
        util_norm = np.array(self.utilization_data)
        
        self.axes[1, 0].plot(time_norm, makespan_norm, label='完工时间', color='red', alpha=0.7)
        self.axes[1, 0].plot(time_norm, util_norm, label='机器利用率', color='blue', alpha=0.7)
        self.axes[1, 0].legend()
        self.axes[1, 0].grid(True, alpha=0.3)
    
    def _plot_learning_curve(self):
        """绘制学习曲线"""
        if len(self.time_data) < 2:
            return
        
        self.axes[1, 1].plot(self.time_data, self.reward_data, color='green', linewidth=2)
        self.axes[1, 1].grid(True, alpha=0.3)
        
        # 添加趋势线
        if len(self.reward_data) > 10:
            z = np.polyfit(self.time_data, self.reward_data, 1)
            p = np.poly1d(z)
            self.axes[1, 1].plot(self.time_data, p(self.time_data), "r--", alpha=0.8, label='趋势')
            self.axes[1, 1].legend()

class GanttChartVisualizer:
    """甘特图可视化器"""
    
    def __init__(self):
        """初始化甘特图可视化器"""
        self.job_data = []
        self.machine_data = []
        
    def create_gantt_chart(self, schedule_data: List[Dict]) -> go.Figure:
        """创建甘特图"""
        fig = go.Figure()
        
        if not schedule_data:
            fig.add_annotation(
                text="暂无调度数据",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=16)
            )
            fig.update_layout(title='车间调度甘特图（无数据）', height=600)
            return fig
        
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8']
        
        # 按工件ID分组，确保同一工件使用相同颜色（排除故障，故障用红色）
        job_colors = {}
        for task in schedule_data:
            job_id = task['job_id']
            if job_id >= 0 and job_id not in job_colors:  # -1是故障标记，不分配颜色
                job_colors[job_id] = colors[len(job_colors) % len(colors)]
        
        # 对schedule_data进行排序，使图例按顺序显示
        # 排序规则：1. 按类型（AGV运输 -> 加工工序 -> 故障 -> 维护）
        #          2. 在每种类型内，按ID排序
        def get_sort_key(task):
            is_transport = task.get('is_transport', False)
            is_failure = task.get('is_failure', False)
            is_maintenance = task.get('is_maintenance', False)
            job_id = task.get('job_id', 0)
            machine_id = task.get('machine_id', 0)
            agv_id = task.get('agv_id', -1)
            op_index = task.get('op_index', 0)
            
            # 类型优先级：AGV运输(0) -> 加工工序(1) -> 故障(2) -> 维护(3)
            if is_transport:
                type_priority = 0
                # AGV运输按：AGV ID -> 工件ID -> 起始位置 -> 目标位置排序
                source_location = task.get('source_location', -1)
                return (type_priority, agv_id if agv_id >= 0 else 999, job_id, source_location, machine_id)
            elif is_failure:
                type_priority = 2
                # 故障按机器ID排序
                return (type_priority, machine_id)
            elif is_maintenance:
                type_priority = 3
                # 维护按机器ID排序
                return (type_priority, machine_id)
            else:
                type_priority = 1
                # 加工工序按：工件ID -> 工序索引 -> 机器ID排序
                return (type_priority, job_id, op_index, machine_id)
        
        # 对schedule_data进行排序
        sorted_schedule_data = sorted(schedule_data, key=get_sort_key)
        
        for i, task in enumerate(sorted_schedule_data):
            job_id = task['job_id']
            
            # 获取工序类型（如 "OP0-0"），优先使用 op_type
            op_type = task.get('op_type', f"工序{task.get('op_index', 0)}")
            op_index = task.get('op_index', 0)
            machine_id = task['machine_id']
            machine_capabilities = task.get('machine_capabilities', [])
            machine_cap_str = ', '.join(machine_capabilities) if machine_capabilities else '未知'
            
            # 检查是否是机器故障、维护或运输任务
            is_failure = task.get('is_failure', False)
            is_maintenance = task.get('is_maintenance', False)
            is_transport = task.get('is_transport', False)
            
            if is_transport:
                # AGV运输任务使用特殊的颜色和样式
                transport_duration = task['end'] - task['start']
                source_location = task.get('source_location', -1)
                agv_id = task.get('agv_id', -1)
                source_str = f"机器{source_location}" if source_location >= 0 else "仓库"
                target_str = f"机器{machine_id}"
                
                # 图例格式：AGV_job_id_起始位置_到达位置
                # 起始位置：机器ID或"仓库"
                source_label = f"M{source_location}" if source_location >= 0 else "仓库"
                target_label = f"M{machine_id}"
                
                # 如果AGV ID有效，包含AGV信息；否则只显示运输信息
                if agv_id >= 0:
                    legend_name = f"AGV{agv_id}_工件{job_id}_{source_label}→{target_label}"
                else:
                    legend_name = f"AGV_工件{job_id}_{source_label}→{target_label}"
                
                fig.add_trace(go.Bar(
                    x=[transport_duration],
                    y=[machine_id],
                    base=[task['start']],
                    orientation='h',
                    name=legend_name,
                    marker=dict(
                        color='#9B59B6',  # 紫色，表示运输任务
                        pattern=dict(shape='.', fillmode='overlay'),
                        line=dict(color='purple', width=1),
                        opacity=0.7
                    ),
                    showlegend=True,
                    hovertemplate=f"工件ID: {job_id}<br>" +
                                 f"工序索引: {op_index}<br>" +
                                 f"类型: AGV运输<br>" +
                                 f"起始位置: {source_str}<br>" +
                                 f"目标机器: {machine_id}<br>" +
                                 f"AGV ID: {agv_id}<br>" +
                                 f"开始时间: {task['start']:.2f}<br>" +
                                 f"结束时间: {task['end']:.2f}<br>" +
                                 f"运输时长: {transport_duration:.2f}<br>" +
                                 f"<extra></extra>"
                ))
            elif is_failure:
                # 机器故障使用红色条纹样式
                # 使用 end - start 作为条形长度，确保显示正确的故障持续时间
                failure_duration = task['end'] - task['start']
                fig.add_trace(go.Bar(
                    x=[failure_duration],  # 使用实际计算的持续时间（end - start）
                    y=[machine_id],
                    base=[task['start']],
                    orientation='h',
                    name=f"机器{machine_id}-故障",
                    marker=dict(
                        color='red',
                        pattern=dict(shape='/', fillmode='overlay'),
                        line=dict(color='darkred', width=2),
                        opacity=0.7
                    ),
                    showlegend=True,
                    hovertemplate=f"机器ID: {machine_id}<br>" +
                                 f"类型: 故障<br>" +
                                 f"开始时间: {task['start']:.2f}<br>" +
                                 f"结束时间: {task['end']:.2f}<br>" +
                                 f"故障时长: {failure_duration:.2f}<br>" +
                                 f"<extra></extra>"
                ))
            elif is_maintenance:
                maintenance_duration = task['end'] - task['start']
                fig.add_trace(go.Bar(
                    x=[maintenance_duration],
                    y=[machine_id],
                    base=[task['start']],
                    orientation='h',
                    name=f"机器{machine_id}-维护",
                    marker=dict(
                        color='orange',
                        pattern=dict(shape='\\', fillmode='overlay'),
                        line=dict(color='darkorange', width=2),
                        opacity=0.7
                    ),
                    showlegend=True,
                    hovertemplate=f"机器ID: {machine_id}<br>" +
                                 f"类型: 维护<br>" +
                                 f"开始时间: {task['start']:.2f}<br>" +
                                 f"结束时间: {task['end']:.2f}<br>" +
                                 f"维护时长: {maintenance_duration:.2f}<br>" +
                                 f"<extra></extra>"
                ))
            else:
                # 正常工序任务
                # 显示中断和恢复信息（先计算，再使用）
                interrupted_info = ""
                if task.get('interrupted', False):
                    if task.get('resumed', False):
                        interrupted_info = "<br>状态: 中断后已恢复"
                    else:
                        interrupted_info = "<br>状态: 中断"
                
                # 获取纯加工时间（不包括等待、故障等延迟）
                # 优先使用processing_time，如果没有则使用actual_duration，最后才使用end-start
                pure_processing_time = task.get('processing_time', 0.0)
                if pure_processing_time <= 0:
                    pure_processing_time = task.get('actual_duration', 0.0)
                if pure_processing_time <= 0:
                    # 如果都没有，回退到end-start（但这不是纯加工时间）
                    pure_processing_time = task['end'] - task['start']
                
                # 获取总时间跨度（包括所有延迟）
                total_duration = task.get('total_duration', 0.0)
                if total_duration <= 0:
                    total_duration = task['end'] - task['start']
                
                # 获取配置时长
                original_duration = task.get('original_duration', 0.0)
                
                # 使用条形图显示，支持并行任务可视化
                # 条形长度 = 纯加工时间（只显示机器实际加工的时间，不包括等待、故障等延迟）
                # 条形起始位置 = 开始时间（但条形长度只显示纯加工时间）
                fig.add_trace(go.Bar(
                    x=[pure_processing_time],  # 条形长度：使用纯加工时间（只显示机器实际加工的时间）
                    y=[machine_id],
                    base=[task['start']],  # 条形起始位置（开始加工的时间）
                    orientation='h',
                    name=f"工件{job_id}-{op_type}",
                    marker=dict(color=job_colors.get(job_id, '#808080'), line=dict(color='black', width=1)),
                    showlegend=True,
                    hovertemplate=f"工件ID: {job_id}<br>" +
                                 f"工序类型: {op_type}<br>" +
                                 f"工序索引: {op_index}<br>" +
                                 f"机器ID: {machine_id}<br>" +
                                 f"机器能力: {machine_cap_str}<br>" +
                                 f"开始时间: {task['start']:.2f}<br>" +
                                 f"结束时间: {task['end']:.2f}<br>" +
                                 f"配置时长: {original_duration:.2f}<br>" +
                                 f"纯加工时间: {pure_processing_time:.2f}<br>" +
                                 f"总时间跨度: {total_duration:.2f}<br>" +
                                 f"{interrupted_info}" +
                                 f"<extra></extra>"
                ))
        
        # 设置y轴为机器ID，并支持并行显示
        fig.update_layout(
            title='车间调度甘特图',
            xaxis_title='时间',
            yaxis_title='机器ID',
            yaxis=dict(
                tickmode='linear',
                dtick=1,
                range=[-0.5, max([t['machine_id'] for t in schedule_data], default=0) + 0.5]
            ),
            height=600,
            showlegend=True,
            hovermode='closest',
            barmode='overlay'  # 允许条形重叠，显示并行任务
        )
        
        return fig
    
    def generate_gantt_from_environment(self, environment, output_file: str = 'gantt_chart.html'):
        """
        从环境对象生成并保存甘特图
        
        Args:
            environment: FlexibleShopEnvironment 实例
            output_file: 输出文件路径（HTML格式）
        """
        if not hasattr(environment, 'schedule_log'):
            print("错误：环境对象没有调度日志，无法生成甘特图")
            return False
        
        schedule_data = environment.get_schedule_data()
        if not schedule_data:
            print("警告：调度日志为空，无法生成甘特图")
            return False
        
        fig = self.create_gantt_chart(schedule_data)
        fig.write_html(output_file, include_plotlyjs='cdn')
        print(f"甘特图已保存到: {output_file}")
        return True
    
    def create_machine_utilization_chart(self, utilization_data: Dict[int, List[float]]) -> go.Figure:
        """创建机器利用率图表"""
        fig = go.Figure()
        
        for machine_id, utilization in utilization_data.items():
            fig.add_trace(go.Scatter(
                y=utilization,
                mode='lines+markers',
                name=f'机器 {machine_id}',
                line=dict(width=2)
            ))
        
        fig.update_layout(
            title='机器利用率变化',
            xaxis_title='时间步',
            yaxis_title='利用率 (%)',
            height=400
        )
        
        return fig

class InteractiveDashboard:
    """交互式仪表板"""
    
    def __init__(self, environment):
        """
        初始化交互式仪表板
        
        Args:
            environment: 车间环境实例
        """
        self.env = environment
        self.gantt_viz = GanttChartVisualizer()
        self.performance_analyzer = PerformanceAnalyzer()
        
    def create_dashboard(self, performance_data: Dict) -> go.Figure:
        """创建综合仪表板"""
        # 创建子图
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('机器状态', '工件进度', '性能指标', '学习曲线'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "scatter"}, {"type": "scatter"}]]
        )
        
        # 机器状态
        machine_ids = list(range(len(self.env.machines)))
        status_values = []
        for machine in self.env.machines:
            status_map = {
                self.env.MachineStatus.IDLE: 0,
                self.env.MachineStatus.BUSY: 1,
                self.env.MachineStatus.BROKEN: 2,
                self.env.MachineStatus.MAINTENANCE: 3
            }
            status_values.append(status_map[machine.status])
        
        fig.add_trace(
            go.Bar(x=machine_ids, y=status_values, name='机器状态'),
            row=1, col=1
        )
        
        # 工件进度
        if self.env.jobs:
            job_ids = [job.id for job in self.env.jobs[:10]]
            progress_values = []
            for job in self.env.jobs[:10]:
                if len(job.operations) > 0:
                    # 修复：使用已完成的工序数，而不是current_operation
                    completed_count = len(job.completed_operations) if job.completed_operations else 0
                    progress = (completed_count / len(job.operations)) * 100
                else:
                    progress = 0
                progress_values.append(progress)
            
            fig.add_trace(
                go.Bar(x=job_ids, y=progress_values, name='工件进度'),
                row=1, col=2
            )
        
        # 性能指标
        if 'makespan_history' in performance_data:
            fig.add_trace(
                go.Scatter(y=performance_data['makespan_history'], 
                          mode='lines', name='完工时间'),
                row=2, col=1
            )
        
        if 'utilization_history' in performance_data:
            fig.add_trace(
                go.Scatter(y=performance_data['utilization_history'], 
                          mode='lines', name='机器利用率'),
                row=2, col=1
            )
        
        # 学习曲线
        if 'reward_history' in performance_data:
            fig.add_trace(
                go.Scatter(y=performance_data['reward_history'], 
                          mode='lines', name='累积奖励'),
                row=2, col=2
            )
        
        fig.update_layout(
            title='动态柔性车间调度监控仪表板',
            height=800,
            showlegend=True
        )
        
        return fig
    
    def save_dashboard_html(self, fig: go.Figure, filename: str = 'dashboard.html'):
        """保存仪表板为HTML文件"""
        pyo.plot(fig, filename=filename, auto_open=False)
        print(f"仪表板已保存为: {filename}")

class PerformanceComparison:
    """性能比较器"""
    
    def __init__(self):
        """初始化性能比较器"""
        self.strategy_results = {}
        
    def add_strategy_result(self, strategy_name: str, results: List[Dict]):
        """添加策略结果"""
        self.strategy_results[strategy_name] = results
    
    def create_comparison_chart(self) -> go.Figure:
        """创建比较图表"""
        if not self.strategy_results:
            return go.Figure()
        
        # 计算每个策略的平均性能
        strategies = list(self.strategy_results.keys())
        metrics = ['makespan', 'tardiness', 'utilization', 'throughput']
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('完工时间', '延迟时间', '机器利用率', '吞吐量'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}]]
                   )
        
        for i, metric in enumerate(metrics):
            row = i // 2 + 1
            col = i % 2 + 1
            
            metric_values = []
            for strategy in strategies:
                results = self.strategy_results[strategy]
                if results and metric in results[0]:
                    values = [result[metric] for result in results]
                    metric_values.append(np.mean(values))
                else:
                    metric_values.append(0)
            
            fig.add_trace(
                go.Bar(x=strategies, y=metric_values, name=metric),
                row=row, col=col
            )
        
        fig.update_layout(
            title='调度策略性能比较',
            height=600,
            showlegend=False
        )
        
        return fig
    
    def generate_comparison_report(self) -> str:
        """生成比较报告"""
        if not self.strategy_results:
            return "没有可比较的策略结果"
        
        report = "=== 调度策略性能比较报告 ===\n\n"
        
        for strategy, results in self.strategy_results.items():
            if not results:
                continue
            
            report += f"策略: {strategy}\n"
            report += f"运行次数: {len(results)}\n"
            
            # 计算各项指标的平均值
            metrics = ['makespan', 'tardiness', 'utilization', 'throughput']
            for metric in metrics:
                if results and metric in results[0]:
                    values = [result[metric] for result in results]
                    report += f"{metric}: {np.mean(values):.2f} ± {np.std(values):.2f}\n"
            
            report += "\n"
        
        return report