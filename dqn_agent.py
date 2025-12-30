"""
基于DQN的强化学习智能体
用于动态柔性车间调度问题
支持单智能体和层级多智能体架构

DQNAgent 是一个通用的 DQN 实现，可以通过实例化创建不同职能的 Agent：
- Task Selection Agent (任务选择智能体): 负责选择要发布的任务
- Machine Selection Agent (机器选择智能体): 负责为任务选择合适的机器
- Single Agent (单智能体): 传统单智能体模式
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
from typing import List, Tuple, Optional, Dict, Any
import pickle
from abc import ABC, abstractmethod


class BaseAgent(ABC):
    """
    抽象Agent基类
    定义所有Agent必须实现的接口，支持单智能体和多智能体架构
    """
    
    def __init__(self, agent_id: str = "default", agent_type: str = "single"):
        """
        初始化Agent基类
        
        Args:
            agent_id: Agent的唯一标识符
            agent_type: Agent类型 
                - "single": 单智能体模式
                - "task_selector": 任务选择智能体（选择要发布的任务）
                - "machine_selector": 机器选择智能体（选择机器分配任务）
        """
        self.agent_id = agent_id
        self.agent_type = agent_type
    
    @abstractmethod
    def act(self, state: np.ndarray, valid_actions: Optional[List[int]] = None, **kwargs) -> Any:
        """
        选择动作（抽象方法，子类必须实现）
        
        Args:
            state: 当前状态向量
            valid_actions: 有效动作列表
            **kwargs: 其他参数（用于扩展，如任务信息等）
            
        Returns:
            选择的动作
        """
        pass
    
    @abstractmethod
    def remember(self, state: np.ndarray, action: Any, reward: float, 
                 next_state: np.ndarray, done: bool, **kwargs) -> None:
        """
        存储经验（抽象方法，子类必须实现）
        
        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一状态
            done: 是否结束
            **kwargs: 其他信息
        """
        pass
    
    @abstractmethod
    def replay(self) -> Optional[float]:
        """
        经验回放训练（抽象方法，子类必须实现）
        
        Returns:
            损失值（如果有）
        """
        pass
    
    def save(self, filepath: str) -> None:
        """
        保存模型（可选实现）
        
        Args:
            filepath: 保存路径
        """
        pass
    
    def load(self, filepath: str) -> None:
        """
        加载模型（可选实现）
        
        Args:
            filepath: 模型路径
        """
        pass
    
    def get_state_size(self) -> int:
        """获取状态空间大小"""
        return getattr(self, 'state_size', 0)
    
    def get_action_size(self) -> int:
        """获取动作空间大小"""
        return getattr(self, 'action_size', 0)


class DQN(nn.Module):
    """深度Q网络"""
    
    def __init__(self, state_size: int, action_size: int, hidden_size: int = 256):
        super(DQN, self).__init__()
        self.state_size = state_size
        self.action_size = action_size
        
        # 网络结构
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, action_size)
        
        # Dropout层防止过拟合
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        return x
"""
存储智能体与环境交互的经验

随机采样经验以打破数据间的相关性

通过重复利用经验提高数据效率

支持批量训练所需的格式转换
"""
class ReplayBuffer:
    """经验回放缓冲区"""
    
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """添加经验"""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple:
        """随机采样经验"""
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)

        # 将action转换为整数数组（处理None/对象类型）
        processed_actions = []
        for a in action:
            if a is None:
                processed_actions.append(0)
            else:
                processed_actions.append(int(a))

        states = np.stack(state)
        actions = np.array(processed_actions, dtype=np.int64)
        rewards = np.array(reward, dtype=np.float32)
        next_states = np.stack(next_state)
        dones = np.array(done, dtype=bool)

        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        return len(self.buffer)

class DQNAgent(BaseAgent):
    """DQN智能体"""
    
    def __init__(self, 
                 state_size: int,
                 action_size: int,
                 learning_rate: float = 0.001,
                 gamma: float = 0.95,
                 epsilon: float = 1.0,
                 epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.995,
                 memory_size: int = 10000,
                 batch_size: int = 32,
                 target_update: int = 100,
                 agent_id: str = "dqn_agent",
                 agent_type: str = "single"):
        """
        初始化DQN智能体
        
        Args:
            state_size: 状态空间大小
            action_size: 动作空间大小
            learning_rate: 学习率
            gamma: 折扣因子
            epsilon: 探索率
            epsilon_min: 最小探索率
            epsilon_decay: 探索率衰减
            memory_size: 经验回放缓冲区大小
            batch_size: 批处理大小
            target_update: 目标网络更新频率
            agent_id: Agent的唯一标识符
            agent_type: Agent类型 
                - "single": 单智能体模式
                - "task_selector": 任务选择智能体（选择要发布的任务）
                - "machine_selector": 机器选择智能体（选择机器分配任务）
        """
        # 调用父类初始化
        super().__init__(agent_id=agent_id, agent_type=agent_type)
        
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        
        # 设备选择
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            print(f"✓ 使用GPU: {torch.cuda.get_device_name(0)}")
            print(f"  GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        else:
            print(f"使用CPU（未检测到CUDA）")
        
        # 网络初始化
        self.q_network = DQN(state_size, action_size).to(self.device)
        self.target_network = DQN(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # 经验回放
        self.memory = ReplayBuffer(memory_size)
        
        # 训练统计
        self.training_step = 0
        self.losses = []
        
    def act(self, state: np.ndarray, valid_actions: Optional[List[int]] = None, action_mask: Optional[np.ndarray] = None, **kwargs) -> int:
        """
        选择动作（支持 Action Mask）
        
        Args:
            state: 当前状态
            valid_actions: 有效动作列表（对于Machine Agent，这是候选机器ID列表，如 [24, 26, 28]）
            action_mask: Action Mask（可选），形状为 [action_size]，1表示有效，0表示无效
                        如果提供，将确保只从有效动作中选择
            
        Returns:
            选择的动作（对于Machine Agent，返回机器ID）
        """
        if valid_actions is None:
            valid_actions = list(range(self.action_size))
        
        # 如果提供了 action_mask，过滤 valid_actions
        if action_mask is not None:
            valid_actions = [a for a in valid_actions if 0 <= a < len(action_mask) and action_mask[a] == 1]
            if not valid_actions:
                # 如果没有有效动作，返回默认动作
                return 0
        
        if np.random.random() <= self.epsilon:
            # 随机探索：从有效动作中随机选择
            return random.choice(valid_actions)
        else:
            # 贪婪选择（使用 Action Mask）
            return self._greedy_action(state, valid_actions, action_mask)
    
    def _greedy_action(self, state: np.ndarray, valid_actions: List[int], action_mask: Optional[np.ndarray] = None) -> int:
        """
        贪婪动作选择（支持 Action Mask）
        
        Args:
            state: 当前状态
            valid_actions: 有效动作列表（对于Machine Agent，这是候选机器ID列表）
            action_mask: Action Mask（可选），形状为 [action_size]，1表示有效，0表示无效
            
        Returns:
            选择的动作（对于Machine Agent，返回机器ID）
        """
        # 1. 将状态转换为神经网络输入格式
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        # 2. 前向传播计算所有动作的Q值
        q_values = self.q_network(state_tensor)
        # 3. 将Q值转换为numpy数组以便后续处理
        q_values = q_values.cpu().data.numpy()[0]  # [action_size]
        
        # 4. 应用 Action Mask（如果提供）
        if action_mask is not None:
            # 将无效动作的Q值设为负无穷，确保不会被选择
            q_values = q_values.copy()
            q_values[action_mask == 0] = -np.inf
        
        # 5. 从有效动作中选择Q值最高的动作
        # 关键修复：valid_actions 包含的是候选机器ID（如 [24, 26, 28]）
        # Q值索引对应机器ID，需要确保机器ID在动作空间范围内
        valid_q_values = {}
        for action_id in valid_actions:
            # 确保动作ID在动作空间范围内
            if 0 <= action_id < self.action_size:
                # 如果使用 action_mask，确保该动作是有效的
                if action_mask is None or action_mask[action_id] == 1:
                    valid_q_values[action_id] = q_values[action_id]
        
        if valid_q_values:
            # 选择Q值最高的动作ID
            best_action_id = max(valid_q_values, key=valid_q_values.get)
            return best_action_id
        else:
            # 如果所有候选动作都不在动作空间范围内，返回第一个候选动作
            # 这不应该发生，但如果发生了，至少返回一个有效的动作
            if valid_actions:
                return valid_actions[0]
            else:
                return 0  # 默认返回0
    
    def act_batch(self, 
                  states: np.ndarray, 
                  valid_actions_list: Optional[List[List[int]]] = None,
                  action_mask_list: Optional[List[np.ndarray]] = None,
                  **kwargs) -> List[int]:
        """
        批量决策：为多个状态同时选择动作（支持 Action Mask）
        
        Args:
            states: 状态批量（shape: [batch_size, state_size]）
            valid_actions_list: 每个状态的有效动作列表（可选）
            action_mask_list: 每个状态的 Action Mask 列表（可选），每个 mask 形状为 [action_size]
            
        Returns:
            动作列表（每个状态对应一个动作）
        """
        batch_size = states.shape[0]
        
        if valid_actions_list is None:
            valid_actions_list = [list(range(self.action_size))] * batch_size
        
        # 决定是否探索
        explore_mask = np.random.random(batch_size) <= self.epsilon
        
        # 批量计算Q值
        state_tensor = torch.FloatTensor(states).to(self.device)
        q_values_batch = self.q_network(state_tensor)
        q_values_batch = q_values_batch.cpu().data.numpy()  # [batch_size, action_size]
        
        # 应用 Action Mask（如果提供）
        if action_mask_list is not None:
            for i in range(batch_size):
                if action_mask_list[i] is not None:
                    # 将无效动作的Q值设为负无穷
                    q_values_batch[i][action_mask_list[i] == 0] = -np.inf
        
        actions = []
        for i in range(batch_size):
            # 检查有效动作列表是否为空
            if not valid_actions_list[i]:
                # 如果没有有效动作，返回None或默认动作
                actions.append(None)
                continue
                
            candidate_actions = valid_actions_list[i]
            
            # 如果提供了 action_mask，过滤候选动作
            if action_mask_list is not None and action_mask_list[i] is not None:
                candidate_actions = [a for a in candidate_actions 
                                    if 0 <= a < len(action_mask_list[i]) and action_mask_list[i][a] == 1]
                if not candidate_actions:
                    actions.append(None)
                    continue
            
            if explore_mask[i]:
                # 随机探索：从候选动作中随机选择
                selected = random.choice(candidate_actions)
                actions.append(selected)
            else:
                # 贪婪选择：从候选动作中选择Q值最高的
                valid_q_values = {}
                for action_id in candidate_actions:
                    # 确保动作ID在动作空间范围内
                    if 0 <= action_id < self.action_size:
                        valid_q_values[action_id] = q_values_batch[i][action_id]
                
                if valid_q_values:
                    # 选择Q值最高的动作ID
                    best_action_id = max(valid_q_values, key=valid_q_values.get)
                    actions.append(best_action_id)
                else:
                    # 如果所有候选动作都不在动作空间范围内，返回None
                    actions.append(None)
        
        return actions
    
    def remember(self, state: np.ndarray, action: Any, reward: float, 
                 next_state: np.ndarray, done: bool, **kwargs) -> None:
        """存储经验"""
        self.memory.push(state, action, reward, next_state, done)
    
    def replay(self) -> Optional[float]:
        """经验回放训练"""
        if len(self.memory) < self.batch_size:
            return None
        
        # 采样经验
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        # 转换为张量
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # 当前Q值
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # 目标Q值
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # 计算损失
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # 记录损失
        self.losses.append(loss.item())
        self.training_step += 1
        
        # 更新目标网络
        if self.training_step % self.target_update == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # 衰减探索率
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return loss.item()
    
    def save(self, filepath: str):
        """保存模型"""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'losses': self.losses
        }, filepath)
        print(f"模型已保存到: {filepath}")
    
    def load(self, filepath: str):
        """加载模型"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.training_step = checkpoint['training_step']
        self.losses = checkpoint['losses']
        print(f"模型已从 {filepath} 加载")
    
    def get_average_loss(self, window: int = 100) -> float:
        """获取平均损失"""
        if len(self.losses) < window:
            return np.mean(self.losses) if self.losses else 0.0
        return np.mean(self.losses[-window:])

class DQNAgentWithPrioritizedReplay(DQNAgent):
    """带优先经验回放的DQN智能体"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.priorities = deque(maxlen=self.memory.memory.maxlen)
        self.alpha = 0.6  # 优先级指数
        self.beta = 0.4    # 重要性采样指数
        self.beta_increment = 0.001
    
    def remember(self, state, action, reward, next_state, done):
        """存储经验并计算优先级"""
        # 计算TD误差作为优先级
        if len(self.memory) > 0:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_value = self.q_network(state_tensor)[0][action].item()
            
            # 简化的优先级计算
            priority = abs(reward) + 1e-6
        else:
            priority = 1.0
        
        self.memory.push(state, action, reward, next_state, done)
        self.priorities.append(priority)
    
    def _get_priorities(self):
        """获取优先级权重"""
        priorities = np.array(self.priorities)
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        return probabilities
    
    def _get_importance_weights(self, probabilities):
        """获取重要性采样权重"""
        weights = (len(self.memory) * probabilities) ** (-self.beta)
        weights /= weights.max()
        return weights
    
    def replay(self):
        """优先经验回放训练"""
        if len(self.memory) < self.batch_size:
            return
        
        # 根据优先级采样
        probabilities = self._get_priorities()
        indices = np.random.choice(len(self.memory), self.batch_size, p=probabilities)
        
        # 获取经验
        batch = [self.memory.buffer[i] for i in indices]
        states, actions, rewards, next_states, dones = map(np.stack, zip(*batch))
        
        # 转换为张量
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # 重要性采样权重
        importance_weights = self._get_importance_weights(probabilities[indices])
        importance_weights = torch.FloatTensor(importance_weights).to(self.device)
        
        # 当前Q值
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # 目标Q值
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # 计算加权损失
        td_errors = current_q_values.squeeze() - target_q_values
        loss = (importance_weights * td_errors ** 2).mean()
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # 更新优先级
        for i, idx in enumerate(indices):
            self.priorities[idx] = abs(td_errors[i].item()) + 1e-6
        
        # 记录损失
        self.losses.append(loss.item())
        self.training_step += 1
        
        # 更新目标网络
        if self.training_step % self.target_update == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # 衰减探索率
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        # 更新beta
        self.beta = min(1.0, self.beta + self.beta_increment)