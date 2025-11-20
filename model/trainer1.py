# coding=UTF-8
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging
import sys
from tqdm import tqdm
import json
import os
import codecs
from collections import defaultdict
import gc
import resource
import time

from src.model.agent import Agent  # PyTorch版本
from src.options import read_options
from src.model.environment import env
from src.model.baseline import ReactiveBaseline
from src.model.nell_eval import nell_eval
from scipy.special import logsumexp as lse

logger = logging.getLogger()
logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)


class Trainer(object):
    def __init__(self, params):
        # 保存所有参数
        for key, val in params.items():
            setattr(self, key, val)
        
        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f'Using device: {self.device}')
        
        # 创建模型
        self.agent = Agent(params).to(self.device)
        
        # 创建环境
        self.train_environment = env(params, 'train')
        self.dev_test_environment = env(params, 'dev')
        self.test_test_environment = env(params, 'test')
        self.test_environment = self.dev_test_environment
        
        self.rev_relation_vocab = self.train_environment.grapher.rev_relation_vocab
        self.rev_entity_vocab = self.train_environment.grapher.rev_entity_vocab
        self.rev_time_vocab = self.train_environment.grapher.rev_time_vocab
        
        self.max_hits_at_10 = 0
        self.ePAD = params['entity_vocab']['PAD']
        self.rPAD = params['relation_vocab']['PAD']
        
        # Baseline
        self.baseline = ReactiveBaseline(l=self.Lambda)
        logger.info(f"PAD_ID: {self.ePAD}")
        logger.info(f"Total entities: {len(self.rev_entity_vocab)}")
        # # Optimizer
        # self.optimizer = optim.Adam(
        #     self.agent.parameters(), 
        #     lr=self.learning_rate,
        #     weight_decay=self.l2_reg_const
        # )
        # # ===== 🔥 优化器改进：为时间编码器设置更高的学习率 =====
        # print("\n" + "="*70)
        # print("🔧 配置优化器（差异化学习率）")
        # print("="*70)

        # time_encoder_params = []
        # other_params = []

        # # 分离时间编码器和其他参数
        # for name, param in self.agent.named_parameters():
        #     if 'time_diff_encoder' in name:
        #         time_encoder_params.append(param)
        #         logger.info(f"  🔥 时间编码器参数: {name} (shape: {param.shape})")
        #     else:
        #         other_params.append(param)

        # # 统计参数数量
        # num_time_params = sum(p.numel() for p in time_encoder_params)
        # num_other_params = sum(p.numel() for p in other_params)
        # total_params = num_time_params + num_other_params

        # logger.info(f"\n  📊 参数统计:")
        # logger.info(f"     时间编码器参数: {num_time_params:,} ({num_time_params/total_params*100:.1f}%)")
        # logger.info(f"     其他参数: {num_other_params:,} ({num_other_params/total_params*100:.1f}%)")
        # logger.info(f"     总参数: {total_params:,}")

        # # 创建优化器（差异化学习率）
        # time_lr_multiplier = 2.0  # 时间编码器学习率倍数

        # self.optimizer = optim.Adam([
        #     {
        #         'params': other_params, 
        #         'lr': self.learning_rate,
        #         'weight_decay': self.l2_reg_const
        #     },
        #     {
        #         'params': time_encoder_params, 
        #         'lr': self.learning_rate * time_lr_multiplier,
        #         'weight_decay': self.l2_reg_const * 0.1
        #     }
        # ])

        # logger.info(f"\n  ✅ 优化器配置完成:")
        # logger.info(f"     基础学习率: {self.learning_rate:.6f}")
        # logger.info(f"     时间编码器学习率: {self.learning_rate * time_lr_multiplier:.6f} ({time_lr_multiplier}x)")
        # logger.info(f"     权重衰减: {self.l2_reg_const}")
        # print("="*70 + "\n")        
        print("\n" + "="*70)
        print("🔧 配置优化器（差异化学习率）")
        print("="*70)

        time_encoder_params = []
        entity_encoder_params = []  # <--- 新增
        other_params = []

        # 分离时间编码器、实体嵌入和其他参数
        for name, param in self.agent.named_parameters():
            if 'time_diff_encoder' in name:
                time_encoder_params.append(param)
                logger.info(f"  🔥 时间编码器参数: {name} (shape: {param.shape})")
            elif 'entity_lookup_table' in name:  # <--- 新增 (注意是 elif)
                entity_encoder_params.append(param)
                logger.info(f"  💡 实体嵌入参数: {name} (shape: {param.shape})")
            else:
                other_params.append(param)

        # 统计参数数量
        num_time_params = sum(p.numel() for p in time_encoder_params)
        num_entity_params = sum(p.numel() for p in entity_encoder_params) # <--- 新增
        num_other_params = sum(p.numel() for p in other_params)
        total_params = num_time_params + num_entity_params + num_other_params # <--- 修改

        logger.info(f"\n  📊 参数统计:")
        logger.info(f"    时间编码器参数: {num_time_params:,} ({num_time_params/total_params*100:.1f}%)")
        logger.info(f"    实体嵌入参数: {num_entity_params:,} ({num_entity_params/total_params*100:.1f}%)") # <--- 新增
        logger.info(f"    其他参数: {num_other_params:,} ({num_other_params/total_params*100:.1f}%)") # <--- 修改
        logger.info(f"    总参数: {total_params:,}")

        # 创建优化器（差异化学习率）
        time_lr_multiplier = 2.0  # (保持您 log3 的设置)
        entity_lr_multiplier = 3.0 # <--- 新增 (推荐从 2.0 或 3.0 开始尝试)

        self.optimizer = optim.Adam([
            {
                'params': other_params, 
                'lr': self.learning_rate,
                'weight_decay': self.l2_reg_const
            },
            { # <--- 新增 (实体嵌入的参数组)
                'params': entity_encoder_params, 
                'lr': self.learning_rate * entity_lr_multiplier,
                'weight_decay': self.l2_reg_const # 实体嵌入也需要常规的L2正则化
            },
            {
                'params': time_encoder_params, 
                'lr': self.learning_rate * time_lr_multiplier,
                'weight_decay': self.l2_reg_const * 0.1
            }
        ])

        logger.info(f"\n  ✅ 优化器配置完成:")
        logger.info(f"    基础学习率: {self.learning_rate:.6f}")
        logger.info(f"    实体嵌入学习率: {self.learning_rate * entity_lr_multiplier:.6f} ({entity_lr_multiplier}x)") # <--- 新增
        logger.info(f"    时间编码器学习率: {self.learning_rate * time_lr_multiplier:.6f} ({time_lr_multiplier}x)")
        logger.info(f"    权重衰减: {self.l2_reg_const}")
        print("="*70 + "\n")
        # Counters
        self.batch_counter = 0
        self.global_step = 0
        
        # Path logger
        self.path_logger_file_ = None
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
    
    def get_decaying_beta(self):
        """Exponential decay of beta"""
        return self.beta * (0.95 ** (self.global_step / 200))
    
    def calc_reinforce_loss(self, per_example_loss, per_example_logits, cum_discounted_reward):
        """
        Calculate REINFORCE loss with baseline
        
        Args:
            per_example_loss: list of [batch_size] tensors
            per_example_logits: list of [batch_size, max_actions] tensors
            cum_discounted_reward: [batch_size, path_length] tensor
        """
        # Stack losses: [batch_size, path_length]
        loss = torch.stack(per_example_loss, dim=1)
        
        # Get baseline
        baseline_value = self.baseline.get_baseline_value()
        
        # Calculate advantage
        final_reward = cum_discounted_reward - baseline_value
        
        # Normalize reward per batch
        reward_mean = final_reward.mean()
        reward_std = final_reward.std() + 1e-6
        final_reward = (final_reward - reward_mean) / reward_std
        
        # Apply advantage to loss
        loss = loss * final_reward
        
        # Calculate entropy regularization
        entropy_loss = self.entropy_reg_loss(per_example_logits)
        
        # Total loss
        decaying_beta = self.get_decaying_beta()
        total_loss = loss.mean() - decaying_beta * entropy_loss
        
        return total_loss
    def check_time_embedding_gradient(self):
        """
        检查时间编码层的梯度（支持新旧两种架构）
        """
        logger.info("="*70)
        logger.info(f"Batch {self.batch_counter} - 时间编码梯度分析")
        logger.info("="*70)
        
        # ===== 🔥 适配新架构：time_diff_encoder =====
        if hasattr(self.agent, 'time_diff_encoder'):
            logger.info("  ✅ 使用相对时间编码器 (time_diff_encoder)")
            self._check_time_diff_encoder_gradients()
        
        # 兼容旧架构：time_lookup_table
        elif hasattr(self.agent, 'time_lookup_table'):
            logger.info("  ✅ 使用时间查找表 (time_lookup_table)")
            self._check_time_lookup_table_gradients()
        
        else:
            logger.error("  ❌ Agent 没有任何时间编码层！")
        
        logger.info("="*70 + "\n")

    def _check_time_diff_encoder_gradients(self):
        """检查 time_diff_encoder (MLP) 的梯度"""
        has_any_grad = False
        
        for idx, layer in enumerate(self.agent.time_diff_encoder):
            if isinstance(layer, nn.Linear):
                if layer.weight.grad is not None:
                    has_any_grad = True
                    
                    grad = layer.weight.grad
                    grad_norm = grad.norm().item()
                    grad_mean = grad.mean().item()
                    grad_std = grad.std().item()
                    grad_max = grad.abs().max().item()
                    
                    num_nonzero = (grad.abs() > 1e-8).sum().item()
                    total_params = grad.numel()
                    nonzero_ratio = num_nonzero / total_params * 100
                    
                    logger.info(f"\n  📊 time_diff_encoder[{idx}] (Linear层):")
                    logger.info(f"     权重形状: {layer.weight.shape}")
                    logger.info(f"     梯度范数: {grad_norm:.6f}")
                    logger.info(f"     梯度均值: {grad_mean:.9f}")
                    logger.info(f"     梯度标准差: {grad_std:.6f}")
                    logger.info(f"     梯度最大值: {grad_max:.6f}")
                    logger.info(f"     非零梯度比例: {nonzero_ratio:.2f}%")
                    
                    # 健康度检查
                    if grad_norm < 1e-6:
                        logger.warning("     ⚠️  梯度接近零！")
                    elif grad_norm > 100:
                        logger.warning("     ⚠️  梯度过大！")
                    else:
                        logger.info("     ✅ 梯度健康")
                    
                    if nonzero_ratio < 10:
                        logger.warning("     ⚠️  大部分参数未更新")
                else:
                    logger.warning(f"\n  ❌ time_diff_encoder[{idx}]: 无梯度")
        
        if not has_any_grad:
            logger.error("  ⚠️  警告：time_diff_encoder 的所有层都没有梯度！")

    def _check_time_lookup_table_gradients(self):
        """检查 time_lookup_table (Embedding) 的梯度"""
        time_emb_layer = self.agent.time_lookup_table
        
        if time_emb_layer.weight.grad is None:
            logger.warning("  ⚠️  时间嵌入的梯度为 None！")
            logger.warning(f"     requires_grad 状态: {time_emb_layer.weight.requires_grad}")
            return
        
        grad = time_emb_layer.weight.grad
        grad_norm = grad.norm().item()
        grad_mean = grad.mean().item()
        grad_std = grad.std().item()
        grad_max = grad.abs().max().item()
        grad_min = grad.abs().min().item()
        
        num_nonzero = (grad.abs() > 1e-8).sum().item()
        total_params = grad.numel()
        nonzero_ratio = num_nonzero / total_params * 100
        
        logger.info(f"\n  📊 time_lookup_table:")
        logger.info(f"     权重形状: {time_emb_layer.weight.shape}")
        logger.info(f"     梯度范数: {grad_norm:.6f}")
        logger.info(f"     梯度均值: {grad_mean:.9f}")
        logger.info(f"     梯度标准差: {grad_std:.6f}")
        logger.info(f"     梯度最大值: {grad_max:.6f}")
        logger.info(f"     梯度最小值: {grad_min:.9f}")
        logger.info(f"     非零梯度比例: {nonzero_ratio:.2f}%")
        
        # 健康度检查
        if grad_norm < 1e-6:
            logger.warning("     ⚠️  梯度接近零！")
        elif grad_norm > 100:
            logger.warning("     ⚠️  梯度过大！")
        else:
            logger.info("     ✅ 梯度健康")
        
        if nonzero_ratio < 10:
            logger.warning("     ⚠️  大部分参数未更新")


    def diagnose_gradient_health(self, grad_norm, grad_mean, grad_std, nonzero_ratio):
        """诊断梯度健康状况"""
        logger.info("\n  梯度健康度诊断:")
        
        # 检查梯度消失
        if grad_norm < 1e-6:
            logger.warning("    ⚠️  梯度接近零！可能存在梯度消失问题")
        elif grad_norm < 1e-4:
            logger.info("    ⚡ 梯度较小，但在正常范围")
        else:
            logger.info("    ✅ 梯度范数正常")
        
        # 检查梯度爆炸
        if grad_norm > 10:
            logger.warning("    ⚠️  梯度过大！可能存在梯度爆炸")
        
        # 检查非零梯度比例
        if nonzero_ratio < 10:
            logger.warning("    ⚠️  非零梯度比例过低！大部分参数未更新")
        elif nonzero_ratio > 90:
            logger.info("    ✅ 大部分参数都在更新")
        else:
            logger.info(f"    ⚡ {nonzero_ratio:.1f}% 的参数在更新")
        
        # 检查梯度分布
        if grad_std < 1e-6:
            logger.warning("    ⚠️  梯度方差过小！梯度几乎是常量")
        else:
            logger.info("    ✅ 梯度分布正常")


    # def check_all_embedding_gradients(self):
        """对比所有嵌入层的梯度"""
        logger.info("\n" + "="*70)
        logger.info(f"Batch {self.batch_counter} - 所有嵌入层梯度对比")
        logger.info("="*70)
        
        # 检查实体嵌入
        entity_grad = self.agent.entity_lookup_table.weight.grad
        if entity_grad is not None:
            entity_norm = entity_grad.norm().item()
            entity_mean = entity_grad.mean().item()
            entity_nonzero = (entity_grad.abs() > 1e-8).sum().item()
            entity_total = entity_grad.numel()
            entity_ratio = entity_nonzero / entity_total * 100
            logger.info(f"实体嵌入 (Entity):")
            logger.info(f"  norm={entity_norm:.6f}, mean={entity_mean:.9f}, nonzero={entity_ratio:.2f}%")
        else:
            logger.info(f"实体嵌入 (Entity):  梯度为 None")
        
        # 检查关系嵌入
        relation_grad = self.agent.relation_lookup_table.weight.grad
        if relation_grad is not None:
            relation_norm = relation_grad.norm().item()
            relation_mean = relation_grad.mean().item()
            relation_nonzero = (relation_grad.abs() > 1e-8).sum().item()
            relation_total = relation_grad.numel()
            relation_ratio = relation_nonzero / relation_total * 100
            logger.info(f"关系嵌入 (Relation):")
            logger.info(f"  norm={relation_norm:.6f}, mean={relation_mean:.9f}, nonzero={relation_ratio:.2f}%")
        else:
            logger.info(f"关系嵌入 (Relation): 梯度为 None")
        
        # 检查时间嵌入
        time_grad = self.agent.time_lookup_table.weight.grad
        if time_grad is not None:
            time_norm = time_grad.norm().item()
            time_mean = time_grad.mean().item()
            time_nonzero = (time_grad.abs() > 1e-8).sum().item()
            time_total = time_grad.numel()
            time_ratio = time_nonzero / time_total * 100
            logger.info(f"时间嵌入 (Time):")
            logger.info(f"  norm={time_norm:.6f}, mean={time_mean:.9f}, nonzero={time_ratio:.2f}%")
        else:
            logger.info(f"时间嵌入 (Time):     梯度为 None")
        
        logger.info("="*70 + "\n")
    def check_all_embedding_gradients(self):
        """对比所有嵌入层的梯度"""
        logger.info("\n" + "="*70)
        logger.info(f"Batch {self.batch_counter} - 所有嵌入层梯度对比")
        logger.info("="*70)
        
        # 检查实体嵌入
        self._log_embedding_grad("实体嵌入 (Entity)", self.agent.entity_lookup_table)
        
        # 检查关系嵌入
        self._log_embedding_grad("关系嵌入 (Relation)", self.agent.relation_lookup_table)
        
        # 检查时间编码（适配新架构）
        if hasattr(self.agent, 'time_diff_encoder'):
            logger.info("\n时间编码 (Time - MLP):")
            for idx, layer in enumerate(self.agent.time_diff_encoder):
                if isinstance(layer, nn.Linear) and layer.weight.grad is not None:
                    grad_norm = layer.weight.grad.norm().item()
                    grad_mean = layer.weight.grad.mean().item()
                    nonzero_ratio = ((layer.weight.grad.abs() > 1e-8).sum().item() / 
                                    layer.weight.grad.numel() * 100)
                    logger.info(f"  Layer[{idx}]: norm={grad_norm:.6f}, mean={grad_mean:.9f}, "
                            f"nonzero={nonzero_ratio:.2f}%")
        elif hasattr(self.agent, 'time_lookup_table'):
            self._log_embedding_grad("时间嵌入 (Time)", self.agent.time_lookup_table)
        
        logger.info("="*70 + "\n")

    def _log_embedding_grad(self, name, embedding_layer):
        """辅助函数：记录单个嵌入层的梯度"""
        grad = embedding_layer.weight.grad
        
        if grad is not None:
            grad_norm = grad.norm().item()
            grad_mean = grad.mean().item()
            nonzero = (grad.abs() > 1e-8).sum().item()
            total = grad.numel()
            ratio = nonzero / total * 100
            
            logger.info(f"\n{name}:")
            logger.info(f"  norm={grad_norm:.6f}, mean={grad_mean:.9f}, nonzero={ratio:.2f}%")
        else:
            logger.info(f"\n{name}: 梯度为 None")
    def check_time_feature_usage(self):
        """
        检查模型是否真的在使用时间特征
        """
        logger.info("\n" + "="*70)
        logger.info(f"Batch {self.batch_counter} - 时间特征使用情况分析")
        logger.info("="*70)
        
        if hasattr(self.agent, 'time_diff_encoder'):
            with torch.no_grad():
                # 创建测试输入：不同的时间差
                test_time_diffs = torch.tensor([
                    [-0.5],  # 未来
                    [-0.1],  # 近未来
                    [0.0],   # 当前
                    [0.1],   # 近过去
                    [0.5]    # 远过去
                ], dtype=torch.float32, device=self.device)
                
                # 通过编码器
                time_embeddings = self.agent.time_diff_encoder(test_time_diffs)
                
                # 分析输出的多样性
                emb_std = time_embeddings.std(dim=0).mean().item()
                emb_range = (time_embeddings.max() - time_embeddings.min()).item()
                
                logger.info(f"\n  📊 时间编码器输出分析:")
                logger.info(f"     不同时间差的嵌入标准差: {emb_std:.6f}")
                logger.info(f"     嵌入值范围: {emb_range:.6f}")
                
                if emb_std < 0.01:
                    logger.warning("     ❌ 所有时间的嵌入几乎相同")
                elif emb_std < 0.1:
                    logger.info("     ⚠️  时间嵌入多样性较低")
                else:
                    logger.info("     ✅ 时间嵌入有良好的区分度")
                
                # 检查对"未来"的敏感性
                future_emb = time_embeddings[0]
                current_emb = time_embeddings[2]
                
                future_vs_current = (future_emb - current_emb).norm().item()
                logger.info(f"\n  📊 未来 vs 当前的差异:")
                logger.info(f"     L2距离: {future_vs_current:.6f}")
                
                if future_vs_current < 0.1:
                    logger.warning("     ❌ 模型无法区分未来和当前")
                else:
                    logger.info("     ✅ 模型能够区分未来和当前")
        
        logger.info("="*70 + "\n")

    def entropy_reg_loss(self, all_logits):
        """Calculate entropy regularization"""
        # Stack: [batch_size, max_actions, path_length]
        all_logits = torch.stack(all_logits, dim=2)
        
        # Entropy: -sum(p * log(p))
        entropy = -torch.sum(torch.exp(all_logits) * all_logits, dim=1)
        entropy_mean = entropy.mean()
        
        return entropy_mean
    
    def calc_cum_discounted_reward(self, rewards):
        """
        Calculate cumulative discounted reward
        
        Args:
            rewards: [batch_size] numpy array
        
        Returns:
            cum_disc_reward: [batch_size, path_length] numpy array
        """
        batch_size = len(rewards)
        running_add = np.zeros(batch_size)
        cum_disc_reward = np.zeros((batch_size, self.path_length))
        
        cum_disc_reward[:, self.path_length - 1] = rewards
        
        for t in reversed(range(self.path_length)):
            running_add = self.gamma * running_add + cum_disc_reward[:, t]
            cum_disc_reward[:, t] = running_add
        
        return cum_disc_reward
    
    def initialize_pretrained_embeddings(self):
        """Initialize pretrained embeddings"""
        if self.pretrained_embeddings_action != '':
            logger.info('Loading pretrained action embeddings from: ' + self.pretrained_embeddings_action)
            embeddings = np.loadtxt(open(self.pretrained_embeddings_action))
            self.agent.initialize_embeddings(relation_emb=embeddings)
        
        if self.pretrained_embeddings_entity != '':
            logger.info('Loading pretrained entity embeddings from: ' + self.pretrained_embeddings_entity)
            embeddings = np.loadtxt(open(self.pretrained_embeddings_entity))
            self.agent.initialize_embeddings(entity_emb=embeddings)

    def train(self):
        """Main training loop - 修正版"""
        train_loss = 0.0
        self.batch_counter = 0
        
        logger.info("Starting training...")
        
        for episode in self.train_environment.get_episodes():
            self.batch_counter += 1
            self.global_step += 1
            
            # Prepare query
            query_relation = torch.tensor(
                episode.get_query_relation(), 
                dtype=torch.long, 
                device=self.device
            )
            query_time = torch.tensor(
                episode.get_query_time(), 
                dtype=torch.long, 
                device=self.device
            )
            
            # ===== 🔥 关键改动: 单次前向传播,保留梯度 =====
            candidate_relations = []
            candidate_entities = []
            candidate_times = []
            current_entity_seq = []
            
            per_example_loss = []
            per_example_logits = []
            
            state = episode.get_state()
            range_arr = torch.arange(self.batch_size, device=self.device)
            
            # ===== Rollout: 不使用 no_grad() =====
            for t in range(self.path_length):
                # 收集当前状态
                candidate_relations.append(
                    torch.tensor(state['next_relations'], dtype=torch.long, device=self.device)
                )
                candidate_entities.append(
                    torch.tensor(state['next_entities'], dtype=torch.long, device=self.device)
                )
                candidate_times.append(
                    torch.tensor(state['next_times'], dtype=torch.long, device=self.device)
                )
                current_entity_seq.append(
                    torch.tensor(episode.current_entities, dtype=torch.long, device=self.device)
                )
                
                # 🔥 关键: Agent.forward 返回的是 (loss, logits, action_idx)
                # 这里的 loss 就是 -log_prob(action)
                step_loss, step_logits, step_action = self.agent(
                    [candidate_relations[-1]],
                    [candidate_entities[-1]],
                    [candidate_times[-1]],
                    [current_entity_seq[-1]],
                    [None],
                    query_relation,
                    query_time,
                    range_arr,
                    first_step_of_test=False,
                    T=1,
                    temperature=5.0
                )
                
                # 提取 action_idx
                if isinstance(step_action, list):
                    action_idx = step_action[0]
                else:
                    action_idx = step_action

                # ✅ 收集 agent 计算好的 -log_prob 和完整的 logits 分布
                per_example_loss.append(step_loss[0])       # step_loss 是一个 [loss_tensor] 列表
                per_example_logits.append(step_logits[0])   # step_logits 是一个 [logits_tensor] 列表
                
                # 推进环境 (使用 .detach() 避免环境操作影响梯度)
                state = episode(action_idx.detach().cpu().numpy())
            
            # ===== 计算奖励和损失 =====
            rewards = episode.get_reward()
            
            # 计算累积折扣奖励
            cum_discounted_reward = self.calc_cum_discounted_reward(rewards)
            cum_discounted_reward = torch.tensor(
                cum_discounted_reward, 
                dtype=torch.float32, 
                device=self.device
            )
            
            # ✅ 关键：调用正确的损失函数，它包含了熵正则化
            loss = self.calc_reinforce_loss(
                per_example_loss, 
                per_example_logits, 
                cum_discounted_reward
            )          
            # ===== 反向传播 =====
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agent.parameters(), self.grad_clip_norm)
            
            # 梯度检查 (保持您原有的)
            if self.batch_counter % 50 == 0:
                self.check_time_embedding_gradient()
            
            if self.batch_counter % 50 == 0:
                self.check_all_embedding_gradients()
                self.check_time_feature_usage()
            
            self.optimizer.step()
            
            # Update baseline
            self.baseline.update(cum_discounted_reward.mean().item())
            
            # ... [后续统计和评估代码保持不变] ...
            
            # Statistics
            train_loss = 0.98 * train_loss + 0.02 * loss.item()
            avg_reward = np.mean(rewards)
            
            # Calculate correct episodes
            num_episodes = len(rewards) // self.num_rollouts
            reward_reshape = np.reshape(rewards, (num_episodes, self.num_rollouts))
            reward_reshape = np.sum(reward_reshape, axis=1)
            reward_reshape = (reward_reshape > 0)
            num_ep_correct = np.sum(reward_reshape)
            
            if np.isnan(train_loss):
                raise ArithmeticError("Error in computing loss")
            
            logger.info(
                "batch_counter: {0:4d}, num_hits: {1:7.4f}, avg_reward_per_batch {2:7.4f},\n"
                "num_ep_correct {3:4d}, avg_ep_correct {4:7.4f}, train loss {5:7.4f}".format(
                    self.batch_counter, np.sum(rewards), avg_reward,
                    num_ep_correct, (num_ep_correct / num_episodes), train_loss
                )
            )
            
            # Evaluation
            if self.batch_counter % self.eval_every == 0:
                with open(self.output_dir + '/scores.txt', 'a') as score_file:
                    score_file.write("Score for iteration " + str(self.batch_counter) + "\n")
                
                eval_dir = self.path_logger_file + "/" + str(self.batch_counter)
                if not os.path.exists(eval_dir):
                    os.makedirs(eval_dir)
                self.path_logger_file_ = eval_dir + "/paths"
                
                self.test(beam=True, print_paths=False)
                
                # Save model
                self.save_model(self.model_dir + '/model_' + str(self.batch_counter) + '.pt')
            
            logger.info('Memory usage: %s (kb)' % resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            
            gc.collect()
            
            if self.batch_counter >= self.total_iterations:
                break
    
    def test(self, beam=False, print_paths=False, save_model=True, beam_size=100):
        """Test the model"""
        self.agent.eval()
        
        all_final_reward_1 = 0
        all_final_reward_3 = 0
        all_final_reward_10 = 0
        all_final_reward_20 = 0
        auc = 0
        
        total_examples = self.test_environment.total_no_examples
        
        logger.info("Starting testing on " + str(total_examples) + " examples")
        
        episode_num = 0
        
        with torch.no_grad():
            for episode in tqdm(self.test_environment.get_episodes()):
                episode_num += 1
                
                # Prepare query
                query_relation = torch.tensor(
                    episode.get_query_relation(), 
                    dtype=torch.long, 
                    device=self.device
                )
                query_time = torch.tensor(
                    episode.get_query_time(), 
                    dtype=torch.long, 
                    device=self.device
                )
                
                temp_batch_size = query_relation.size(0)
                

                # Beam search
                if beam:
                    # Collect trajectory using agent's policy
                    candidate_relations_list = []
                    candidate_entities_list = []
                    candidate_times_list = []
                    current_entity_seq_list = []
                    
                    state = episode.get_state()
                    range_arr = torch.arange(temp_batch_size // self.test_rollouts, device=self.device)
                    
                    for t in range(self.path_length):
                        # Collect current state
                        candidate_relations = torch.tensor(
                            state['next_relations'], dtype=torch.long, device=self.device
                        )
                        candidate_entities = torch.tensor(
                            state['next_entities'], dtype=torch.long, device=self.device
                        )
                        candidate_times = torch.tensor(
                            state['next_times'], dtype=torch.long, device=self.device
                        )
                        # current_entities = torch.tensor(
                        #     state['current_entities'], dtype=torch.long, device=self.device
                        # )
                        current_entities = torch.tensor(
                            episode.current_entities,  # ✅ 使用episode的真实位置
                            dtype=torch.long, 
                            device=self.device
                        )                        
                        candidate_relations_list.append(candidate_relations)
                        candidate_entities_list.append(candidate_entities)
                        candidate_times_list.append(candidate_times)
                        current_entity_seq_list.append(current_entities)
                        
                        # Agent selects action
                        _, step_logits, step_action = self.agent(
                            [candidate_relations],
                            [candidate_entities],
                            [candidate_times],
                            [current_entities],
                            [None],
                            query_relation,
                            query_time,
                            range_arr,
                            first_step_of_test=True,
                            T=1,
                            temperature=5.0
                        )
                        
                        # Extract action
                        if isinstance(step_action, list):
                            action_idx = step_action[0]
                        else:
                            action_idx = step_action
                        
                        # Take action in environment
                        state = episode(action_idx.cpu().numpy())
                    
                    # Calculate rewards
                    rewards = episode.get_reward()
                    
                    # Calculate metrics
                    rewards = episode.get_reward()  # shape: [num_examples * test_rollouts]
                    # final_entities = state['current_entities']  # shape: [num_examples * test_rollouts]
                    final_entities = episode.current_entities
                    target_entities = episode.end_entities  # shape: [num_examples * test_rollouts]

                    # Reshape 为 [num_examples, test_rollouts]
                    num_examples = len(rewards) // self.test_rollouts
                    reward_reshape = rewards.reshape((num_examples, self.test_rollouts))
                    entities_reshape = final_entities.reshape((num_examples, self.test_rollouts))
                    targets_reshape = target_entities.reshape((num_examples, self.test_rollouts))

                    # 对每个测试样本计算排名
                    from collections import Counter    
                    # ===== 🔥 新的评分逻辑：基于成功率 =====
                    PAD_ID = self.ePAD
                    num_total_entities = len(self.rev_entity_vocab)
                    
                    # 统计列表
                    all_unique_visited = []
                    all_target_scores = []
                    all_target_ranks = []
                    

                    for i in range(num_examples):
                        sample_entities = entities_reshape[i]
                        sample_rewards = reward_reshape[i]
                        target_entity = targets_reshape[i][0]
                        
                        # ===== 1. 统计成功和失败次数 =====
                        from collections import defaultdict
                        
                        entity_success = defaultdict(int)
                        entity_total = defaultdict(int)
                        
                        for j, entity_id in enumerate(sample_entities):
                            if entity_id == PAD_ID:
                                continue
                            
                            entity_total[entity_id] += 1
                            if sample_rewards[j] > 0:
                                entity_success[entity_id] += 1
                        
                        # ===== 2. 🔥 改进：混合策略（成功率 + 访问频率）=====
                        entity_scores_sparse = {}
                        
                        for entity_id, total_count in entity_total.items():
                            success_count = entity_success[entity_id]
                            
                            # 成功率 (0.0 - 1.0)
                            success_rate = success_count / total_count
                            
                            # ✅ 成功分数（基于成功率）
                            # - 100% 成功率 → 100 分
                            # - 50% 成功率 → 50 分
                            # - 0% 成功率 → 0 分
                            success_score = success_rate * 10
                            
                            # ✅ 访问分数（基于访问次数）
                            # - 失败的路径也应该有分数（说明模型关注了这个方向）
                            # - 但分数应该远低于成功路径
                            visit_score = total_count * 0.5  # 每次访问 +0.5 分
                            
                            # ✅ 混合分数
                            # - 成功路径主导（70%）
                            # - 访问频率辅助（30%）
                            mixed_score = 0.7 * success_score + 0.3 * visit_score
                            
                            # ✅ 置信度调整（可选）
                            confidence = min(total_count / 10.0, 1.0)
                            
                            entity_scores_sparse[entity_id] = mixed_score * confidence                        
                        # ===== 3. 创建全实体分数列表 =====
                        all_scores = [0.0] * num_total_entities
                        for entity_id, score in entity_scores_sparse.items():
                            all_scores[entity_id] = score
                        
                        # ===== 4. 排序 =====
                        sorted_scores = sorted(
                            [(score, entity_id) for entity_id, score in enumerate(all_scores)],
                            key=lambda x: (-x[0], x[1])  # 按分数降序，ID升序
                        )
                        ranked_entity_ids = [entity_id for score, entity_id in sorted_scores]
                        
                        # ===== 5. 计算排名 =====
                        rank = ranked_entity_ids.index(target_entity) + 1
                        
                        # ===== 6. 累加指标 =====
                        if rank <= 1:
                            all_final_reward_1 += 1
                        if rank <= 3:
                            all_final_reward_3 += 1
                        if rank <= 10:
                            all_final_reward_10 += 1
                        if rank <= 20:
                            all_final_reward_20 += 1
                        auc += 1.0 / rank
                        
                        # ===== 7. 收集统计信息 =====
                        unique_visited = len(entity_scores_sparse)
                        all_unique_visited.append(unique_visited)
                        all_target_scores.append(all_scores[target_entity])
                        all_target_ranks.append(rank)
                        
                        # ===== 8. 诊断日志（前5个样本）=====
                        if i < 5:
                            logger.info(f"\n{'='*60}")
                            logger.info(f"Sample {i}:")
                            logger.info(f"  Target: {target_entity}, Score: {all_scores[target_entity]:.2f}, Rank: {rank}")
                            logger.info(f"  Unique visited: {unique_visited}")
                            logger.info(f"  Successful paths: {(sample_rewards > 0).sum()}/{len(sample_rewards)}")
                            
                            # 显示目标的成功率
                            if target_entity in entity_success:
                                target_success = entity_success[target_entity]
                                target_total = entity_total[target_entity]
                                target_rate = target_success / target_total
                                logger.info(f"  Target success rate: {target_rate:.2%} ({target_success}/{target_total})")
                            else:
                                logger.info(f"  Target success rate: N/A (never visited)")
                            
                            # 分数分布
                            num_scored = sum(1 for s in all_scores if s > 0)
                            logger.info(f"  Entities with score > 0: {num_scored}/{num_total_entities}")
                            
                            # Top 10
                            top10_ids = ranked_entity_ids[:10]
                            top10_scores = [all_scores[e] for e in top10_ids]
                            logger.info(f"  Top 10 IDs: {top10_ids}")
                            logger.info(f"  Top 10 scores: {top10_scores}")
                            logger.info(f"{'='*60}")
                    
                    # ===== 9. 全局统计 =====
                    logger.info(f"\n{'='*70}")
                    logger.info("Global Statistics:")
                    logger.info(f"{'='*70}")
                    logger.info(f"Average unique entities visited: {np.mean(all_unique_visited):.2f}")
                    logger.info(f"Average target score: {np.mean(all_target_scores):.2f}")
                    logger.info(f"Average target rank: {np.mean(all_target_ranks):.2f}")
                    logger.info(f"Targets with score=0: {sum(1 for s in all_target_scores if s == 0)}/{len(all_target_scores)}")
                    logger.info(f"{'='*70}\n")
                    
                    # ===== 10. 排名分布统计 =====
                    rank_distribution = defaultdict(int)
                    for r in all_target_ranks:
                        if r == 1:
                            rank_distribution['rank_1'] += 1
                        elif r <= 3:
                            rank_distribution['rank_2-3'] += 1
                        elif r <= 10:
                            rank_distribution['rank_4-10'] += 1
                        elif r <= 20:
                            rank_distribution['rank_11-20'] += 1
                        else:
                            rank_distribution['rank_>20'] += 1
                    
                    logger.info(f"\n{'='*70}")
                    logger.info("Rank Distribution:")
                    logger.info(f"{'='*70}")
                    for key in ['rank_1', 'rank_2-3', 'rank_4-10', 'rank_11-20', 'rank_>20']:
                        if key in rank_distribution:
                            count = rank_distribution[key]
                            logger.info(f"  {key}: {count}/{num_examples} ({count/num_examples*100:.2f}%)")
                    logger.info(f"{'='*70}\n")
            
            # 切换回训练模式
            self.agent.train()
            
            # 归一化指标
            all_final_reward_1 = all_final_reward_1 / total_examples
            all_final_reward_3 = all_final_reward_3 / total_examples
            all_final_reward_10 = all_final_reward_10 / total_examples
            all_final_reward_20 = all_final_reward_20 / total_examples
            auc = auc / total_examples
            
            # 输出结果
            logger.info("Hits@1: {0:7.4f}".format(all_final_reward_1))
            logger.info("Hits@3: {0:7.4f}".format(all_final_reward_3))
            logger.info("Hits@10: {0:7.4f}".format(all_final_reward_10))
            logger.info("Hits@20: {0:7.4f}".format(all_final_reward_20))
            logger.info("MRR: {0:7.4f}".format(auc))
            
            # 保存到文件
            with open(self.output_dir + '/scores.txt', 'a') as score_file:
                score_file.write("Hits@1: {0:7.4f}\n".format(all_final_reward_1))
                score_file.write("Hits@3: {0:7.4f}\n".format(all_final_reward_3))
                score_file.write("Hits@10: {0:7.4f}\n".format(all_final_reward_10))
                score_file.write("Hits@20: {0:7.4f}\n".format(all_final_reward_20))
                score_file.write("MRR: {0:7.4f}\n".format(auc))
                score_file.write("\n")
            
            return all_final_reward_10    
        # return all_final_reward_10        
    def save_model(self, path):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.agent.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'batch_counter': self.batch_counter,
            'baseline': self.baseline.b,
        }, path)
        logger.info("Model saved to: " + path)
    
    def load_model(self, path):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.agent.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.batch_counter = checkpoint['batch_counter']
        if 'baseline' in checkpoint:
            self.baseline.b = checkpoint['baseline']
        logger.info("Model loaded from: " + path)


if __name__ == '__main__':
    options = read_options()
    
    # Setup logging
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s: [ %(message)s ]', '%m/%d/%Y %I:%M:%S %p')
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)
    
    if not os.path.exists(options['base_output_dir']):
        os.makedirs(options['base_output_dir'])
    
    logfile = logging.FileHandler(options['log_file_name'], 'w')
    logfile.setFormatter(fmt)
    logger.addHandler(logfile)
    
    # Load vocabs
    logger.info('reading vocab files...')
    options['relation_vocab'] = json.load(open(options['vocab_dir'] + '/relation_vocab.json'))
    options['entity_vocab'] = json.load(open(options['vocab_dir'] + '/entity_vocab.json'))
    options['time_vocab'] = json.load(open(options['vocab_dir'] + '/time_vocab.json'))
    
    logger.info('Total number of entities {}'.format(len(options['entity_vocab'])))
    logger.info('Total number of relations {}'.format(len(options['relation_vocab'])))
    logger.info('Total number of times {}'.format(len(options['time_vocab'])))
    
    # Create trainer
    trainer = Trainer(options)
    
    if not options['load_model']:
        trainer.initialize_pretrained_embeddings()
        trainer.train()
    else:
        trainer.load_model(options['model_load_dir'])
        trainer.test(beam=True, print_paths=True, save_model=False)
