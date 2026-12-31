# -*- coding: utf-8 -*-
"""Map layer: heterogeneous graph construction and structure-aware random walks.

Activities and selected features form a bidirectional weighted graph. Adaptive
temperature coefficients derived from walk-aware structural entropy (wse_arw)
drive the walks; activity embeddings are the resulting node representations.
"""
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
活动编码模块，提供基于图嵌入的编码方案
"""

import os
import numpy as np
import torch
from collections import defaultdict
from sklearn.decomposition import PCA


def _env_float(name, default):
    """读取超参敏感性实验用的环境变量覆盖值；未设置时返回默认值（与主实验完全一致）。"""
    v = os.environ.get(name, '')
    try:
        return float(v) if v.strip() != '' else default
    except Exception:
        return default


def softmax_with_temperature(x, tau):
    x = np.array(x, dtype=np.float64)
    x = x / max(tau, 1e-8)
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


def walk_aware_entropy(visit_count, neighbors, eps=1e-6):
    total = sum(visit_count[u] + eps for u in neighbors)
    probs = [(visit_count[u] + eps) / total for u in neighbors]
    entropy = -sum(p * np.log(p) for p in probs)
    return entropy


def adaptive_temperature(entropy, mu, sigma, tau_low, tau_high):
    if sigma < 1e-6:
        return (tau_low + tau_high) / 2
    z = (entropy - mu) / sigma
    sigmoid = 1 / (1 + np.exp(-z))
    tau = tau_low + (tau_high - tau_low) * sigmoid
    return tau

# 导入可视化库（已注释，暂时不需要可视化）
# try:
#     import networkx as nx
#     import matplotlib.pyplot as plt
#     import matplotlib
#     matplotlib.use('Agg')  # 使用非交互式后端，避免显示问题
# except ImportError:
#     print("警告: 未安装networkx或matplotlib，无法进行图可视化")


def build_activity_graph(event_log, feature_data=None, feature_names=None, feature_indices=None, vocab=None):
    """优化的构建全特征图（活动+特征）

    参数:
        event_log: 事件日志，格式为[[trace1], [trace2], ...]
        feature_data: 特征数据，格式为{activity: feature_vector}
        feature_names: 筛选出的特征名称列表
        feature_indices: 筛选出的特征索引列表
        vocab: 活动词汇表，用于将数字ID转换为活动名称，同时作为活动节点的来源

    返回:
        G: 全特征图（邻接矩阵表示）
        node_to_idx: 节点到索引的映射
        idx_to_node: 索引到节点的映射
    """
    # 处理数字ID活动序列
    is_numeric_log = False
    mapped_event_log = []
    
    if event_log and event_log[0] and isinstance(event_log[0][0], (int, float)):
        is_numeric_log = True

        if vocab:
            # 准备活动ID到活动名称的映射
            activity_id_to_name = {}
            if isinstance(vocab, dict):
                # 直接使用字典作为活动ID到活动名称的映射
                # 因为LogConvert.py中的makeVocabulary函数返回的voc是{活动ID: 活动名称}
                activity_id_to_name = vocab
                # 将vocab转换为活动名称的列表
                vocab = list(vocab.values())
            elif not isinstance(vocab, list):
                # 如果vocab不是列表也不是字典，尝试转换为列表
                try:
                    vocab = list(vocab)
                except Exception as e:
                    # 返回空的邻接矩阵和映射
                    return np.zeros((0, 0)), {}, {}
            
            # 将数字ID转换为活动名称
            mapped_event_log = []
            for trace in event_log:
                mapped_trace = []
                for activity_id in trace:
                    activity_idx = int(activity_id)
                    if activity_id_to_name:
                        # 使用活动ID到活动名称的映射
                        if activity_idx in activity_id_to_name:
                            activity_name = activity_id_to_name[activity_idx]
                            mapped_trace.append(activity_name)
                        else:
                            # 如果活动ID不在映射中，使用第一个活动
                            if vocab:
                                activity_name = vocab[0]
                                mapped_trace.append(activity_name)
                            else:
                                mapped_trace.append(str(activity_idx))
                    else:
                        # 如果没有映射，使用原始逻辑
                        if activity_idx < len(vocab):
                            activity_name = vocab[activity_idx]
                            mapped_trace.append(activity_name)
                        else:
                            # 如果活动ID超出范围，使用第一个活动
                            if vocab:
                                activity_name = vocab[0]
                                mapped_trace.append(activity_name)
                            else:
                                mapped_trace.append(str(activity_idx))
                mapped_event_log.append(mapped_trace)
            event_log = mapped_event_log

    # 获取所有唯一活动 - 直接使用vocab中的活动
    all_activities = set()
    if vocab:
        # 排除'null'活动
        filtered_vocab = []
        for activity in vocab:
            if activity != 'null':
                filtered_vocab.append(activity)
        
        # 去重，确保没有重复的活动
        filtered_vocab = list(set(filtered_vocab))
        all_activities = set(filtered_vocab)
    else:
        for trace in event_log:
            for activity in trace:
                if activity and activity != 'null':
                    all_activities.add(activity)

    # 构建节点映射
    all_nodes = sorted(all_activities)
    if feature_names:
        all_nodes.extend(feature_names)
    
    node_to_idx = {node: i for i, node in enumerate(all_nodes)}
    idx_to_node = {i: node for node, i in node_to_idx.items()}

    # 初始化邻接矩阵
    num_nodes = len(all_nodes)
    adj_matrix = np.zeros((num_nodes, num_nodes), dtype=np.float32)

    # 计算活动转移频率
    activity_transitions = {}

    # 确保all_activities中的元素都是字符串类型
    all_activities_str = set()
    for activity in all_activities:
        all_activities_str.add(str(activity))

    # 遍历event_log，计算活动转移频率
    for trace_idx, trace in enumerate(event_log):
        for i in range(len(trace) - 1):
            source = trace[i]
            target = trace[i+1]
            # 将source和target转换为字符串类型
            source_str = str(source)
            target_str = str(target)
            if source_str in all_activities_str and target_str in all_activities_str:
                if source_str not in activity_transitions:
                    activity_transitions[source_str] = {}
                if target_str not in activity_transitions[source_str]:
                    activity_transitions[source_str][target_str] = 0
                activity_transitions[source_str][target_str] += 1

    # 构建活动转移边
    edge_count = 0
    
    if activity_transitions:
        for source, targets in activity_transitions.items():
            for target, frequency in targets.items():
                # 确保source和target都是字符串类型
                source_str = str(source)
                target_str = str(target)
                
                if source_str in node_to_idx and target_str in node_to_idx:
                    u = node_to_idx[source_str]
                    v = node_to_idx[target_str]

                    # 前向转移
                    forward_weight = frequency
                    adj_matrix[u][v] += forward_weight

                    # 后向转移（β：反向边比例系数，默认 0.3，可用 AE_BACKWARD_RATIO 覆盖）
                    backward_weight = forward_weight * _env_float('AE_BACKWARD_RATIO', 0.3)
                    adj_matrix[v][u] += backward_weight

                    edge_count += 1

    # 如果有特征数据，添加活动-特征边和特征-特征边
    activity_feature_edges = 0
    feature_feature_edges = 0
    if feature_data and feature_names:
        # 1. 添加活动-特征边
        for activity in all_activities:
            if activity in feature_data:
                feature_vector = feature_data[activity]
                if not isinstance(feature_vector, np.ndarray):
                    feature_vector = np.array(feature_vector)
                
                for feat_idx, feat_name in enumerate(feature_names):
                    if feat_name in node_to_idx and feat_idx < len(feature_vector):
                        activity_idx = node_to_idx[activity]
                        feat_idx_node = node_to_idx[feat_name]
                        weight = abs(feature_vector[feat_idx])
                        if weight > 0:
                            adj_matrix[activity_idx][feat_idx_node] += weight
                            adj_matrix[feat_idx_node][activity_idx] += weight
                            activity_feature_edges += 1

        # 2. 添加特征-特征边
        if len(feature_names) > 1:
            _theta_env = os.environ.get('AE_THETA', '').strip()
            if _theta_env != '':
                # Eq.(4)：w_ij = (r_ij + |rho_ij|)/2，仅当 |r_ij| > theta 时建边
                # （实现取 |r_ij| 与 |rho_ij| 的均值以保证权重非负；阈值按 |Pearson r| 判定）
                _theta = float(_theta_env)
                try:
                    from scipy.stats import spearmanr
                    _rows = []
                    for _act in all_activities:
                        if _act in feature_data:
                            _fv = feature_data[_act]
                            if not isinstance(_fv, np.ndarray):
                                _fv = np.array(_fv, dtype=np.float64)
                            _rows.append([float(_fv[k]) if k < len(_fv) else 0.0
                                          for k in range(len(feature_names))])
                    _F = np.asarray(_rows, dtype=np.float64)
                    if _F.ndim == 2 and _F.shape[0] >= 3:
                        _r = np.nan_to_num(np.corrcoef(_F, rowvar=False))
                        _rho = np.nan_to_num(np.asarray(spearmanr(_F).correlation, dtype=np.float64))
                        for i in range(len(feature_names)):
                            for j in range(i + 1, len(feature_names)):
                                if abs(_r[i, j]) > _theta:
                                    w = (abs(_r[i, j]) + abs(_rho[i, j])) / 2.0
                                    if w <= 0:
                                        continue
                                    idx1 = node_to_idx[feature_names[i]]
                                    idx2 = node_to_idx[feature_names[j]]
                                    adj_matrix[idx1][idx2] += w
                                    adj_matrix[idx2][idx1] += w
                                    feature_feature_edges += 1
                except Exception as _e:
                    print(f"   - 特征-特征边（theta={_theta}）构建失败，回退权重1.0: {_e}")
                    for i in range(len(feature_names)):
                        for j in range(i + 1, len(feature_names)):
                            feat1, feat2 = feature_names[i], feature_names[j]
                            if feat1 in node_to_idx and feat2 in node_to_idx:
                                idx1, idx2 = node_to_idx[feat1], node_to_idx[feat2]
                                adj_matrix[idx1][idx2] += 1.0
                                adj_matrix[idx2][idx1] += 1.0
                                feature_feature_edges += 1
                print(f"   - 特征-特征边阈值 theta={_theta}: {feature_feature_edges} 条")
            else:
                for i in range(len(feature_names)):
                    for j in range(i+1, len(feature_names)):
                        feat1 = feature_names[i]
                        feat2 = feature_names[j]
                        if feat1 in node_to_idx and feat2 in node_to_idx:
                            idx1 = node_to_idx[feat1]
                            idx2 = node_to_idx[feat2]
                            # 简单的特征-特征边权重
                            weight = 1.0
                            adj_matrix[idx1][idx2] += weight
                            adj_matrix[idx2][idx1] += weight
                            feature_feature_edges += 1

    # 打印最终的边数统计
    print(f"   - 活动活动边: {edge_count} 条")
    print(f"   - 活动特征边: {activity_feature_edges} 条")
    print(f"   - 特征特征边: {feature_feature_edges} 条")

    # 把图结构落盘，供论文图 2 重绘（仅当设置了 FIG2_DUMP 时执行，不影响训练）
    import os as _os
    _fd = _os.environ.get('FIG2_DUMP', '')
    if _fd:
        try:
            np.savez(_fd,
                     adj=np.asarray(adj_matrix),
                     nodes=np.array([idx_to_node[i] for i in range(len(idx_to_node))], dtype=object),
                     feature_names=np.array(list(feature_names) if feature_names else [], dtype=object),
                     edge_count=edge_count,
                     af_edges=activity_feature_edges,
                     ff_edges=feature_feature_edges)
            print(f"   - 图结构已 dump 到 {_fd}")
        except Exception as _e:
            print(f"   - dump 失败: {_e}")

    # 生成可视化（已注释，暂时不需要可视化）
    # try:
    #     visualize_weighted_graph(adj_matrix, node_to_idx, idx_to_node, feature_names, title="活动图", edge_count=edge_count, activity_feature_edges=activity_feature_edges, feature_feature_edges=feature_feature_edges)
    #     visualize_weighted_graph_schematic(adj_matrix, node_to_idx, idx_to_node, feature_names, title="活动图示意图", edge_count=edge_count, activity_feature_edges=activity_feature_edges, feature_feature_edges=feature_feature_edges)
    # except Exception as e:
    #     print(f"   - 可视化生成失败: {e}")

    return adj_matrix, node_to_idx, idx_to_node


def node2vec_embedding(adj_matrix, embed_dim=64, walk_length=30, num_walks=300, window_size=8, walk_method='wse_arw', tau_low=0.2, tau_high=2.0):
    """优化的Node2Vec算法生成节点嵌入

    参数:
        adj_matrix: 邻接矩阵
        embed_dim: 嵌入维度
        walk_length: 随机游走长度
        num_walks: 每个节点的随机游走次数
        window_size: 窗口大小
        walk_method: 游走方法，'simple' 简单加权随机游走 或 'wse_arw' WSE-ARW自适应随机游走
        tau_low: WSE-ARW的自适应温度最小值
        tau_high: WSE-ARW的自适应温度最大值

    返回:
        embeddings: 节点嵌入矩阵
    """
    num_nodes = adj_matrix.shape[0]
    print(f"   - 游走方法: {walk_method}")

    if walk_method == 'simple':
        def simple_random_walk(start_node):
            walk = [start_node]
            current = start_node
            for _ in range(walk_length - 1):
                neighbors = np.where(adj_matrix[current] > 0)[0]
                if len(neighbors) == 0:
                    break
                weights = adj_matrix[current][neighbors]
                weights = weights / np.sum(weights)
                next_node = np.random.choice(neighbors, p=weights)
                walk.append(next_node)
                current = next_node
            return walk

        walks = []
        for _ in range(num_walks):
            for node in range(num_nodes):
                walk = simple_random_walk(node)
                walks.append(walk)
    else:
        graph = {v: [] for v in range(num_nodes)}
        edge_weight = {}
        for v in range(num_nodes):
            neighbors = np.where(adj_matrix[v] > 0)[0]
            graph[v] = list(neighbors)
            for u in neighbors:
                edge_weight[(v, u)] = adj_matrix[v][u]

        visit_count = defaultdict(lambda: defaultdict(int))
        
        entropy_sum = 0.0
        entropy_sq_sum = 0.0
        entropy_count = 0

        def wse_arw_random_walk(start_node):
            nonlocal entropy_sum, entropy_sq_sum, entropy_count
            current = start_node
            walk = [current]

            for t in range(walk_length - 1):
                neighbors = graph[current]
                if len(neighbors) == 0:
                    break

                weights = [edge_weight.get((current, u), 1.0) for u in neighbors]
                p_init = np.array(weights) / np.sum(weights)

                entropy = walk_aware_entropy(visit_count[current], neighbors)
                
                entropy_sum += entropy
                entropy_sq_sum += entropy * entropy
                entropy_count += 1
                
                if entropy_count > 0:
                    mu = entropy_sum / entropy_count
                    var = (entropy_sq_sum / entropy_count) - mu * mu
                    sigma = np.sqrt(max(var, 0))
                else:
                    mu = 0.5
                    sigma = 0.3

                tau = adaptive_temperature(entropy, mu, sigma, tau_low, tau_high)

                probs = softmax_with_temperature(p_init, tau)

                next_node = np.random.choice(neighbors, p=probs)

                visit_count[current][next_node] += 1

                walk.append(next_node)
                current = next_node

            return walk

        walks = []
        for _ in range(num_walks):
            for node in range(num_nodes):
                walk = wse_arw_random_walk(node)
                walks.append(walk)

    # 使用Word2Vec训练嵌入
    from gensim.models import Word2Vec

    # 将节点转换为字符串
    walks_str = [[str(node) for node in walk] for walk in walks]

    # 训练Word2Vec模型
    model = Word2Vec(
        walks_str,
        vector_size=embed_dim,
        window=window_size,
        min_count=0,
        sg=1,
        workers=4,
        epochs=50
    )

    # 获取嵌入矩阵
    embeddings = np.zeros((num_nodes, embed_dim), dtype=np.float32)
    for i in range(num_nodes):
        try:
            embeddings[i] = model.wv[str(i)]
        except:
            embeddings[i] = np.random.normal(0, 0.1, embed_dim)

    return embeddings


def graph_based_encoding(event_log, vocab, embed_dim=64, feature_data=None, feature_names=None, feature_indices=None, walk_method='wse_arw', walk_length=None):
    """优化的基于图嵌入的活动编码，支持全特征编码

    参数:
        event_log: 事件日志，格式为[[trace1], [trace2], ...]
        vocab: 活动词汇表
        embed_dim: 嵌入维度
        feature_data: 特征数据，格式为{activity: feature_vector}
        feature_names: 筛选出的特征名称列表
        feature_indices: 筛选出的特征索引列表
        walk_method: 游走方法，'simple' 或 'wse_arw'
        walk_length: 随机游走长度，若为None则使用默认值20

    返回:
        embeddings: 活动嵌入矩阵
    """
    print(f"   - 全特征图编码开始:")
    # 排除'null'活动后计算活动数量
    if isinstance(vocab, dict):
        # 如果vocab是字典，格式为{活动ID: 活动名称}
        filtered_vocab = [activity for activity in vocab.values() if activity != 'null']
    else:
        # 如果vocab是列表，格式为[活动名称]
        filtered_vocab = [activity for activity in vocab if activity != 'null']
    print(f"   - 活动数量: {len(filtered_vocab)}")
    print(f"   - 特征数量: {len(feature_names) if feature_names else 0}")
    print(f"   - 特征名称: {feature_names}")

    # 构建全特征图
    adj_matrix, node_to_idx, idx_to_node = build_activity_graph(
        event_log,
        feature_data=feature_data,
        feature_names=feature_names,
        feature_indices=feature_indices,
        vocab=vocab
    )

    # 生成图嵌入（游走长度支持实验参数覆盖）
    _walk_length = walk_length if walk_length is not None else 20
    print(f"   - 使用游走长度: {_walk_length}")
    graph_embeddings = node2vec_embedding(
        adj_matrix,
        embed_dim=embed_dim,
        walk_length=_walk_length,
        num_walks=200,
        window_size=5,
        walk_method=walk_method,
        tau_low=_env_float('AE_TAU_LOW', 0.2),
        tau_high=_env_float('AE_TAU_HIGH', 2.0)
    )

    # 创建最终的嵌入矩阵
    num_activities = len(vocab)
    embeddings = np.zeros((num_activities, embed_dim), dtype=np.float32)

    # 计算现有嵌入的均值和标准差
    existing_embeds = graph_embeddings[np.any(graph_embeddings != 0, axis=1)]
    if len(existing_embeds) > 0:
        mean_embed = np.mean(existing_embeds, axis=0)
        std_embed = np.std(existing_embeds, axis=0)
    else:
        mean_embed = np.zeros(embed_dim)
        std_embed = np.ones(embed_dim) * 0.01

    # 特征向量归一化函数
    def normalize_vector(vec):
        norm = np.linalg.norm(vec)
        if norm == 0:
            return vec
        return vec / norm

    for i, activity in enumerate(vocab):
        if activity in node_to_idx:
            node_idx = node_to_idx[activity]
            embeddings[i] = graph_embeddings[node_idx]

            # 如果有特征数据，将特征向量与图嵌入融合
            if feature_data and activity in feature_data:
                feature_vec = feature_data[activity]
                if not isinstance(feature_vec, np.ndarray):
                    feature_vec = np.array(feature_vec)

                # 归一化特征向量
                feature_vec = normalize_vector(feature_vec)

                # 处理特征向量长度
                if len(feature_vec) > embed_dim:
                    feature_vec = feature_vec[:embed_dim]
                elif len(feature_vec) < embed_dim:
                    feature_vec = np.pad(feature_vec, (0, embed_dim - len(feature_vec)), 'constant')

                # 归一化图嵌入
                graph_embed = normalize_vector(embeddings[i])

                # 融合嵌入和特征
                embeddings[i] = (graph_embed + feature_vec) / 2
        else:
            # 基于现有嵌入的统计信息生成嵌入
            embeddings[i] = np.random.normal(mean_embed, std_embed)

            # 如果有特征数据，使用特征向量作为嵌入
            if feature_data and activity in feature_data:
                feature_vec = feature_data[activity]
                if not isinstance(feature_vec, np.ndarray):
                    feature_vec = np.array(feature_vec)

                # 归一化特征向量
                feature_vec = normalize_vector(feature_vec)

                # 处理特征向量长度
                if len(feature_vec) > embed_dim:
                    feature_vec = feature_vec[:embed_dim]
                elif len(feature_vec) < embed_dim:
                    feature_vec = np.pad(feature_vec, (0, embed_dim - len(feature_vec)), 'constant')

                # 融合嵌入和特征
                embeddings[i] = (embeddings[i] + feature_vec) / 2

    return embeddings


def generate_activity_embeddings(sequences, vocab, embed_dim=32, method='graph', device=None, feature_data=None, feature_names=None, feature_indices=None, walk_method='wse_arw', backward_weight_ratio=0.3, walk_length=None):
    """生成活动嵌入向量的统一接口，支持全特征编码

    参数:
        sequences: 活动序列列表
        vocab: 活动词汇表
        embed_dim: 嵌入维度
        method: 编码方法，当前仅支持'graph'（图嵌入）
        device: 运行设备（未使用）
        feature_data: 特征数据，格式为{activity: feature_vector}
        feature_names: 筛选出的特征名称列表
        feature_indices: 筛选出的特征索引列表
        walk_method: 游走方法，'simple' 简单加权随机游走 或 'wse_arw' 自适应随机游走
        walk_length: 随机游走长度，若为None则使用默认值20

    返回:
        embeddings: 活动嵌入矩阵（PyTorch张量）
    """
    print(f"\n=== 活动嵌入生成 ===")
    print(f"   - 方法: {method}")
    print(f"   - 游走策略: {walk_method}")
    print(f"   - 活动数量: {len(vocab)}")
    print(f"   - 嵌入维度: {embed_dim}")
    print(f"   - 游走长度: {walk_length if walk_length is not None else 20}")
    print(f"   - 特征数据: {'可用' if feature_data else '不可用'}")
    print(f"   - 特征名称: {feature_names}")
    print(f"   - 特征索引: {feature_indices}")

    if method == 'graph':
        embeddings_np = graph_based_encoding(sequences, vocab, embed_dim=embed_dim, feature_data=feature_data,
                                           feature_names=feature_names, feature_indices=feature_indices, walk_method=walk_method, walk_length=walk_length)
    else:
        raise ValueError(f"不支持的编码方法: {method}")
    
    # 转换为PyTorch张量
    embeddings = torch.tensor(embeddings_np, dtype=torch.float32)
    
    print(f"   - 嵌入生成完成，形状: {embeddings.shape}")
    print(f"   - 嵌入均值: {embeddings.mean().item():.6f}")
    print(f"   - 嵌入标准差: {embeddings.std().item():.6f}")
    print("==================\n")
    
    return embeddings


# def visualize_weighted_graph(adj_matrix, node_to_idx, idx_to_node, feature_names=None, title="活动图", edge_count=0, activity_feature_edges=0, feature_feature_edges=0):
#     """优化的加权图可视化，区分三种边颜色：活动-活动边（红色）、活动-特征边（蓝色）、特征-特征边（绿色）
#     
#     参数:
#         adj_matrix: 邻接矩阵
#         node_to_idx: 节点到索引的映射
#         idx_to_node: 索引到节点的映射
#         feature_names: 特征节点名称列表，用于区分活动节点和特征节点
#         title: 图的标题
#         edge_count: 活动-活动边数量
#         activity_feature_edges: 活动-特征边数量
#         feature_feature_edges: 特征-特征边数量
#     """
#     try:
#         import networkx as nx
#         import matplotlib.pyplot as plt
#     except ImportError:
#         print("警告: 未安装networkx或matplotlib，无法进行图可视化")
#         return
#     
#     # 创建有向图
#     G = nx.DiGraph()
#     
#     # 添加节点
#     for node in node_to_idx.keys():
#         G.add_node(node)
#     
#     # 添加边
#     for i in range(adj_matrix.shape[0]):
#         for j in range(adj_matrix.shape[1]):
#             weight = adj_matrix[i, j]
#             if weight > 0 and i != j:  # 不要自己连自己
#                 source_node = idx_to_node[i]
#                 target_node = idx_to_node[j]
#                 
#                 # 确定边的颜色
#                 if feature_names:
#                     source_is_feature = source_node in feature_names
#                     target_is_feature = target_node in feature_names
#                     
#                     if source_is_feature and target_is_feature:
#                         # 特征-特征边
#                         edge_color = '#00FF00'  # 亮绿色
#                     elif source_is_feature or target_is_feature:
#                         # 活动-特征边
#                         edge_color = '#0000FF'  # 蓝色
#                     else:
#                         # 活动-活动边
#                         edge_color = '#FF0000'  # 红色
#                 else:
#                     # 没有特征节点，所有边都是活动-活动边
#                     edge_color = '#FF0000'  # 红色
#                 
#                 # 添加双向边
#                 G.add_edge(source_node, target_node, weight=weight, color=edge_color)
#     
#     # 设置布局
#     pos = nx.spring_layout(G, seed=42, k=0.3)
#     
#     # 绘制节点
#     node_colors = []
#     for node in G.nodes():
#         if feature_names and node in feature_names:
#             # 特征节点
#             node_colors.append('#FFFF00')  # 黄色
#         else:
#             # 活动节点
#             node_colors.append('#87CEEB')  # 浅蓝
#     
#     # 绘制边
#     edges = G.edges(data=True)
#     edge_colors = [edge[2]['color'] for edge in edges]
#     
#     # 绘制图形
#     plt.figure(figsize=(15, 12))
#     
#     # 绘制边
#     nx.draw_networkx_edges(G, pos, edgelist=edges, edge_color=edge_colors, width=2.0, arrows=True, arrowstyle='->', arrowsize=10, connectionstyle='arc3,rad=0.1')
#     
#     # 绘制节点
#     nx.draw_networkx_nodes(G, pos, node_size=1000, node_color=node_colors, alpha=0.8)
#     
#     # 绘制节点标签 - 加粗加大
#     nx.draw_networkx_labels(G, pos, font_size=24, font_weight='bold', font_family='sans-serif')
#     
#     # 移除标题
#     # plt.title("双向加权图", fontsize=26, fontweight='bold')
#     
#     # 添加图例
#     if feature_names:
#         # 增大图例中的标记大小
#         legend_elements = [
#             plt.Line2D([0], [0], color='#FF0000', lw=3, label='Activity-Activity Edge'),
#             plt.Line2D([0], [0], color='#0000FF', lw=3, label='Activity-Feature Edge'),
#             plt.Line2D([0], [0], color='#00FF00', lw=3, label='Feature-Feature Edge'),
#             plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#87CEEB', markersize=15, label='Activity Edge'),
#             plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#FFFF00', markersize=15, label='Feature Edge')
#         ]
#         # 使用prop参数统一设置字体大小和粗细
#         plt.legend(handles=legend_elements, loc='best', prop={'size': 20, 'weight': 'bold'})
#     
#     # 调整布局
#     plt.tight_layout()
#     
#     # 保存图形
#     plt.savefig(f"{title.replace(' ', '_').lower()}.png", dpi=300, bbox_inches='tight')
#     plt.close()
#     
#     print(f"   - 图形已保存为: {title.replace(' ', '_').lower()}.png")


# def visualize_weighted_graph_schematic(adj_matrix, node_to_idx, idx_to_node, feature_names=None, title="活动图示意图", edge_count=0, activity_feature_edges=0, feature_feature_edges=0):
#     """加权图示意图可视化，只显示20%的活动节点和所有特征节点
#     
#     参数:
#         adj_matrix: 邻接矩阵
#         node_to_idx: 节点到索引的映射
#         idx_to_node: 索引到节点的映射
#         feature_names: 特征节点名称列表，用于区分活动节点和特征节点
#         title: 图的标题
#         edge_count: 活动-活动边数量
#         activity_feature_edges: 活动-特征边数量
#         feature_feature_edges: 特征-特征边数量
#     """
#     try:
#         import networkx as nx
#         import matplotlib.pyplot as plt
#     except ImportError:
#         print("警告: 未安装networkx或matplotlib，无法进行图可视化")
#         return
#     
#     # 选择要显示的活动节点（20%）
#     activity_nodes = []
#     feature_nodes = []
#     
#     for node in node_to_idx.keys():
#         if feature_names and node in feature_names:
#             feature_nodes.append(node)
#         else:
#             activity_nodes.append(node)
#     
#     # 随机选择20%的活动节点
#     import random
#     random.seed(42)  # 固定种子，确保结果可重现
#     num_activity_nodes_to_show = max(1, int(len(activity_nodes) * 0.2))
#     selected_activity_nodes = random.sample(activity_nodes, num_activity_nodes_to_show)
#     
#     # 创建要显示的节点集合
#     nodes_to_show = selected_activity_nodes + feature_nodes
#     
#     # 创建有向图
#     G = nx.DiGraph()
#     
#     # 添加节点
#     for node in nodes_to_show:
#         G.add_node(node)
#     
#     # 添加边
#     for i in range(adj_matrix.shape[0]):
#         for j in range(adj_matrix.shape[1]):
#             weight = adj_matrix[i, j]
#             if weight > 0 and i != j:  # 不要自己连自己
#                 source_node = idx_to_node[i]
#                 target_node = idx_to_node[j]
#                 
#                 # 只添加与显示节点相关的边
#                 if source_node in nodes_to_show and target_node in nodes_to_show:
#                     # 确定边的颜色
#                     if feature_names:
#                         source_is_feature = source_node in feature_names
#                         target_is_feature = target_node in feature_names
#                         
#                         if source_is_feature and target_is_feature:
#                             # 特征-特征边
#                             edge_color = '#00FF00'  # 亮绿色
#                         elif source_is_feature or target_is_feature:
#                             # 活动-特征边
#                             edge_color = '#0000FF'  # 蓝色
#                         else:
#                             # 活动-活动边
#                             edge_color = '#FF0000'  # 红色
#                     else:
#                         # 没有特征节点，所有边都是活动-活动边
#                         edge_color = '#FF0000'  # 红色
#                     
#                     # 添加双向边
#                     G.add_edge(source_node, target_node, weight=weight, color=edge_color)
#     
#     # 设置布局
#     pos = nx.spring_layout(G, seed=42, k=0.4)
#     
#     # 绘制节点
#     node_colors = []
#     for node in G.nodes():
#         if feature_names and node in feature_names:
#             # 特征节点
#             node_colors.append('#FFFF00')  # 黄色
#         else:
#             # 活动节点
#             node_colors.append('#87CEEB')  # 浅蓝
#     
#     # 绘制边
#     edges = G.edges(data=True)
#     edge_colors = [edge[2]['color'] for edge in edges]
#     
#     # 绘制图形
#     plt.figure(figsize=(15, 12))
#     
#     # 绘制边
#     nx.draw_networkx_edges(G, pos, edgelist=edges, edge_color=edge_colors, width=2.0, arrows=True, arrowstyle='->', arrowsize=10, connectionstyle='arc3,rad=0.1')
#     
#     # 绘制节点
#     nx.draw_networkx_nodes(G, pos, node_size=1000, node_color=node_colors, alpha=0.8)
#     
#     # 绘制节点标签 - 加粗加大
#     nx.draw_networkx_labels(G, pos, font_size=24, font_weight='bold', font_family='sans-serif')
#     
#     # 移除标题
#     # plt.title("双向加权图", fontsize=26, fontweight='bold')
#     
#     # 添加图例
#     if feature_names:
#         # 增大图例中的标记大小
#         legend_elements = [
#             plt.Line2D([0], [0], color='#FF0000', lw=3, label='活动-活动边'),
#             plt.Line2D([0], [0], color='#0000FF', lw=3, label='活动-特征边'),
#             plt.Line2D([0], [0], color='#00FF00', lw=3, label='特征-特征边'),
#             plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#87CEEB', markersize=15, label='活动节点'),
#             plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#FFFF00', markersize=15, label='特征节点')
#         ]
#         # 使用prop参数统一设置字体大小和粗细
#         plt.legend(handles=legend_elements, loc='best', prop={'size': 20, 'weight': 'bold'})
#     
#     # 调整布局
#     plt.tight_layout()
#     
#     # 保存图形
#     plt.savefig(f"{title.replace(' ', '_').lower()}_schematic.png", dpi=300, bbox_inches='tight')
#     plt.close()
#     
#     print(f"   - 示意图已保存为: {title.replace(' ', '_').lower()}_schematic.png")
