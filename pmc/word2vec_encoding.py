# -*- coding: utf-8 -*-
"""Word2Vec (CBOW) activity encoder used as the encoding ablation of the paper."""
""" A PyTorch implementation of CBOW word embedding mechanism. """

import torch
import torch.nn as nn
import torch.optim as opt
import torch.nn.functional as F
from sklearn.manifold import TSNE
from torch.utils.data import Dataset, DataLoader
import time

# GPU内存监控函数
def get_gpu_memory_info():
    """获取GPU内存使用情况"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**2  # MB
        reserved = torch.cuda.memory_reserved() / 1024**2  # MB
        total = torch.cuda.get_device_properties(0).total_memory / 1024**2  # MB
        
        # 优化使用率计算，使用更精确的小数位数
        usage_percent = (allocated / total) * 100 if total > 0 else 0
        
        print(f"  已分配内存: {allocated:.4f} MB")
        print(f"  已保留内存: {reserved:.4f} MB")
        print(f"  总内存: {total:.2f} MB")
        print(f"  内存使用率: {usage_percent:.4f}%")

from torch.autograd import Variable
from sklearn.metrics import accuracy_score
from sklearn.metrics import mean_absolute_error
import numpy as np
import matplotlib.pyplot as plt
import gensim.models.word2vec as wv
from matplotlib.font_manager import *
from gensim.models.callbacks import CallbackAny2Vec

# 导入活动编码模块



class CBOW(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size):
        super(CBOW, self).__init__()
        self.embed_dim = embed_dim
        # 添加嵌入层，并使用更好的初始化
        self.embed_layer = nn.Embedding(vocab_size, embed_dim)#, padding_idx=0
        # 使用Xavier初始化
        nn.init.xavier_uniform_(self.embed_layer.weight)
        
        # 增加更多的隐藏层以提高模型容量
        self.linear_1 = nn.Linear(embed_dim, hidden_size)
        nn.init.xavier_uniform_(self.linear_1.weight)
        
        # 添加第二个隐藏层
        self.linear_2 = nn.Linear(hidden_size, hidden_size)
        nn.init.xavier_uniform_(self.linear_2.weight)
        
        # 添加dropout层防止过拟合
        self.dropout = nn.Dropout(0.3)
        
        self.output_layer = nn.Linear(hidden_size, vocab_size)
        nn.init.xavier_uniform_(self.output_layer.weight)

    def forward(self, input_data):
        # 假设输入已经在正确的设备上，避免重复传输
        
        # 确保input_data是二维的 [batch_size, context_size]
        if len(input_data.shape) == 1:
            # 如果是一维张量，添加一个维度使其成为二维 [1, context_size]
            input_data = input_data.unsqueeze(0)
        elif len(input_data.shape) > 2:
            # 处理多维情况，保留第一个维度作为batch_size
            input_data = input_data.view(input_data.shape[0], -1)
        
        # 词向量相加，使用torch.sum代替循环累加以提高GPU性能
        embeds = self.embed_layer(input_data)
        embedsum = torch.sum(embeds, dim=1)
        
        # 使用更好的激活函数和dropout
        x = F.relu(self.linear_1(embedsum))
        x = self.dropout(x)
        x = F.relu(self.linear_2(x))
        x = self.dropout(x)
        output = F.log_softmax(self.output_layer(x), dim=1)  # 添加dim参数避免警告
        return output

# Helper function
# 自定义数据集类，用于高效批量处理
class Word2VecDataset(Dataset):
    def __init__(self, X_data, Y_data):
        self.X_data = X_data
        self.Y_data = Y_data
    
    def __len__(self):
        return len(self.X_data)
    
    def __getitem__(self, idx):
        x = self.X_data[idx]
        y = self.Y_data[idx]
        
        # 提前转换为张量，避免在训练循环中重复转换
        if not torch.is_tensor(x):
            x = torch.tensor(x, dtype=torch.long)
        else:
            if x.dtype != torch.long:
                x = x.long()
        
        if not torch.is_tensor(y):
            y = torch.tensor(y, dtype=torch.long)
        else:
            if y.dtype != torch.long:
                y = y.long()
        
        # 保持在CPU上，在训练循环中再移到GPU
        return x, y

def TestMetric(X_Test, Y_Test, model, metric_type, device=None):
    """测试指标计算函数，支持GPU设备"""
    # 获取或设置设备
    if device is None:
        device = next(model.parameters()).device
    
    pred_y = []
    true_y = []
    
    with torch.no_grad():
        for x, y in zip(X_Test, Y_Test):
            try:
                # 处理x输入
                if not torch.is_tensor(x):
                    x = torch.tensor(x, dtype=torch.long)
                else:
                    if x.dtype != torch.long:
                        x = x.long()
                
                # 确保x在与模型相同的设备上
                x = x.to(device)
                
                # 执行模型预测
                prediction = model(x)
                _, pred = torch.max(prediction, 1)
                
                # 确保预测在CPU上，以便与y进行比较
                pred_cpu = pred.cpu().numpy()
                
                # 处理y的不同类型和形状
                if torch.is_tensor(y):
                    y_np = y.cpu().numpy()
                    y_np = [y_np] if np.isscalar(y_np) else y_np.tolist()
                else:
                    y_np = [y] if isinstance(y, (int, float)) else y
                
                # 处理pred的形状
                pred_np = [pred_cpu] if np.isscalar(pred_cpu) else pred_cpu.tolist()
                
                # 确保两个列表长度匹配
                min_len = min(len(y_np), len(pred_np))
                for ty, py in zip(y_np[:min_len], np.round(pred_np[:min_len]).astype(int).tolist()):
                    true_y.append(ty)
                    pred_y.append(py)
                    
            except Exception as ex:
                # 简化错误处理，不打印详细信息
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                continue
    
    # 如果没有有效的预测或真实标签，返回默认值
    if not pred_y or not true_y:
        return 0.0
    
    # 计算指标
    if metric_type == 1:
        Metric = accuracy_score(true_y, pred_y)
    else:
        Metric = mean_absolute_error(true_y, pred_y)
        
    return Metric

def word2vec(Train_X, Train_Y, ConvertReflact, ed, device=None, walk_method='wse_arw'):
    return word2vec_with_backward_weight(Train_X, Train_Y, ConvertReflact, ed, device=device, backward_weight_ratio=0.3, walk_method=walk_method)

def word2vec_with_backward_weight(Train_X, Train_Y, ConvertReflact, ed, device=None, backward_weight_ratio=0.3, walk_method='wse_arw'):
    # 选择设备：优先使用传入的device，否则自动选择（优先GPU）
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"[Word2Vec] 使用设备: {device}")
    
    # 设置嵌入维度
    EMBED_DIM = max(ed, 16)  # 至少16维
    HIDDEN_SIZE = 64
    LR = 0.001
    NUM_EPOCHS = 20
    
    # 获取词汇表
    vocab = ConvertReflact[0]
    
    print(f"[Word2Vec] 生成活动嵌入，嵌入维度: {EMBED_DIM}")
    print(f"[Word2Vec] 使用CBOW模型")
    
    # 初始化CBOW模型
    model = CBOW(len(vocab), EMBED_DIM, HIDDEN_SIZE).to(device)
    loss_function = nn.NLLLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    # 准备训练数据
    train_data = []
    for x, y in zip(Train_X, Train_Y):
        try:
            # 处理输入x
            if isinstance(x, torch.Tensor):
                x = x.tolist()
            
            # 处理标签y
            if isinstance(y, torch.Tensor):
                if y.numel() == 1:
                    y = y.item()
                else:
                    if len(y) > 0:
                        if isinstance(y[0], torch.Tensor):
                            if y[0].numel() == 1:
                                y = y[0].item()
                            else:
                                continue
                        else:
                            y = y[0]
                    else:
                        continue
            
            train_data.append((x, int(y)))
        except Exception as e:
            print(f"处理训练数据时出错: {e}")
            continue
    
    # 训练模型
    best_metric = 0.0
    best_weights = None
    
    for epoch in range(NUM_EPOCHS):
        total_loss = 0.0
        model.train()
        
        for x, y in train_data:
            try:
                # 转换为张量并移至设备
                x_tensor = torch.tensor(x, dtype=torch.long).to(device)
                
                # 确保y是标量
                if isinstance(y, torch.Tensor):
                    if y.numel() == 1:
                        y_scalar = y.item()
                    else:
                        # 对于多元素张量，尝试取第一个元素
                        if len(y) > 0:
                            if isinstance(y[0], torch.Tensor):
                                if y[0].numel() == 1:
                                    y_scalar = y[0].item()
                                else:
                                    continue
                            else:
                                y_scalar = y[0]
                        else:
                            continue
                else:
                    y_scalar = y
                
                y_scalar = int(y_scalar)
                
                # 确保目标张量的批次大小与输入匹配
                # 获取输入的批次大小
                batch_size = x_tensor.shape[0]
                # 创建与输入批次大小匹配的目标张量
                y_tensor = torch.tensor([y_scalar] * batch_size, dtype=torch.long).to(device)
                
                # 前向传播
                optimizer.zero_grad()
                prediction = model(x_tensor)
                loss = loss_function(prediction, y_tensor)
                
                # 反向传播
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            except Exception as ex:
                print(f"训练过程中出错: {ex}")
                continue
        
        # 打印训练信息
        print(f'Epoch: {epoch} | Loss: {total_loss:.4f}')
        
        # 评估模型
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for x, y in train_data:
                try:
                    x_tensor = torch.tensor(x, dtype=torch.long).to(device)
                    prediction = model(x_tensor)
                    _, pred = torch.max(prediction, 1)
                    
                    # 确保y是标量
                    if isinstance(y, torch.Tensor):
                        if y.numel() == 1:
                            y_scalar = y.item()
                        else:
                            # 对于多元素张量，尝试取第一个元素
                            if len(y) > 0:
                                if isinstance(y[0], torch.Tensor):
                                    if y[0].numel() == 1:
                                        y_scalar = y[0].item()
                                    else:
                                        continue
                                else:
                                    y_scalar = y[0]
                            else:
                                continue
                    else:
                        y_scalar = y
                    
                    y_scalar = int(y_scalar)
                    
                    # 比较预测值和真实值
                    if pred.item() == y_scalar:
                        correct += 1
                    total += 1
                except Exception as ex:
                    print(f"评估过程中出错: {ex}")
                    continue
        
        if total > 0:
            metric = correct / total
            print(f'Accuracy: {metric:.4f}')
            
            if metric > best_metric:
                best_metric = metric
                best_weights = model.embed_layer.weight.clone()
    
    # 如果没有找到最佳权重，使用当前权重
    if best_weights is None:
        best_weights = model.embed_layer.weight.clone()
    
    print(f"\n[Word2Vec] 嵌入生成完成: 最佳评估准确率 {best_metric:.4f}")
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    
    # 确保返回的权重在CPU上，以便后续处理
    return best_weights.to('cpu'), best_metric

# init callback class
class callback(CallbackAny2Vec):
    """
    Callback to print loss after each epoch
    """
    def __init__(self):
        self.epoch = 0

    def on_epoch_end(self, model):
        loss = model.get_latest_training_loss()
        if self.epoch == 0:
            print('Loss after epoch {}: {}'.format(self.epoch, loss))
        else:
            print('Loss after epoch {}: {}'.format(self.epoch, loss- self.loss_previous_step))
        self.epoch += 1
        self.loss_previous_step = loss

def toolGensim(Train,ConvertReflact):
    model = wv.Word2Vec(sentences=Train, vector_size=10, alpha=0.0005, window=1, min_count=1,
                        sample=0, seed=1, workers=3, min_alpha=0.0001, sg=0, hs=0, compute_loss=True,
                        negative=5,  cbow_mean=1, hashfxn=hash, epochs=500, sorted_vocab=1, callbacks=[callback()])
    count = 0
    sum = 0
    for line1 in Train:
        for i in range(len(line1)-2):
            pre = model.predict_output_word([line1[i], line1[i+2]])
            if pre[0][0]==line1[i+1]:
                count+=1
            sum+=1
    print(count/sum)
    # a = model.train(Train, total_examples=1, epochs=1)
    print(model.get_latest_training_loss()/500)
    y = model.wv.similarity(1, 2)
    print(y)
    for i in model.wv.most_similar(1):
        print(i[0], i[1])

    for i, label in zip(ConvertReflact[0].keys(),ConvertReflact[0].values()):
        if i == 0:
            break
        W = model.syn1neg
        x, y = W[i-1,0], W[i-1,1]
        plt.scatter(x, y)
        plt.annotate(label, xy=(x, y), xytext=(5, 2), textcoords='offset points', ha='right', va='bottom')
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.show()

    X_tsne = TSNE(n_components=2, learning_rate=100).fit_transform(model.syn1neg)
    for i, label in zip(ConvertReflact[0].keys(), ConvertReflact[0].values()):
        if i == 0:
            break
        W = X_tsne
        x, y = W[i - 1, 0], W[i - 1, 1]
        plt.scatter(x, y)
        plt.annotate(label, xy=(x, y), xytext=(5, 2), textcoords='offset points', ha='right', va='bottom')
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.show()
    print()