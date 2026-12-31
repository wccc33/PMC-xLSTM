# -*- coding: utf-8 -*-
"""OT-xLSTM (Coupling layer): Transformer encoder + ODE-sLSTM + Topo-mLSTM.

sLSTM replaces the forget gate with the closed-form decay exp(-Delta t / tau)
over each inter-event interval; mLSTM augments the outer-product memory update
with a topology gate g_t = sigmoid(W_g e_t + b_g) built from the structural
embedding of the current event. The paper uses layers ['s', 'm'] without the
PT-LSTM extension.
"""
# -*- coding: utf-8 -*-
"""
xlstm_full.py —— 全创新点融合模型（Transformer + 创新一 + 创新二）
融合来源：
  1. Transformer 编码器：来自 transformer_xlstm_hybrid.py（1 层，nhead=hidden//8，
     dim_feedforward=2*hidden，dropout=0.1，捕获长距离依赖）
  2. 创新一：来自 xlstm_full_innovation.py（ST_xLSTM_Model 内核）
     - ODE 门控 sLSTM：由 ODE 小网络生成瞬时导数型输出门，刻画事件间时间节奏
     - 拓扑记忆 mLSTM：由图特征生成掩码调制 k/v，刻画流程拓扑约束
     - 属性/图特征拆分（attr_proj/graph_proj）与拓扑接线与 ST_xLSTM_Model 同源
  3. 创新二：来自 xlstm_12_p.py（PT-LSTM 预测性转移模式记忆：K=32 转移模式库 +
     模式使用直方图 + 预测性转移残差 + phase/FiLM 读出 + 零初始化直达校正 dy/aux）

架构（严格串行）:
  x -> 属性/图拆分(attr_proj + graph_proj) -> 特征投影 -> Transformer 编码器
    -> ODE-sLSTM -> Topo-mLSTM -> PT-LSTM -> 线性输出 + PT 直达时间校正 dy -> RTP 预测

状态说明（三个循环层均逐时间步维护并使用隐状态）:
  - ODE-sLSTM / Topo-mLSTM: (h, c, n, m) 稳定器状态四元组，逐时间步传递
  - PT-LSTM: (x_prev, hist, pred, cum, step, dy_prev) 转移记忆状态六元组
  - 模型 forward 额外返回各层最终状态（第 4 个返回值），供可解释性分析使用

与训练管线的兼容性：
  - LSTMNewTwo/TestMetric 接口与 xlstm_12_p.py 完全一致，可直接注册进
    main_gpu_new.py 的 MODEL_REGISTRY（xlstm_layers=['s','m','p'] 为全创新融合，
    ['s','m'] 为去掉 PT-LSTM 的架构级消融对照）
  - PT 零初始化读出保证：初始严格恒等、对上游主干的梯度严格为 0，
    主干（Transformer+创新一）训练轨迹不受 PT 干扰，校正随训练从恒等平滑生长
  - PT 参数组 weight_decay=0.0（防止衰减把零初始化权重拉回 0），
    辅助监督 aux_weight=0.3（仅训练期，评估不使用），EMA 逐 epoch 评估取较优
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


class TrainingPaused(Exception):
    """断点暂停：本轮结束后保存断点并抛出，入口层应正常退出且不写结果文件。"""
    pass

# 启用自动混合精度训练
torch.backends.cudnn.benchmark = True

# ============================================================
# 以下为基础组件（来自 xlstm_12_p.py，原封不动）
# ============================================================
class CausalConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, **kwargs):
        super(CausalConv1D, self).__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=self.padding, dilation=dilation, **kwargs)

    def forward(self, x):
        x = self.conv(x)
        return x[:, :, :-self.padding]


class BlockDiagonal(nn.Module):
    def __init__(self, in_features, out_features, num_blocks):
        super(BlockDiagonal, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_blocks = num_blocks
        assert out_features % num_blocks == 0
        block_out_features = out_features // num_blocks
        self.blocks = nn.ModuleList([
            nn.Linear(in_features, block_out_features)
            for _ in range(num_blocks)
        ])

    def forward(self, x):
        x = [block(x) for block in self.blocks]
        x = torch.cat(x, dim=-1)
        return x


# ============================================================
# 创新一之一：ODE 门控 sLSTM（来自 xlstm_12_p.py / xlstm.py，原封不动；
# use_ode_gate=True 时启用 ODE 门控）
# ============================================================
class sLSTMBlock(nn.Module):
    def __init__(self, input_size, head_size, num_heads, proj_factor=2, use_ode_gate=False):
        super(sLSTMBlock, self).__init__()
        self.input_size = input_size
        self.head_size = head_size
        self.hidden_size = head_size * num_heads
        self.num_heads = num_heads
        self.proj_factor = proj_factor
        self.use_ode_gate = use_ode_gate
        assert proj_factor > 0

        self.layer_norm = nn.LayerNorm(input_size)
        self.causal_conv = CausalConv1D(1, 1, 4)

        self.Wz = BlockDiagonal(input_size, self.hidden_size, num_heads)
        self.Wi = BlockDiagonal(input_size, self.hidden_size, num_heads)
        self.Wf = BlockDiagonal(input_size, self.hidden_size, num_heads)
        self.Wo = BlockDiagonal(input_size, self.hidden_size, num_heads)

        self.Rz = BlockDiagonal(self.hidden_size, self.hidden_size, num_heads)
        self.Ri = BlockDiagonal(self.hidden_size, self.hidden_size, num_heads)
        self.Rf = BlockDiagonal(self.hidden_size, self.hidden_size, num_heads)
        self.Ro = BlockDiagonal(self.hidden_size, self.hidden_size, num_heads)

        if self.use_ode_gate:
            self.ode_fc1 = nn.Linear(input_size + self.hidden_size, self.hidden_size)
            self.ode_fc2 = nn.Linear(self.hidden_size, self.hidden_size)
            self.ode_fc3 = nn.Linear(self.hidden_size, self.hidden_size)
            # 连续时间衰减：时间常数 tau_t = softplus(W_tau h_{t-1} + b_tau) > 0
            self.tau_fc = nn.Linear(self.hidden_size, self.hidden_size)

        self.group_norm = nn.GroupNorm(num_heads, self.hidden_size)
        self.up_proj_left = nn.Linear(self.hidden_size, int(self.hidden_size * proj_factor))
        self.up_proj_right = nn.Linear(self.hidden_size, int(self.hidden_size * proj_factor))
        self.down_proj = nn.Linear(int(self.hidden_size * proj_factor), input_size)

    def forward(self, x, prev_state, dt=None):
        assert x.size(-1) == self.input_size
        h_prev, c_prev, n_prev, m_prev = prev_state
        h_prev = h_prev.to(x.device)
        c_prev = c_prev.to(x.device)
        n_prev = n_prev.to(x.device)
        m_prev = m_prev.to(x.device)

        x_norm = self.layer_norm(x)
        x_conv = F.silu(self.causal_conv(x_norm.unsqueeze(1)).squeeze(1))
        z = torch.tanh(self.Wz(x_norm) + self.Rz(h_prev))

        if self.use_ode_gate:
            ode_input = torch.cat([x_norm, h_prev], dim=-1)
            ode_hidden = F.relu(self.ode_fc1(ode_input))
            ode_hidden = F.relu(self.ode_fc2(ode_hidden))
            o = self.ode_fc3(ode_hidden)
            o = torch.tanh(o)
        else:
            o = torch.sigmoid(self.Wo(x_norm) + self.Ro(h_prev))

        i_tilde = self.Wi(x_conv) + self.Ri(h_prev)
        f_tilde = self.Wf(x_conv) + self.Rf(h_prev)

        if self.use_ode_gate and dt is not None:
            # 事件间隔 Δt（天）驱动的连续时间衰减，对应线性 ODE dc/dt = -c / tau 在
            # [t_{k-1}, t_k] 上的精确解 f_t = exp(-Δt_t / tau_t)；τ 由上一隐状态给出且
            # 在区间内冻结。m_t 仅作数值稳定器（与标准 xLSTM 相同），不改变 f_t 的有效值。
            dt_col = dt.to(device=x.device, dtype=x.dtype).clamp(min=0.0)
            if dt_col.dim() == 0:
                dt_col = dt_col.view(1, 1).expand(x.size(0), 1)
            elif dt_col.dim() == 1:
                dt_col = dt_col.view(-1, 1)
            tau = F.softplus(self.tau_fc(h_prev)) + 1e-6
            log_f = -dt_col / tau
            m_t = torch.max(log_f + m_prev, i_tilde)
            i = torch.exp(i_tilde - m_t)
            f = torch.exp(log_f + m_prev - m_t)
        else:
            m_t = torch.max(f_tilde + m_prev, i_tilde)
            i = torch.exp(i_tilde - m_t)
            f = torch.exp(f_tilde + m_prev - m_t)

        c_t = f * c_prev + i * z
        n_t = f * n_prev + i
        h_t = o * c_t / (n_t + 1e-6)  # 加 eps 防止除零

        output = h_t
        output_norm = self.group_norm(output)
        output_left = self.up_proj_left(output_norm)
        output_right = self.up_proj_right(output_norm)
        output_gated = F.gelu(output_right)
        output = output_left * output_gated
        output = self.down_proj(output)
        final_output = output + x
        return final_output, (h_t, c_t, n_t, m_t)


# ============================================================
# 创新一之二：拓扑记忆 mLSTM（来自 xlstm_12_p.py / xlstm.py，原封不动；
# use_topology_memory=True 时由图特征生成掩码调制 k/v）
# ============================================================
class mLSTMBlock(nn.Module):
    def __init__(self, input_size, head_size, num_heads, proj_factor=2, use_topology_memory=False):
        super(mLSTMBlock, self).__init__()
        self.input_size = input_size
        self.head_size = head_size
        self.hidden_size = head_size * num_heads
        self.num_heads = num_heads
        self.proj_factor = proj_factor
        self.use_topology_memory = use_topology_memory
        assert proj_factor > 0

        self.layer_norm = nn.LayerNorm(input_size)
        self.up_proj_left = nn.Linear(input_size, int(input_size * proj_factor))
        self.up_proj_right = nn.Linear(input_size, self.hidden_size)
        self.down_proj = nn.Linear(self.hidden_size, input_size)

        self.causal_conv = CausalConv1D(1, 1, 4)
        self.skip_connection = nn.Linear(int(input_size * proj_factor), self.hidden_size)

        self.Wq = BlockDiagonal(int(input_size * proj_factor), self.hidden_size, num_heads)
        self.Wk = BlockDiagonal(int(input_size * proj_factor), self.hidden_size, num_heads)
        self.Wv = BlockDiagonal(int(input_size * proj_factor), self.hidden_size, num_heads)
        self.Wi = nn.Linear(int(input_size * proj_factor), self.hidden_size)
        self.Wf = nn.Linear(int(input_size * proj_factor), self.hidden_size)
        self.Wo = nn.Linear(int(input_size * proj_factor), self.hidden_size)

        if self.use_topology_memory:
            self.topo_proj = nn.Linear(input_size, self.hidden_size)
            self.mask_fc = nn.Linear(input_size, self.hidden_size)

        self.group_norm = nn.GroupNorm(num_heads, self.hidden_size)

    def forward(self, x, prev_state, topology=None):
        h_prev, c_prev, n_prev, m_prev = prev_state
        h_prev = h_prev.to(x.device)
        c_prev = c_prev.to(x.device)
        n_prev = n_prev.to(x.device)
        m_prev = m_prev.to(x.device)
        assert x.size(-1) == self.input_size

        x_norm = self.layer_norm(x)
        x_up_left = self.up_proj_left(x_norm)
        x_up_right = self.up_proj_right(x_norm)
        x_conv = F.silu(self.causal_conv(x_up_left.unsqueeze(1)).squeeze(1))
        x_skip = self.skip_connection(x_conv)

        q = self.Wq(x_conv)
        k = self.Wk(x_conv) / (self.head_size ** 0.5)
        v = self.Wv(x_up_left)
        i_tilde = self.Wi(x_conv)
        f_tilde = self.Wf(x_conv)
        o = torch.sigmoid(self.Wo(x_up_left))

        if self.use_topology_memory and topology is not None:
            topo_emb = self.topo_proj(topology)
            mask = torch.sigmoid(self.mask_fc(topology))
            k = k * mask
            v = v * mask

        m_t = torch.max(f_tilde + m_prev, i_tilde)
        i = torch.exp(i_tilde - m_t)
        f = torch.exp(f_tilde + m_prev - m_t)

        c_t = f * c_prev + i * (v * k)
        n_t = f * n_prev + i * k
        h_t = o * (c_t * q) / (torch.max(torch.abs(n_t.T @ q), 1)[0] + 1e-6)  # 加 eps 防止除零
        output = h_t
        output_norm = self.group_norm(output)
        output = output_norm + x_skip
        output = output * F.silu(x_up_right)
        output = self.down_proj(output)
        final_output = output + x
        return final_output, (h_t, c_t, n_t, m_t)


# ============================================================
# 创新二：PT-LSTM (Process Transition LSTM) —— 预测性转移模式记忆
# 三重记忆结构（与 sLSTM 标量记忆 / mLSTM 矩阵外积记忆完全不同）：
#   A. 转移模式库：K 个可学习转移原型，对当前转移 Δx 做余弦软检索
#      —— 对应业务流程中"离散的活动转移模式"
#   B. 模式使用直方图：在概率单纯形上累积各模式的使用频率
#      —— 对应"案例轨迹的进展画像"，其演化即流程阶段推进
#   C. 预测性转移编码：用记忆预测下一步转移，残差 = 实际转移偏离
#      预期模式的程度 —— 对应"等待/异常"等过程动态信号
# 阶段进度 phase 由直方图估计，经零初始化 FiLM 调制读出特征
# （剩余时间主要由"案例所处阶段"决定 —— RTP 任务的先验归纳偏置）。
# 读出最后一层零初始化：初始输出严格恒等、上游梯度严格为 0，
# 主干训练轨迹与纯基线一致，校正随训练自动从恒等生长。
# （来自 xlstm_12_p.py，原封不动）
# ============================================================
class pLSTMBlock(nn.Module):
    def __init__(self, input_size, transition_rank=1, num_patterns=32,
                 use_composition=True, use_tcc=True,
                 use_rank_coupling=True, use_transition_readout=True):
        super(pLSTMBlock, self).__init__()
        self.input_size = input_size
        self.hidden_size = input_size
        # transition_rank 保留仅为兼容旧接口；K = 转移模式库大小
        self.K = max(2, int(num_patterns))
        self.use_composition = use_composition      # 消融：模式使用直方图记忆
        self.use_tcc = use_tcc                      # 消融：累计进度 + phase/FiLM 进度调制
        self.use_rank_coupling = use_rank_coupling  # 消融：预测性转移残差
        self.use_transition_readout = use_transition_readout  # 消融：读出是否激活

        H = input_size
        K = self.K

        # 需要 soft retrieval 的组件（直方图 / phase / 预测残差）任一开启即需模式库
        self.need_patterns = use_composition or use_tcc or use_rank_coupling

        # ---- A. 转移模式库：K 个可学习原型，余弦软检索 ----
        if self.need_patterns:
            self.patterns = nn.Parameter(torch.empty(K, H))
            nn.init.xavier_uniform_(self.patterns)
            self.log_tau = nn.Parameter(torch.zeros(1))  # 检索温度，τ 初始=1
            # 直方图遗忘门：逐模式遗忘率 ρ，bias=+1 → ρ≈0.73，历史与当前并重
            self.W_forget = nn.Linear(2 * H, K)
            nn.init.xavier_uniform_(self.W_forget.weight)
            nn.init.constant_(self.W_forget.bias, 1.0)
            # 模式条件化校正偏置：每种转移模式一个可直接学习的标量时间校正量
            # （零初始化）。梯度一步直达，若数据存在按转移模式的系统性偏差
            # （如某些活动后总是高估/低估剩余时间），此通路直接命中且可解释
            self.pattern_bias = nn.Parameter(torch.zeros(K))

        # ---- 进度估计：由直方图（或当前软分配）估计案例所处阶段 phase∈(0,1) ----
        if self.use_tcc:
            self.W_phase = nn.Linear(K, 1)
            nn.init.xavier_uniform_(self.W_phase.weight)
            nn.init.constant_(self.W_phase.bias, -1.0)  # phase 初始≈0.27（早期阶段）

        # ---- C. 预测性编码：由当前状态+记忆预测下一步转移 ----
        if self.use_rank_coupling:
            self.W_pred = nn.Linear(H + K, H)
            nn.init.xavier_uniform_(self.W_pred.weight)
            nn.init.zeros_(self.W_pred.bias)

        # ---- 转移读出（输入特征由消融开关决定） ----
        # 基础 [x, Δx]；+直方图 hist(K)；+累计进度 cum(H) + 步数进度 s(1)；+预测残差 e(H)；
        # +上一步直达校正 dy_prev(1)
        # 注：不再增加多尺度差分——多 2H 维输入会使 readout 第一层多出约 2H² 权重，
        # 实测触发过拟合（v6.5: 3.2288→3.5226）。该数据集上 PT 侧只能收紧不能放宽
        feat_dim = 2 * H
        if self.use_composition:
            feat_dim += K
        if self.use_tcc:
            feat_dim += H + 1  # cum + 步数进度 s_t = t/(t+1)（纯序数计数，非 Δt）
        if self.use_rank_coupling:
            feat_dim += H
        if self.use_transition_readout:
            feat_dim += 1  # dy_prev：时间连续性先验（RTP 中相邻前缀的剩余时间平滑变化）
        self.norm_in = nn.LayerNorm(feat_dim)
        self.readout = nn.Sequential(
            nn.Linear(feat_dim, 2 * H),
            nn.GELU(),
            nn.Dropout(0.20),  # 保守收紧（v6.3 0.2→0.25）：唯一被验证有效的降 MAE 方向，其它一律不动
        )
        # FiLM 相位调制：γ,β 由 phase 与步数进度生成，零初始化保证初始调制恒等
        if self.use_tcc:
            self.W_film = nn.Linear(5, 2 * feat_dim)  # 输入 [φ, sin2πφ, cos2πφ, φ², s_t]
            nn.init.zeros_(self.W_film.weight)
            nn.init.zeros_(self.W_film.bias)
        # 零初始化读出层：初始 h_pt 严格为 0，保证初始恒等 + 上游梯度严格为 0
        self.W_out = nn.Linear(2 * H, H)
        nn.init.zeros_(self.W_out.weight)
        nn.init.zeros_(self.W_out.bias)
        # ---- 直达预测通路（均零初始化，初始恒等） ----
        # dy 头：单层线性（2H→1，零初始化）——实测非线性 MLP 版本训练 Loss
        #        更低但验证 MAE 更差（过拟合），故保持线性；
        #        "转移模式 -> 剩余时间校正"拥有直达预测的梯度路径
        # aux 头：辅助监督，训练时以 λ·L1(aux, y) 迫使转移记忆
        #        （模式库/直方图/进度）直接编码时间信息；评估不使用
        self.W_dy = nn.Linear(2 * H, 1)
        nn.init.zeros_(self.W_dy.weight)
        nn.init.zeros_(self.W_dy.bias)
        self.W_aux = nn.Linear(2 * H, 1)
        nn.init.zeros_(self.W_aux.weight)
        nn.init.zeros_(self.W_aux.bias)

    def init_state(self, batch_size, device):
        # None 哨兵表示序列起点：Δx=0、直方图=均匀先验、预测=0、进度=0
        return None

    def forward(self, x, prev_state):
        B, H = x.shape
        K = self.K

        if prev_state is None:
            x_prev = x
            hist_prev = torch.full((B, K), 1.0 / K, device=x.device)  # 均匀先验
            pred_prev = torch.zeros(B, H, device=x.device)
            cum_prev = torch.zeros(B, H, device=x.device)
            step_prev = torch.zeros(B, 1, device=x.device)
            dy_prev = torch.zeros(B, 1, device=x.device)
        else:
            x_prev, hist_prev, pred_prev, cum_prev, step_prev, dy_prev = prev_state
            x_prev = x_prev.to(x.device)
            hist_prev = hist_prev.to(x.device)
            pred_prev = pred_prev.to(x.device)
            cum_prev = cum_prev.to(x.device)
            step_prev = step_prev.to(x.device)
            dy_prev = dy_prev.to(x.device)

        # ---- 0. 转移提取（精确、无参数） + 步数进度（纯序数计数，非 Δt） ----
        delta_x = x - x_prev
        step_t = step_prev + 1.0
        s_feat = step_t / (step_t + 1.0)  # ∈ [0.5, 1)，单调刻画"案例进行到第几步"

        # ---- A. 转移模式库软检索：w = softmax(cos(Δx, 原型)/τ) ----
        if self.need_patterns:
            d_norm = F.normalize(delta_x, dim=-1)
            p_norm = F.normalize(self.patterns, dim=-1)
            tau = torch.exp(self.log_tau).clamp(min=0.10, max=10.0)
            w = torch.softmax(d_norm @ p_norm.T / tau, dim=-1)  # (B,K)

        # ---- B. 模式使用直方图：hist = ρ·hist_prev + (1-ρ)·w（单纯形上凸组合） ----
        if self.use_composition:
            rho = torch.sigmoid(self.W_forget(torch.cat([x, delta_x], dim=-1)))
            hist_t = rho * hist_prev + (1.0 - rho) * w
            hist_feat = hist_t
        else:
            hist_t = hist_prev
            hist_feat = w if self.need_patterns else torch.zeros(B, K, device=x.device)

        # ---- 进度累积：cum = cum_prev + Δx（已发生转移的总变化） ----
        if self.use_tcc:
            cum_t = cum_prev + delta_x
        else:
            cum_t = cum_prev

        # ---- C. 预测性转移残差：e = tanh(Δx_t − Δx̂_{t-1})，等待/异常信号 ----
        if self.use_rank_coupling:
            pred_t = self.W_pred(torch.cat([x, hist_feat], dim=-1))
            e_t = torch.tanh(delta_x - pred_prev)
        else:
            pred_t = torch.zeros(B, H, device=x.device)
            e_t = torch.zeros(B, H, device=x.device)

        # ---- 阶段进度估计：phase = σ(W_φ·直方图) ∈ (0,1) ----
        if self.use_tcc:
            phase = torch.sigmoid(self.W_phase(hist_feat))  # (B,1)

        # ---- 转移读出（零初始化残差 + FiLM 相位调制） ----
        if self.use_transition_readout:
            feats = [x, delta_x, dy_prev]  # dy_prev: 上一步校正（时间连续性先验，仅 1 维）
            if self.use_composition:
                feats.append(hist_t)
            if self.use_tcc:
                feats.append(cum_t)
                feats.append(s_feat)
            if self.use_rank_coupling:
                feats.append(e_t)
            z = self.norm_in(torch.cat(feats, dim=-1))
            if self.use_tcc:
                pf = torch.cat([phase,
                                torch.sin(2 * np.pi * phase),
                                torch.cos(2 * np.pi * phase),
                                phase * phase,
                                s_feat], dim=-1)  # (B,5)
                gamma, beta = self.W_film(pf).chunk(2, dim=-1)
                z = z * (1.0 + gamma) + beta  # 零初始化 → 初始恒等调制
            h = self.readout(z)
            h_pt = self.W_out(h)  # 初始严格为 0
            # 直达预测通路：转移记忆特征 h -> 标量时间校正 / 辅助预测（初始均为 0）
            if self.need_patterns:
                # 模式条件化校正（MoE）：按当前转移模式软分配直接查表校正量，
                # 与 MLP 通路互补——系统性"模式偏差"无需经过特征变换即可命中
                moe_dy = (w * self.pattern_bias.unsqueeze(0)).sum(dim=-1, keepdim=True)  # (B,1)
            else:
                moe_dy = torch.zeros(B, 1, device=x.device, dtype=x.dtype)
            dy_t = moe_dy + self.W_dy(h)   # (B,1) 直达时间校正（线性，零初始化）
            aux_t = self.W_aux(h) # (B,1) 仅训练期辅助监督
        else:
            h_pt = torch.zeros(B, H, device=x.device, dtype=x.dtype)
            dy_t = torch.zeros(B, 1, device=x.device, dtype=x.dtype)
            aux_t = torch.zeros(B, 1, device=x.device, dtype=x.dtype)

        final_output = torch.nan_to_num(x + h_pt, nan=0.0, posinf=1e4, neginf=-1e4)
        return final_output, (x, hist_t, pred_t, cum_t, step_t, dy_t), (dy_t, aux_t)


# ============================================================
# xLSTM：支持 's' / 'm' / 'p' 三种层，严格串行
# （来自 xlstm_12_p.py，原封不动：s/m 传 (h,c,n,m) 状态，p 传六元组状态，
#   'm' 层在 use_topology_memory=True 时接收逐时间步的 topology 输入）
# ============================================================
class xLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, xlstm_features=['s', 'm'],
                 use_ode_gate=False, use_topology_memory=False, batch_first=False,
                 proj_factor_slstm=2, proj_factor_mlstm=2,
                 transition_rank=1, num_patterns=32, use_composition=True, use_tcc=True,
                 use_rank_coupling=True, use_transition_readout=True):
        super(xLSTM, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.xlstm_features = xlstm_features
        self.use_ode_gate = use_ode_gate
        self.use_topology_memory = use_topology_memory
        self.batch_first = batch_first

        self.head_size = 4
        self.num_heads = hidden_size // self.head_size

        self.layers = nn.ModuleList()
        for layer_type in xlstm_features:
            if layer_type == 's':
                layer = sLSTMBlock(input_size, self.head_size, self.num_heads, proj_factor_slstm, use_ode_gate)
            elif layer_type == 'm':
                layer = mLSTMBlock(input_size, self.head_size, self.num_heads, proj_factor_mlstm, use_topology_memory)
            elif layer_type == 'p':
                layer = pLSTMBlock(input_size, transition_rank=transition_rank,
                                   num_patterns=num_patterns,
                                   use_composition=use_composition, use_tcc=use_tcc,
                                   use_rank_coupling=use_rank_coupling,
                                   use_transition_readout=use_transition_readout)
            else:
                raise ValueError(f"Invalid layer type: {layer_type}. Choose 's', 'm', or 'p'.")
            self.layers.append(layer)

    def forward(self, x, times=None, topology=None, state=None):
        assert x.ndim == 3
        if self.batch_first:
            x = x.transpose(0, 1)
        seq_len, batch_size, _ = x.size()
        # 逐事件时间间隔 Δt：batch_first=True 时为 (B,T)，否则 (T,B)
        times_seq = None
        if times is not None:
            times_seq = times.to(x.device)
            if self.batch_first:
                times_seq = times_seq.transpose(0, 1)

        # 初始化每层状态（异构：s/m 用 (h,c,n,m)，p 用 (x_prev,hist,pred,cum,step,dy_prev)）
        if state is None:
            states = []
            for layer_type, layer in zip(self.xlstm_features, self.layers):
                if layer_type == 'p':
                    states.append(layer.init_state(batch_size, x.device))
                else:
                    states.append((
                        torch.zeros(batch_size, self.hidden_size, device=x.device),
                        torch.zeros(batch_size, self.hidden_size, device=x.device),
                        torch.zeros(batch_size, self.hidden_size, device=x.device),
                        torch.zeros(batch_size, self.hidden_size, device=x.device),
                    ))
        else:
            states = list(state)

        output = []
        dy_steps = []   # 每时间步 p 层直达时间校正（多 p 层时求和）
        aux_steps = []  # 每时间步 p 层辅助监督预测
        for t in range(seq_len):
            x_t = x[t]
            dt_t = times_seq[t] if times_seq is not None else None
            dy_sum, aux_sum = None, None
            for layer_idx, (layer_type, layer) in enumerate(zip(self.xlstm_features, self.layers)):
                if layer_type == 'm' and self.use_topology_memory and topology is not None:
                    if topology.ndim == 3:
                        topo_t = topology[:, t, :] if self.batch_first else topology[t, :, :]
                    else:
                        topo_t = topology
                    x_t, new_state = layer(x_t, states[layer_idx], topo_t)
                elif layer_type == 'p':
                    x_t, new_state, (dy_t, aux_t) = layer(x_t, states[layer_idx])
                    dy_sum = dy_t if dy_sum is None else dy_sum + dy_t
                    aux_sum = aux_t if aux_sum is None else aux_sum + aux_t
                elif layer_type == 's':
                    x_t, new_state = layer(x_t, states[layer_idx], dt_t)
                else:
                    x_t, new_state = layer(x_t, states[layer_idx])
                states[layer_idx] = new_state
            output.append(x_t)
            if dy_sum is not None:
                dy_steps.append(dy_sum)
                aux_steps.append(aux_sum)

        output = torch.stack(output)
        if self.batch_first:
            output = output.transpose(0, 1)

        # extras：仅当含 p 层时非空；dy/aux 均为 (B,T,1)，与输出序列对齐
        extras = None
        if len(dy_steps) > 0:
            dy_seq = torch.stack(dy_steps, dim=1)   # (B,T,1)
            aux_seq = torch.stack(aux_steps, dim=1) # (B,T,1)
            extras = {'dy': dy_seq, 'aux': aux_seq}
        return output, states, extras


# ============================================================
# 全创新点融合模型 XLSTMFull
# = transformer_xlstm_hybrid.py 的整体管线（特征投影 -> Transformer -> xLSTM -> 输出）
# + xlstm_full_innovation.py 的属性/图拆分与拓扑接线（ST_xLSTM_Model 同源）
# + 创新一启用：s 层 ODE 门控、m 层拓扑记忆（topology = graph_proj(图特征)）
# + 创新二启用：p 层 PT-LSTM 及其直达时间校正 dy / 辅助监督 aux
# 三个循环层均逐时间步维护状态；forward 额外返回各层最终状态
# ============================================================
class XLSTMFull(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, data, type, xlstm_layers=['s','m','p'], device=None,
                 transition_rank=1, num_patterns=32, use_composition=True, use_tcc=True,
                 use_rank_coupling=True, use_transition_readout=True,
                 use_ode_gate=True, use_topology_memory=True, attr_dim=None):
        super(XLSTMFull, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.type = type
        self.xlstm_layers = xlstm_layers

        # 设备选择
        self.device = device or torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        if type == 2:  # 回归任务
            output_size = 1
        else:  # 分类任务
            output_size = 2

        # 0. 属性/图特征维度解耦（来自 xlstm_full_innovation.py 的 ST_xLSTM_Model）：
        #    前一半为属性特征，后一半为图特征；图特征经 graph_proj 投影后
        #    作为拓扑记忆 mLSTM 的 topology 输入
        # attr_dim 显式传入时按 [属性列 ‖ 图嵌入] 的真实划分；缺省保持旧约定（对半拆分）
        if attr_dim is not None:
            self.attr_dim = int(attr_dim)
            assert 0 < self.attr_dim < input_size, "attr_dim 必须在 (0, input_size) 内"
        else:
            self.attr_dim = input_size // 2
        self.graph_dim = input_size - self.attr_dim
        self.attr_proj = nn.Linear(self.attr_dim, hidden_size).to(self.device)
        self.graph_proj = nn.Linear(self.graph_dim, hidden_size).to(self.device)

        # 1. 特征投影层 - 简化设计，避免信息丢失（来自 transformer_xlstm_hybrid.py）
        self.feature_projection = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1)
        ).to(self.device)

        # 2. Transformer编码器 - 只使用1层，降低复杂度（来自 transformer_xlstm_hybrid.py）
        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=hidden_size // 8,
                dim_feedforward=hidden_size * 2,
                dropout=0.1,
                batch_first=True
            ),
            num_layers=1
        ).to(self.device)

        # 3. xLSTM层 - 支持 's'/'m'/'p'，严格串行（均维护状态）：
        #    创新一：use_ode_gate=True（s 层 ODE 门控）、use_topology_memory=True（m 层拓扑记忆）
        #    创新二：'p' 层 PT-LSTM
        self.xlstm = xLSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            xlstm_features=xlstm_layers,
            use_ode_gate=use_ode_gate,
            use_topology_memory=use_topology_memory,
            batch_first=True,
            transition_rank=transition_rank,
            num_patterns=num_patterns,
            use_composition=use_composition,
            use_tcc=use_tcc,
            use_rank_coupling=use_rank_coupling,
            use_transition_readout=use_transition_readout,
        ).to(self.device)

        # 4. 输出层 - 简化设计（来自 transformer_xlstm_hybrid.py）
        self.output = nn.Sequential(
            nn.Linear(hidden_size, output_size)
        ).to(self.device)

        # 5. 初始化权重 - 与Transformer模型保持一致（跳过 pLSTMBlock 的精心初始化）
        self._initialize_weights()

    def _initialize_weights(self):
        # pLSTMBlock 内部自带精心设计的初始化（零初始化读出 W_out 等），
        # 必须整体跳过其所有子模块，否则 xavier 会覆盖零初始化、初始恒等失效
        pt_modules = set()
        for m in self.modules():
            if isinstance(m, pLSTMBlock):
                for sub in m.modules():
                    pt_modules.add(id(sub))
        for m in self.modules():
            if id(m) in pt_modules:
                continue
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x, data, times=None):
        # 确保输入在正确的设备上
        x = x.to(self.device)

        # 1. 属性/图特征拆分与映射（创新一拓扑记忆的输入来源）
        X_attr = x[:, :, :self.attr_dim]
        E_graph = x[:, :, self.attr_dim:]
        x_mapped = self.attr_proj(X_attr)
        # 确保 E_graph 的维度与 x_mapped 相同（与 ST_xLSTM_Model 一致）
        if E_graph is not None and E_graph.shape[-1] != x_mapped.shape[-1]:
            E_graph = self.graph_proj(E_graph)

        # 2. 基础特征融合 + 特征投影
        x_base = x_mapped + E_graph if E_graph.shape == x_mapped.shape else x_mapped
        projected = self.feature_projection(x_base)

        # 3. Transformer编码 - 捕获长距离依赖（来自 transformer_xlstm_hybrid.py）
        transformer_out = self.transformer_encoder(projected)

        # 4. 串行 xLSTM 编码 - 捕获时序依赖（均维护状态）：
        #    ODE-sLSTM（创新一） -> Topo-mLSTM（创新一，topology=投影后的图特征）
        #    -> PT-LSTM（创新二，extras 含 dy 校正与 aux 辅助预测）
        xlstm_out, states, extras = self.xlstm(transformer_out, times=times, topology=E_graph)

        # 5. 直接输出 - 简化设计（数值兜底，防止 NaN/Inf 传播）
        output = self.output(xlstm_out)

        # 6. PT-LSTM 直达时间校正：dy 由转移记忆直接生成，零初始化保证
        #    初始严格恒等（不改变主干输出），随训练生长为转移驱动的时间校正
        aux = None
        if extras is not None:
            output = output + extras['dy']       # (B,T,1)
            aux = extras['aux']                  # (B,T,1) 仅训练期辅助监督
        output = torch.nan_to_num(output, nan=0.0, posinf=1e6, neginf=-1e6)

        # 确保输出形状与目标匹配
        if output.dim() == 3:
            pass
        elif output.dim() == 2:
            output = output.unsqueeze(-1)

        # 返回：[预测], xLSTM 输出, 辅助监督, 各层最终状态（可解释性分析用）
        return [output], xlstm_out, aux, states


# 测试指标计算函数（来自 xlstm_12_p.py，原封不动；res[0] 兼容任意长度返回元组）
def TestMetric(X_Test, Y_Test, rnn, type, data, flag, input_size, device=None, DT_Test=None):
    eval_loss = 0
    loss_func = nn.L1Loss()
    pred_y = []
    true_y = []
    predictions = []

    dev = next(rnn.parameters()).device if next(rnn.parameters(), None) is not None else torch.device('cpu')
    loss_func = loss_func.to(dev)

    Metric = []

    if type == 2:  # 回归任务
        loop_range = 1

        for i in range(loop_range):
            for idx_ev, (x, y) in enumerate(zip(X_Test, Y_Test)):
                x = x.to(dev, non_blocking=True)
                y = y.to(dev, non_blocking=True)
                dt_ev = None
                if DT_Test is not None:
                    dt_ev = DT_Test[idx_ev].to(dev, non_blocking=True)

                res = rnn(x, data, times=dt_ev)
                output = res[0]  # 兼容 2/3/4 元组返回；评估只用主输出（辅助头不参与）

                if isinstance(output, list):
                    prediction = output[0]
                else:
                    prediction = output

                if prediction.dim() == 3 and prediction.size(2) == 1:
                    prediction = prediction.squeeze(2)
                if y.dim() == 3 and y.size(2) == 1:
                    y = y.squeeze(2)

                loss = loss_func(prediction, y)
                eval_loss += loss.item()

                y_cpu = y.cpu().numpy()
                pred_cpu = prediction.detach().cpu().numpy()

                if not np.isnan(y_cpu).any() and not np.isnan(pred_cpu).any():
                    y_list = y_cpu.flatten().tolist()
                    pred_list = pred_cpu.flatten().tolist()

                    true_y.extend(y_list)
                    pred_y.extend(pred_list)

                    for batch_idx in range(len(y_cpu)):
                        seq_len = len(y_cpu[batch_idx])
                        for step_idx in range(seq_len):
                            predictions.append({
                                'true_time': y_cpu[batch_idx][step_idx],
                                'pred_time': pred_cpu[batch_idx][step_idx],
                                'prefix_length': step_idx + 1
                            })

            if len(true_y) > 0 and len(pred_y) > 0:
                mae = mean_absolute_error(true_y, pred_y)
                mse = mean_squared_error(true_y, pred_y)
                Metric.append([mae, mse])
            else:
                Metric.append([float('inf'), float('inf')])  # 无有效预测时返回 inf，不会被误记为最优

    return Metric, eval_loss, predictions


# 训练函数（来自 xlstm_12_p.py；仅模型类换成 XLSTMFull，新增创新一开关形参）
def LSTMNewTwo(Train, Test_X, Test_Y, epoch, type, input_size=2, hidden_size=32, num_layers=1,
               xlstm_layers=['s','m'], method=None, data=None, display=0, device=None, lr=0.001,
               transition_rank=1, num_patterns=32, use_composition=True, use_tcc=True,
               use_rank_coupling=True, use_transition_readout=True, aux_weight=0.3,
               use_ode_gate=True, use_topology_memory=True, Val_X=None, Val_Y=None,
               Val_DT=None, Test_DT=None, attr_dim=None):
    if device is None:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    model = XLSTMFull(input_size, hidden_size, num_layers, data, type,
                      xlstm_layers=xlstm_layers, device=device,
                      transition_rank=transition_rank, num_patterns=num_patterns,
                      use_composition=use_composition,
                      use_tcc=use_tcc, use_rank_coupling=use_rank_coupling,
                      use_transition_readout=use_transition_readout,
                      use_ode_gate=use_ode_gate, use_topology_memory=use_topology_memory,
                      attr_dim=attr_dim)
    model = model.to(device)

    # 参数分组：PT 块全程参与训练（不做人工冻结）。
    # 零初始化读出 W_out 已在数学上保证：初始输出严格恒等、上游主干梯度严格为 0，
    # 因此主干训练轨迹与纯基线完全一致；PT 校正随 W_out 从 0 平滑生长而自动介入，
    # "何时起作用、起多大作用"完全由数据决定
    pt_ids = set()
    for layer in model.xlstm.layers:
        if isinstance(layer, pLSTMBlock):
            for p in layer.parameters():
                pt_ids.add(id(p))
    pt_params = [p for p in model.parameters() if id(p) in pt_ids]
    other_params = [p for p in model.parameters() if id(p) not in pt_ids]

    # PT 组不做 weight decay（零初始化权重若被衰减会始终拉回 0，阻碍校正生长）
    optimizer_groups = [{'params': other_params}]
    if pt_params:
        optimizer_groups.append({'params': pt_params, 'weight_decay': 0.0})

    optimizer = torch.optim.AdamW(
        optimizer_groups,
        lr=lr,
        weight_decay=0.0001,
        betas=(0.9, 0.95)
    )

    loss_func = nn.L1Loss()

    max_lr = lr * 3
    scheduler_max_lr = [max_lr, max_lr] if pt_params else max_lr
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=scheduler_max_lr,
        total_steps=epoch * len(Train),
        pct_start=0.1,
        anneal_strategy='cos',
        div_factor=10,
        final_div_factor=100,
        three_phase=False
    )

    best_mae = float('inf')
    best_mse = float('inf')
    best_model_state = None
    best_epoch = 0

    # ---- 选轮 / 早停所用集合 ----
    # 传入独立的 Val_X/Val_Y 时，逐轮评估、best 选择、EMA 比较、早停全部只在验证集上做；
    # 测试集 Test_X/Test_Y 仅在训练结束后评估一次，不参与任何选择（避免测试集选轮泄露）。
    _use_val = (Val_X is not None) and (Val_Y is not None)
    _Eval_X, _Eval_Y = (Val_X, Val_Y) if _use_val else (Test_X, Test_Y)
    _Eval_DT = Val_DT if _use_val else Test_DT
    _eval_tag = "VAL" if _use_val else "TEST"
    print(f"[protocol] selection set = {_eval_tag} "
          f"({'held-out validation; test evaluated once at the end' if _use_val else 'WARNING: test set used for model selection'})",
          flush=True)
    # ---- 早停（patience）----
    # 0 或负数 = 关闭。默认 25 = 零损失也基本不触发（2026-11-01 复核后回退到此值）。
    # 依据（results/logs/ 全部历史曲线离线回溯，见 _simulate_earlystop2.py / _simulate_p15.py）：
    #   patience=15  → 平均省 21.6% 时间，但**最大 MAE 损失 22.88%**（BPIC2015_1 停在第 68 轮）
    #   patience=20  → 平均省  7.2% 时间，最大 MAE 损失 14.99%
    #   patience>=25 → 省 0%、损失 0%（历史曲线上最大间隔 39 轮 > 25，但结合实际 epoch 不触发）
    # ⚠️ 曾把损失比例 0.2288 误读成 0.23%（实为 22.88%）。本机 OneCycleLR 按 100 轮排退火，
    #    在第 66~68 轮截断会把未完成退火的半收敛权重当成最终结果，代价是十几个百分点，
    #    论文表格数值会明显变差，且与 seed 42 不再可比。故维持 25。
    # ⚠️ 若确实要省时间，正确做法是减小 EPOCH（让 OneCycleLR 重新排满退火），
    #    而不是中途截断；任何招致提前终止的设置，事后都须在汇总里标注预算不等价。
    import os as _es_os
    # NO_SELECT=1：不做任何选轮/早停，训练满 epoch 后直接取最后一轮权重，测试集只评一次
    _no_select = _es_os.environ.get("NO_SELECT", "0") == "1"
    _patience = 0 if _no_select else int(_es_os.environ.get("EARLY_STOP_PATIENCE", "25"))
    _no_improve = 0


    # 权重 EMA：逐 epoch 指数滑动平均。只维护一份评估用权重副本，
    # 不参与训练（不改变梯度/lr/loss）——用于平滑 OneCycleLR 尾段的
    # 权重震荡，降低逐 epoch 评估噪声，best 选择在 raw 与 EMA 之间取较优
    ema_state = None
    ema_decay = 0.98


    # 只有显式传入 CKPT_PATH 才启用，未启用时本文件行为与改动前逐字节等价。
    # 打包内容 = 模型权重 + 优化器动量 + lr 调度器已走步数 + 轮次游标 +
    #            best 记录 + EMA 副本 + 早停计数 + 随机数发生器状态（8 项全存才等价）。
    _ckpt_path = _es_os.environ.get("CKPT_PATH", "").strip()
    _stop_file = _es_os.environ.get("STOP_FILE", "").strip()
    _ckpt_every = int(_es_os.environ.get("CKPT_EVERY", "5"))
    # 历史快照（默认关闭）：CKPT_HISTORY=1 时，每写一次断点额外留一份带轮次号的
    # 不可变副本，供 _night_ctl.py 回档。关闭时行为与改动前逐字节等价。
    _ckpt_history = _es_os.environ.get("CKPT_HISTORY", "0").strip() == "1"
    _ckpt_keep = int(_es_os.environ.get("CKPT_HISTORY_KEEP", "8"))
    _resumed_from = 0
    _paused = False

    def _save_snapshot(done_epochs, why, target_ep, n_batches):
        """把刚写好的断点另存为带轮次号的副本，供回档；失败绝不影响主断点。"""
        try:
            import shutil as _shutil
            import json as _json
            import time as _time
            _root = _es_os.path.dirname(_es_os.path.dirname(_ckpt_path))
            _name = _es_os.path.splitext(_es_os.path.basename(_ckpt_path))[0]
            _hdir = _es_os.path.join(_root, "ckpt_history_full", _name)
            _es_os.makedirs(_hdir, exist_ok=True)
            _stamp = _time.strftime("%Y%m%d_%H%M%S")
            _snap = _es_os.path.join(_hdir, "ep%04d_%s.pt" % (int(done_epochs), _stamp))
            _stmp = _snap + ".tmp"
            _shutil.copyfile(_ckpt_path, _stmp)
            _es_os.replace(_stmp, _snap)
            with open(_es_os.path.join(_hdir, "index.jsonl"), "a", encoding="utf-8") as _f:
                _f.write(_json.dumps({
                    "epoch": int(done_epochs), "why": why,
                    "target_epoch": int(target_ep), "n_batches": int(n_batches),
                    "file": _es_os.path.basename(_snap), "ts": _stamp,
                    "size_mb": round(_es_os.path.getsize(_snap) / 1048576.0, 2),
                }, ensure_ascii=False) + "\n")
            # 只保留最近 KEEP 份；磁盘仅剩 25G，避免无限增长
            if _ckpt_keep > 0:
                _all = sorted(p for p in _es_os.listdir(_hdir) if p.endswith(".pt"))
                for _old in _all[:-_ckpt_keep]:
                    try:
                        _es_os.remove(_es_os.path.join(_hdir, _old))
                    except OSError:
                        pass
            print("[snapshot] ep %s -> %s" % (done_epochs, _snap), flush=True)
        except Exception as _e:
            print("[snapshot] failed (不影响主断点): %s" % _e, flush=True)

    def _save_ckpt(done_epochs, why):
        """写断点。先写 .tmp 再原子替换，避免写一半被杀导致断点损坏。"""
        if not _ckpt_path:
            return
        import random as _rmod
        try:
            _dir = _es_os.path.dirname(_ckpt_path)
            if _dir:
                _es_os.makedirs(_dir, exist_ok=True)
            payload = {
                "epoch": int(done_epochs),
                "target_epoch": int(epoch),      # 续跑时必须与本次 epoch 一致
                "n_batches": int(len(Train)),    # 变了会导致 OneCycleLR 步数错位
                "model": {k: v.detach().clone() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_mae": float(best_mae), "best_mse": float(best_mse),
                "best_epoch": int(best_epoch),
                "best_model_state": None if best_model_state is None
                    else {k: v.detach().clone() for k, v in best_model_state.items()},
                "ema_state": None if ema_state is None
                    else {k: v.detach().clone() for k, v in ema_state.items()},
                "no_improve": int(_no_improve),
                "rng": {
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "numpy": np.random.get_state(),
                    "py": _rmod.getstate(),
                },
            }
            _tmp = _ckpt_path + ".tmp"
            torch.save(payload, _tmp)
            _es_os.replace(_tmp, _ckpt_path)
            print(f"[ckpt] saved at epoch {done_epochs} ({why}) -> {_ckpt_path}", flush=True)
            if _ckpt_history:
                _save_snapshot(done_epochs, why, int(epoch), int(len(Train)))
        except Exception as _e:
            print(f"[ckpt] save failed: {_e}", flush=True)

    if _ckpt_path and _es_os.path.exists(_ckpt_path):
        try:
            import copy as _copy
            import random as _rmod
            try:
                _ck = torch.load(_ckpt_path, map_location=device, weights_only=False)
            except TypeError:
                _ck = torch.load(_ckpt_path, map_location=device)
            # ① 结构性校验：断点与本轮的 epoch 数 / batch 数不一致会让 OneCycleLR
            #    的 total_steps 错位（报 "Tried to step N times"），此时拒绝续跑
            if int(_ck.get("target_epoch", epoch)) != int(epoch) \
                    or int(_ck.get("n_batches", len(Train))) != int(len(Train)):
                raise ValueError(
                    "断点配置不符（断点 target_epoch=%s, n_batches=%s；本次 epoch=%s, len(Train)=%s）"
                    % (_ck.get("target_epoch"), _ck.get("n_batches"), epoch, len(Train)))
            # ② 回滚点：任何一步失败都必须整体还原，绝不能出现
            #    「模型权重已换、优化器没换」这种半加载状态
            _prev_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            _prev_opt = _copy.deepcopy(optimizer.state_dict())
            _prev_sch = _copy.deepcopy(scheduler.state_dict())
            _prev_trng = torch.get_rng_state().clone()
            _prev_crng = _copy.deepcopy(torch.cuda.get_rng_state_all()) \
                if torch.cuda.is_available() else None
            _prev_nprng = np.random.get_state()
            _prev_pyrng = _rmod.getstate()
            try:
                model.load_state_dict(_ck["model"])
                optimizer.load_state_dict(_ck["optimizer"])
                scheduler.load_state_dict(_ck["scheduler"])
                _r = _ck.get("rng") or {}
                # ③ set_rng_state 只认 CPU 上的 ByteTensor，map_location 可能把
                #    它搬到 GPU，这里显式搬回来并还原 dtype
                if _r.get("torch") is not None:
                    torch.set_rng_state(_r["torch"].to("cpu").to(torch.uint8).clone())
                if _r.get("cuda") is not None and torch.cuda.is_available():
                    # 注意：torch.cuda.set_rng_state_all 也要求 CPU 上的 ByteTensor，
                    # 传 CUDA tensor 会报 "RNG state must be a torch.ByteTensor"
                    torch.cuda.set_rng_state_all(
                        [t.to("cpu").to(torch.uint8).clone() for t in _r["cuda"]])
                if _r.get("numpy") is not None:
                    np.random.set_state(_r["numpy"])
                if _r.get("py") is not None:
                    _rmod.setstate(_r["py"])
            except Exception:
                model.load_state_dict(_prev_sd)
                optimizer.load_state_dict(_prev_opt)
                scheduler.load_state_dict(_prev_sch)
                torch.set_rng_state(_prev_trng)
                if _prev_crng is not None:
                    torch.cuda.set_rng_state_all(_prev_crng)
                np.random.set_state(_prev_nprng)
                _rmod.setstate(_prev_pyrng)
                raise
            best_mae = float(_ck["best_mae"])
            best_mse = float(_ck["best_mse"])
            best_epoch = int(_ck["best_epoch"])
            best_model_state = _ck["best_model_state"]
            ema_state = _ck["ema_state"]
            _no_improve = int(_ck.get("no_improve", 0))
            _resumed_from = int(_ck["epoch"])
            print(f"[resume] 已加载断点 {_ckpt_path}：已完成 {_resumed_from} 轮，"
                  f"best MAE {best_mae:.6f} @ epoch {best_epoch}", flush=True)
        except Exception as _e:
            print(f"[resume] 加载失败({_e})，已完整回滚，本次从头训练", flush=True)
            _resumed_from = 0


    print(f"\n=== 开始训练全创新融合模型 Transformer+ODE-sLSTM+Topo-mLSTM+PT-LSTM ===")
    print(f"设备: {device}")
    print(f"层配置: {xlstm_layers} | 创新一 ODE门控={use_ode_gate} 拓扑记忆={use_topology_memory}")
    print(f"模型结构: {model}")
    print("==============================")

    for epoch_idx in range(_resumed_from, epoch):
        start_time = time.time()
        model.train()

        running_loss = 0.0
        valid_batches = 0

        for batch in Train:
            dt_batch = None
            if isinstance(batch, (tuple, list)):
                if len(batch) == 4:
                    x, y, _, dt_batch = batch
                elif len(batch) == 3:
                    x, y, _ = batch
                elif len(batch) == 2:
                    x, y = batch
                else:
                    continue
            else:
                continue

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if dt_batch is not None:
                dt_batch = dt_batch.to(device, non_blocking=True)

            res = model(x, data, times=dt_batch)
            output = res[0]
            # 辅助监督（仅含 p 层时存在）：迫使 PT 转移记忆直接编码时间信息
            aux = res[2] if len(res) > 2 else None

            if isinstance(output, list):
                out = output[0]
            else:
                out = output

            if out.dim() == 3:
                out_reshaped = out
            elif out.dim() == 2:
                out_reshaped = out.unsqueeze(2)
            else:
                continue

            if y.dim() == 3:
                y_reshaped = y
            elif y.dim() == 2:
                y_reshaped = y.unsqueeze(2)
            else:
                continue

            loss = loss_func(out_reshaped, y_reshaped)
            # 辅助监督项：λ·L1(aux, y)，零初始化辅助头保证初始不干扰主损失
            if aux is not None and aux_weight > 0:
                loss = loss + aux_weight * loss_func(aux, y_reshaped)

            # 关键：loss 非有限时绝不反向传播，否则会把所有参数变成 NaN
            if not torch.isfinite(loss):
                continue

            optimizer.zero_grad()
            loss.backward()

            # 梯度非有限时跳过本次更新
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            skip_update = False
            for p in model.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    skip_update = True
                    break
            if skip_update:
                continue

            optimizer.step()
            if scheduler.last_epoch < getattr(scheduler, "total_steps", 1 << 30):
                scheduler.step()

            running_loss += loss.item()
            valid_batches += 1

        avg_loss = running_loss / valid_batches if valid_batches > 0 else 0.0

        model.eval()
        # 1) 更新 EMA（逐 epoch，仅浮点权重；EMA 副本不参与训练）
        with torch.no_grad():
            sd = model.state_dict()
            if ema_state is None:
                ema_state = {k: v.detach().clone() for k, v in sd.items()}
            else:
                for k, v in sd.items():
                    if v.dtype.is_floating_point:
                        ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)

        # 2) raw 权重评估（选择集：VAL 或 TEST）
        with torch.no_grad():
            metric, _, _ = TestMetric(_Eval_X, _Eval_Y, model, type, data, 1, input_size, device=device, DT_Test=_Eval_DT)
            if len(metric) > 0:
                epoch_mae, epoch_mse = metric[-1]
            else:
                epoch_mae, epoch_mse = float('inf'), float('inf')

        # 3) EMA 权重评估（临时加载 → 评估 → 恢复 raw）
        ema_mae, ema_mse = float('inf'), float('inf')
        raw_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_state)
        with torch.no_grad():
            metric_e, _, _ = TestMetric(_Eval_X, _Eval_Y, model, type, data, 1, input_size, device=device, DT_Test=_Eval_DT)
            if len(metric_e) > 0:
                ema_mae, ema_mse = metric_e[-1]
        model.load_state_dict(raw_state)

        # 4) best 选择：raw 与 EMA 取较优（快照 clone，避免后续原地更新污染）
        use_ema = ema_mae < epoch_mae
        if use_ema:
            epoch_mae, epoch_mse = ema_mae, ema_mse

        if epoch_mae < best_mae:
            best_mae = epoch_mae
            best_mse = epoch_mse
            best_epoch = epoch_idx + 1
            src = ema_state if use_ema else raw_state
            best_model_state = {k: v.clone() for k, v in src.items()}
            print(f"Best MAE improved: {best_mae:.6f} at epoch {best_epoch}{' [EMA]' if use_ema else ''}")
            _no_improve = 0
        else:
            _no_improve += 1

        # 打印详细信息
        current_lr = optimizer.param_groups[0]['lr']
        epoch_time = time.time() - start_time
        print(f"Epoch {epoch_idx+1}/{epoch} | {_eval_tag} MAE: {epoch_mae:.6f} | MSE: {epoch_mse:.6f} | Loss: {avg_loss:.6f} | LR: {current_lr:.6f} | Time: {epoch_time:.2f}s{' [EMA]' if use_ema else ''}", flush=True)

        if _patience > 0 and _no_improve >= _patience:
            print(f"[early stop] {_no_improve} epochs without improvement; "
                  f"stop at epoch {epoch_idx+1} (best epoch {best_epoch}, MAE {best_mae:.6f})", flush=True)
            break

        # ---- 断点续跑：轮次边界优雅暂停（默认关闭）----
        if _ckpt_path:
            _stop = bool(_stop_file) and _es_os.path.exists(_stop_file)
            if _stop or (_ckpt_every > 0 and (epoch_idx + 1) % _ckpt_every == 0):
                _save_ckpt(epoch_idx + 1, "pause" if _stop else "every%d" % _ckpt_every)
            if _stop:
                _paused = True
                try:
                    with open(_ckpt_path + ".paused", "w") as _pf:
                        _pf.write(str(epoch_idx + 1))
                except Exception as _pe:
                    print(f"[paused] 标记文件写入失败: {_pe}", flush=True)
                print(f"[paused] 检测到哨兵 {_stop_file}，已在第 {epoch_idx+1} 轮后保存断点并停止；"
                      f"剩余 {epoch - (epoch_idx+1)} 轮将在清除哨兵后自动从断点续跑", flush=True)
                break


    if _paused:
        # 优雅暂停：断点已保存（轮次边界），不评估测试集、不返回结果；下次带同一 CPKT_PATH 续跑
        print(f"[paused] 已在轮次边界暂停，断点 {_ckpt_path} 保留待续跑", flush=True)
        raise TrainingPaused(f"paused; ckpt={_ckpt_path}")

    if best_model_state is not None and not _no_select:
        model.load_state_dict(best_model_state)
    if _no_select:
        print(f"[no-select] 不做选轮/早停：使用最后一轮（epoch {epoch}）权重直接评估 TEST", flush=True)


    if _ckpt_path and not _paused:
        try:
            if _es_os.path.exists(_ckpt_path):
                _es_os.remove(_ckpt_path)
                print(f"[ckpt] 训练已完成，清理断点文件 {_ckpt_path}", flush=True)
        except Exception as _ce:
            print(f"[ckpt] 清理失败: {_ce}", flush=True)


    final_metric, _, predictions = TestMetric(Test_X, Test_Y, model, type, data, 1, input_size, device=device, DT_Test=Test_DT)

    if _use_val or _no_select:
        # 选轮指标（val）与最终测试指标（test）分别汇报；对外表格用 test
        test_mae, test_mse = (final_metric[-1] if len(final_metric) > 0 else (float('inf'), float('inf')))
        print(f"[final] {'no-select (last epoch)' if _no_select else 'selected by VAL'} "
              f"(best val MAE {best_mae:.6f} @ epoch {best_epoch}) | "
              f"held-out TEST MAE {test_mae:.6f} MSE {test_mse:.6f}", flush=True)
        return [test_mae, test_mse], model, (epoch if _no_select else best_epoch), 0, model, final_metric, predictions
    return [best_mae, best_mse], model, best_epoch, 0, model, final_metric, predictions


# 遍历运行不同xLSTM层配置的函数（来自 xlstm_12_p.py）
def run_all_xlstm_configurations(Train, Test_X, Test_Y, epoch, type, input_size=2, hidden_size=32, num_layers=1, method=None, data=None, display=0, device=None):
    configs = [
        ['s', 'm'],
        ['s'],
        ['m'],
        ['m', 's'],
        ['m', 'm'],
        ['s', 's'],
        ['s', 'm', 's'],
        ['m', 's', 'm'],
        ['s', 'm', 'p'],  # 全创新融合：ODE-sLSTM -> Topo-mLSTM -> PT-LSTM
    ]

    all_results = []

    print(f"\n=== 开始运行{len(configs)}种xLSTM层配置 ===")
    print(f"输入参数: input_size={input_size}, hidden_size={hidden_size}, num_layers={num_layers}, epoch={epoch}")
    print("====================================")

    for i in range(len(configs)):
        layers_config = configs[i]
        print(f"\n--- 配置 {i+1}/{len(configs)}: 层配置 = {layers_config} ---")

        start_time = time.time()
        results, model, best_epoch, _, _, final_metric, predictions = LSTMNewTwo(
            Train, Test_X, Test_Y, epoch, type,
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            xlstm_layers=layers_config,
            method=method,
            data=data,
            display=display,
            device=device
        )
        runtime = time.time() - start_time

        best_mae, best_mse = results

        all_results.append({
            'layers_config': layers_config,
            'best_mae': best_mae,
            'best_mse': best_mse,
            'best_epoch': best_epoch,
            'runtime': runtime,
            'model': model,
            'predictions': predictions
        })

        print(f"配置 {layers_config} 完成，耗时: {runtime:.2f}秒")

    print(f"\n=== 所有配置训练完成 ===")
    print("====================================")
    print("配置\t\tMAE值\t\tMSE值\t\t最佳epoch\t耗时(秒)")
    print("------------------------------------")

    for result in all_results:
        layers_str = ''.join(result['layers_config'])
        print(f"{layers_str}\t\t{result['best_mae']:.6f}\t{result['best_mse']:.6f}\t{result['best_epoch']}\t\t{result['runtime']:.2f}")

    print("====================================")

    best_result = min(all_results, key=lambda x: x['best_mae'])
    print(f"\n最佳配置: {best_result['layers_config']}，MAE值: {best_result['best_mae']:.6f}")

    return all_results


# 自检
