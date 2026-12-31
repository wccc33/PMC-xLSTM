# -*- coding: utf-8 -*-
"""Purify layer: constrained-permutation feature purification (CSFP).

Implements Boruta with XGBoost and the fused importance
    Imp(f) = lambda * Gain(f) + (1 - lambda) * SHAP_interaction(f)
used as the real-versus-shadow comparison criterion (Eq. 2 of the paper).
The XGBoost regressor is a scoring proxy only; the predictor is OT-xLSTM.
"""
import numpy as np
import xgboost as xgb
from xgboost import plot_importance
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, accuracy_score
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from boruta import BorutaPy
from itertools import combinations
import shap
import time
import logging
import os
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'Heiti TC', 'sans-serif']  # 多个备选字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class OptimizedBoruta:
    """
    优化的Boruta特征选择算法类，提供多种基础模型选项和优化策略
    """

    def __init__(self, base_model='xgboost', n_estimators=100, max_depth=5,
                 random_state=42, verbose=1, use_caching=True, cache_dir='boruta_cache',
                 alpha=0.01, max_iter=30, lam=None, fused_n_eval=1000):
        """
        初始化优化的Boruta选择器

        参数:
            base_model: 基础模型类型 ('xgboost', 'random_forest', 'extra_trees')
            n_estimators: 基础模型的树数量
            max_depth: 基础模型的最大深度
            random_state: 随机种子
            verbose: 日志级别 (0=静默, 1=基本, 2=详细)
            use_caching: 是否使用缓存
            cache_dir: 缓存目录路径
            alpha: 显著性水平（越小越严格）
            max_iter: 最大迭代次数
        """
        self.base_model_type = base_model
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.verbose = verbose
        self.use_caching = use_caching
        self.cache_dir = cache_dir
        self.alpha = alpha
        self.max_iter = max_iter
        # lam 不为 None 时：Boruta 的真实/阴影对比改用 Eq.(2) 融合重要性（Gain + SHAP interaction）
        self.lam = (None if lam is None else float(lam))
        self.fused_n_eval = int(fused_n_eval)

        # 创建缓存目录
        if self.use_caching:
            import os
            os.makedirs(self.cache_dir, exist_ok=True)

        # 初始化基础模型
        self.base_model = self._create_base_model()
        self.boruta_selector = None
        self.selected_features = None
        self.feature_rankings = None

    def _create_base_model(self):
        """根据指定类型创建基础模型"""
        if self.base_model_type.lower() == 'xgboost':
            return xgb.XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=0.1,
                objective='reg:squarederror',
                tree_method='hist',  # 提升速度
                n_jobs=-1,
                random_state=self.random_state
            )
        elif self.base_model_type.lower() == 'random_forest':
            return RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                n_jobs=-1,
                random_state=self.random_state
            )
        elif self.base_model_type.lower() == 'extra_trees':
            return ExtraTreesRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                n_jobs=-1,
                random_state=self.random_state
            )
        else:
            raise ValueError(f"不支持的基础模型类型: {self.base_model_type}")

    def _get_cache_key(self, X_train, y_train):
        """生成缓存键"""
        if not self.use_caching:
            return None

        import hashlib
        import pickle

        # 创建数据的哈希值作为缓存键
        data_hash = hashlib.md5(
            pickle.dumps({
                'X_shape': X_train.shape,
                'X_mean': X_train.mean(),
                'X_std': X_train.std(),
                'y_mean': y_train.mean(),
                'y_std': y_train.std(),
                'model_type': self.base_model_type,
                'n_estimators': self.n_estimators,
                'max_depth': self.max_depth,
                'lam': self.lam,
                'fused_n_eval': self.fused_n_eval,
                'alpha': self.alpha,
                'max_iter': self.max_iter
            })
        ).hexdigest()

        return os.path.join(self.cache_dir, f"boruta_result_{data_hash}.pkl")

    def fit(self, X_train, y_train):
        """
        训练Boruta特征选择器

        参数:
            X_train: 训练特征数据
            y_train: 训练目标数据
        """
        # 检查数据格式
        if not isinstance(X_train, np.ndarray):
            X_train = np.array(X_train)
        if not isinstance(y_train, np.ndarray):
            y_train = np.array(y_train)

        # 尝试从缓存加载结果
        cache_key = self._get_cache_key(X_train, y_train)
        if cache_key and os.path.exists(cache_key):
            try:
                import pickle
                with open(cache_key, 'rb') as f:
                    result = pickle.load(f)
                self.selected_features = result['selected_features']
                self.feature_rankings = result['feature_rankings']
                if self.verbose >= 1:
                    logger.info(f"从缓存加载Boruta结果: {cache_key}")
                return self
            except Exception as e:
                if self.verbose >= 1:
                    logger.warning(f"缓存加载失败: {e}")

        # 初始化并训练Boruta
        start_time = time.time()

        _estimator = self.base_model
        if self.lam is not None:
            _estimator = _FusedImportanceXGB(
                lam=self.lam, n_eval=self.fused_n_eval,
                n_estimators=self.n_estimators, max_depth=self.max_depth,
                learning_rate=0.1, objective='reg:squarederror',
                tree_method='hist', n_jobs=-1, random_state=self.random_state)
        self.boruta_selector = BorutaPy(
            estimator=_estimator,
            n_estimators='auto',  # 自动确定树的数量
            max_iter=self.max_iter,  # 使用类实例的最大迭代次数
            alpha=self.alpha,  # 使用类实例的显著性水平
            random_state=self.random_state,
            verbose=self.verbose
        )

        # 适配数据格式
        if len(y_train.shape) > 1 and y_train.shape[1] > 1:
            # 如果y_train是多维的，取第一列
            y_train = y_train[:, 0]

        self.boruta_selector.fit(X_train, y_train)

        # 获取结果
        self.feature_rankings = self.boruta_selector.ranking_
        # 优先使用排名为1的特征作为选中特征，如果没有则使用排名为2的
        if np.any(self.feature_rankings == 1):
            self.selected_features = self.feature_rankings == 1
        else:
            self.selected_features = self.feature_rankings == 2

        # 保存结果到缓存
        if cache_key:
            try:
                import pickle
                with open(cache_key, 'wb') as f:
                    pickle.dump({
                        'selected_features': self.selected_features,
                        'feature_rankings': self.feature_rankings
                    }, f)
                if self.verbose >= 1:
                    logger.info(f"Boruta结果已缓存到: {cache_key}")
            except Exception as e:
                if self.verbose >= 1:
                    logger.warning(f"缓存保存失败: {e}")

        if self.verbose >= 1:
            logger.info(f"Boruta特征选择完成，耗时: {time.time() - start_time:.2f}秒")
            logger.info(f"选中特征数量: {np.sum(self.selected_features)}")

        return self

    def transform(self, X):
        """使用选中的特征转换数据"""
        if self.feature_rankings is None:
            raise ValueError("请先调用fit方法")

        if not isinstance(X, np.ndarray):
            X = np.array(X)

        # 优先使用排名为1的特征，如果没有则使用排名为2的特征
        if np.any(self.feature_rankings == 1):
            return X[:, self.feature_rankings == 1]
        else:
            return X[:, self.feature_rankings == 2]

    def get_selected_indices(self):
        """
        获取选中特征的索引

        优先返回排名为1的特征索引，如果没有则返回排名为2的特征索引
        """
        if self.feature_rankings is None:
            raise ValueError("请先调用fit方法")

        # 优先使用排名为1的特征
        selected = np.where(self.feature_rankings == 1)[0]
        if len(selected) > 0:
            return selected

        # 如果没有排名为1的特征，使用排名为2的特征
        selected = np.where(self.feature_rankings == 2)[0]
        return selected

    def get_ranked_features(self, feature_names=None):
        """获取按排名排序的特征"""
        if self.feature_rankings is None:
            raise ValueError("请先调用fit方法")

        # 创建排名索引
        sorted_indices = np.argsort(self.feature_rankings)

        if feature_names is not None:
            # 返回特征名称和排名
            return [(feature_names[i], self.feature_rankings[i]) for i in sorted_indices]
        else:
            # 返回特征索引和排名
            return [(i, self.feature_rankings[i]) for i in sorted_indices]

    def visualize(self, feature_names=None, save_path='boruta_visualizations'):
        """
        可视化特征选择结果

        参数:
            feature_names: 特征名称列表
            save_path: 保存可视化结果的目录路径
        """
        if self.feature_rankings is None:
            raise ValueError("请先调用fit方法")

        # 创建保存目录
        os.makedirs(save_path, exist_ok=True)

        # 1. 特征排名分布
        plt.figure(figsize=(12, 8))
        plt.hist(self.feature_rankings, bins=np.max(self.feature_rankings), alpha=0.7, color='skyblue',
                 edgecolor='black')
        plt.xlabel('排名', fontweight='bold', fontsize=20)
        plt.ylabel('特征数量', fontweight='bold', fontsize=20)
        # 加粗加大坐标轴刻度
        plt.xticks(fontweight='bold', fontsize=16)
        plt.yticks(fontweight='bold', fontsize=16)
        plt.title(f'Boruta特征排名分布 ({self.base_model_type})', fontweight='bold', fontsize=24)
        plt.tight_layout()
        plt.savefig(os.path.join(save_path, f'feature_ranking_distribution_{self.base_model_type}.png'))
        plt.close()

        # 2. 特征排名图（前20个特征）
        ranked_features = self.get_ranked_features(feature_names)
        top_features = ranked_features[:20]  # 只显示前20个特征

        if top_features:
            plt.figure(figsize=(12, 10))
            if feature_names is not None:
                feature_labels = [f[0] for f in top_features]
            else:
                feature_labels = [f'Feature {f[0]}' for f in top_features]
            feature_ranks = [f[1] for f in top_features]

            # 设置颜色：rank=1为一种颜色，其他为另一种颜色
            colors = ['green' if rank == 1 else 'gray' for rank in feature_ranks]

            plt.barh(feature_labels, feature_ranks, color=colors)
            plt.xlabel('排名 (越小越好)', fontweight='bold', fontsize=20)
            plt.ylabel('特征', fontweight='bold', fontsize=20)
            # 加粗加大坐标轴刻度
            plt.xticks(fontweight='bold', fontsize=16)
            plt.yticks(fontweight='bold', fontsize=16)
            plt.title(f'Boruta特征排名 ({self.base_model_type})', fontweight='bold', fontsize=24)
            plt.gca().invert_yaxis()  # 排名小的在上面
            plt.tight_layout()
            plt.savefig(os.path.join(save_path, f'feature_ranking_{self.base_model_type}.png'))
            plt.close()

        # 3. 选中特征比例
        selected_count = np.sum(self.selected_features)
        total_count = len(self.feature_rankings)
        selected_ratio = selected_count / total_count if total_count > 0 else 0

        plt.figure(figsize=(8, 8))
        labels = ['选中特征', '未选中特征']
        sizes = [selected_count, total_count - selected_count]
        colors = ['lightcoral', 'lightskyblue']
        explode = (0.1, 0)  # 突出显示选中特征

        plt.pie(sizes, explode=explode, labels=labels, colors=colors,
                autopct='%1.1f%%', shadow=True, startangle=90)
        plt.axis('equal')  # 保证饼图是圆的
        plt.title(
            f'选中特征比例 ({self.base_model_type})\n选中特征: {selected_count}/{total_count} ({selected_ratio:.2%})', fontweight='bold', fontsize=24)
        plt.tight_layout()
        plt.savefig(os.path.join(save_path, f'selected_features_pie_{self.base_model_type}.png'))
        plt.close()

        print(f"特征选择结果可视化已保存到: {save_path}")


# 修复了原始的BorutaWithRF函数，提高了效率和鲁棒性
def BorutaWithRF(Train, Val, TrainT, Test, header, catId, verbose=1):
    """
    优化版的基于随机森林的Boruta特征选择

    参数:
        Train: 训练数据
        Val: 验证数据
        TrainT: 全部训练数据
        Test: 测试数据
        header: 特征名称列表
        catId: 分类特征的索引列表
        verbose: 日志级别

    返回:
        FR: [MAE值, 选中特征名称列表, 选中特征索引列表]
    """
    try:
        if verbose >= 1:
            logger.info("开始执行优化版BorutaWithRF特征选择...")
            start_time = time.time()

        attribNum = len(header) - 3
        hd = {header[i]: i for i in range(attribNum)}  # 创建特征索引字典

        # 数据预处理 - 优化版：使用列表推导式提高效率
        list_to_float = [line1 for line in Train for line1 in line]
        dataTra = np.array(list_to_float)
        X_train = dataTra[:, list(hd.values())]  # 特征数据
        y_train = dataTra[:, attribNum:attribNum + 3]  # 目标数据

        # 转换测试集数据 - 优化版：更简洁的代码
        dataTest = np.array([line1 for line in Test for line1 in line])
        X_test = dataTest[:, list(hd.values())]  # 特征数据
        y_test = dataTest[:, attribNum:attribNum + 3]  # 目标数据

        # 特征筛选前统计
        feature_names = [header[i] for i in range(len(header) - 3)]
        total_features = len(feature_names)

        if verbose >= 1:
            logger.info(f"数据加载完成，训练集形状: {X_train.shape}，测试集形状: {X_test.shape}")
            logger.info(f"\n✅ 特征筛选前统计:")
            logger.info(f"   - 总特征数量: {total_features}")
            logger.info(f"   - 总特征列表: {feature_names}")

        # 使用优化的Boruta选择器
        boruta_selector = OptimizedBoruta(
            base_model='random_forest',
            n_estimators=100,
            max_depth=5,
            verbose=verbose - 1  # 降低内部日志级别
        )

        # 训练Boruta
        boruta_selector.fit(X_train, y_train[:, 2])

        # 可视化特征选择结果
        if verbose >= 1:
            try:
                boruta_selector.visualize(feature_names=feature_names)
                logger.info("特征选择结果可视化完成")
            except Exception as e:
                logger.warning(f"特征选择可视化出错: {e}")

        # 获取选中特征
        selected_columns = boruta_selector.get_selected_indices()

        if verbose >= 1:
            # 计算未使用的特征
            unused_feature_count = total_features - len(selected_columns)
            unused_features = [header[i] for i in range(total_features) if i not in selected_columns]
            
            logger.info(f"\n✅ 特征筛选后统计 (Boruta):")
            logger.info(f"   - 筛选后特征数量: {len(selected_columns)}")
            logger.info(f"   - 筛选后特征列表: {[header[i] for i in selected_columns]}")
            logger.info(f"   - 筛选后特征索引: {list(selected_columns)}")
            logger.info(f"   - 未使用特征数量: {unused_feature_count}")
            logger.info(f"   - 未使用特征: {unused_features}")
            logger.info(
                f"   - 筛选比例: {len(selected_columns) / total_features:.2%} (保留 {len(selected_columns)} 个特征，删除 {unused_feature_count} 个特征)")

        if verbose >= 1:
            logger.info("\n✅ Boruta 选中的特征：")
            if len(selected_columns) == 0:
                logger.warning("⚠️ 没有选中任何特征")
                return [float('inf'), [], []]

            for i in selected_columns:
                logger.info(f" - {feature_names[i]}")

        # 模型训练和评估 - 添加异常处理
        try:
            # 使用ExtraTreesRegressor提高性能
            model = ExtraTreesRegressor(
                n_estimators=100,
                max_depth=5,
                n_jobs=-1,
                random_state=42
            )

            # 仅在有选中特征时训练模型
            if len(selected_columns) > 0:
                model.fit(X_train[:, selected_columns], y_train[:, 2])
                y_pred = model.predict(X_test[:, selected_columns])
                final_mae = mean_absolute_error(y_test[:, 2], y_pred)

                if verbose >= 1:
                    logger.info(f"\n模型评估完成，MAE: {final_mae:.4f}")
            else:
                final_mae = float('inf')
                if verbose >= 1:
                    logger.warning("⚠️ 未选择任何特征，无法训练模型")
        except Exception as e:
            final_mae = float('inf')
            if verbose >= 1:
                logger.error(f"⚠️ 模型训练或预测失败：{e}")

        # 构造最终输出
        FR = [
            final_mae,
            [feature_names[i] for i in selected_columns],
            list(selected_columns)
        ]

        if verbose >= 1:
            logger.info(f"\n✅ 最终返回结果 FR: {FR}")
            logger.info(f"BorutaWithRF 总耗时: {time.time() - start_time:.2f}秒")

        return FR
    except Exception as e:
        logger.error(f"BorutaWithRF 执行失败: {e}")
        # 确保即使出错也能返回有效的FR格式
        return [float('inf'), [], []]


# 优化版的基于XGBoost的Boruta特征选择
def _peak_rss_mb():
    """当前进程峰值常驻内存 (MB)。Windows 用 PeakWorkingSetSize，其他平台用 ru_maxrss。"""
    try:
        import ctypes
        from ctypes import wintypes
        class _PMC(ctypes.Structure):
            _fields_ = [
                ('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t),
            ]
        _k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        _k32.GetCurrentProcess.restype = wintypes.HANDLE
        _ps = ctypes.WinDLL('psapi', use_last_error=True)
        _ps.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
        _ps.GetProcessMemoryInfo.restype = wintypes.BOOL
        c = _PMC(); c.cb = ctypes.sizeof(_PMC)
        if not _ps.GetProcessMemoryInfo(_k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise OSError('GetProcessMemoryInfo failed')
        return float(c.PeakWorkingSetSize) / 1024.0 / 1024.0
    except Exception:
        try:
            import resource
            v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return float(v) / (1024.0 * 1024.0 if os.name == 'darwin' else 1024.0)
        except Exception:
            return float('nan')


def _fused_from_fitted(model, X, lam, max_samples=1000, xgb_sec=None, t0=None):
    """已拟合 XGBoost 模型的 Eq.(2) 融合重要性（供直接调用与 Boruta 内影子对比复用）。"""
    d = X.shape[1]
    _score = model.get_booster().get_score(importance_type='gain')
    gain = np.array([float(_score.get(f'f{i}', 0.0)) for i in range(d)], dtype=np.float64)
    n_eval = int(min(max_samples, X.shape[0]))
    X_eval = X[:n_eval]
    _t_shap = time.time()
    explainer = shap.TreeExplainer(model)
    if hasattr(explainer, 'shap_interaction_values'):
        iv = explainer.shap_interaction_values(X_eval)
    else:
        iv = explainer.shap_values(X_eval, interactions=True)
    iv = np.abs(np.asarray(iv, dtype=np.float64))
    if iv.ndim == 4 and iv.shape[-1] == 1:
        iv = iv[..., 0]
    if iv.ndim == 3:
        shap_int = iv.sum(axis=2).mean(axis=0)
    else:
        shap_int = iv.mean(axis=0)
    _shap_sec = time.time() - _t_shap
    _peak_mb = _peak_rss_mb()
    g_sum, s_sum = gain.sum(), shap_int.sum()
    gain_n = gain / g_sum if g_sum > 0 else np.zeros_like(gain)
    shap_n = shap_int / s_sum if s_sum > 0 else np.zeros_like(shap_int)
    imp = float(lam) * gain_n + (1.0 - float(lam)) * shap_n
    info = {'gain': gain, 'shap_int': shap_int, 'gain_n': gain_n, 'shap_n': shap_n,
            'n_eval': n_eval, 'xgb_sec': float(xgb_sec) if xgb_sec is not None else float('nan'),
            'shap_sec': float(_shap_sec),
            'total_sec': float((time.time() - t0) if t0 is not None else _shap_sec),
            'peak_rss_mb': float(_peak_mb), 'n_cols': int(d), 'lam': float(lam)}
    return imp, info


def _fused_importance(X, y, lam, max_samples=1000, random_state=42):
    """Eq.(2) 融合重要性：Imp = lam*Gain + (1-lam)*SHAP_int（两项各自归一化到和为 1）。

    Gain       : XGBoost 在候选特征上训练后的 gain 重要性
    SHAP_int   : TreeSHAP 交互值矩阵 phi_ij 的行绝对和（逐样本平均后取绝对值）
    返回 (imp, info)；info 含耗时与峰值内存（供 R2-4 的 SHAP 成本说明使用）。
    """
    _t0 = time.time()
    model = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1,
                             objective='reg:squarederror', tree_method='hist',
                             n_jobs=-1, random_state=random_state)
    model.fit(X, y)
    _xgb_sec = time.time() - _t0
    return _fused_from_fitted(model, X, lam, max_samples=max_samples, xgb_sec=_xgb_sec, t0=_t0)


class _FusedImportanceXGB:
    """BorutaPy 用的 XGBoost 包装器：feature_importances_ 返回 Eq.(2) 融合重要性。

    这样 CSFP 在"真实特征 vs 阴影特征"的比较阶段就用 λ·Gain + (1−λ)·SHAP_int（正文 §3.2），
    而不是只有截断排序时才用 λ。只实现 BorutaPy 用到的 get_params/set_params/fit/feature_importances_。
    """

    def __init__(self, lam=0.5, n_eval=1000, **params):
        self.lam = float(lam)
        self.n_eval = int(n_eval)
        self._params = dict(params)
        self.model = xgb.XGBRegressor(**self._params)
        self._imp = None
        self.history = []

    def get_params(self, deep=True):
        return dict(self._params)

    def set_params(self, **kw):
        self._params.update(kw)
        self.model.set_params(**kw)
        return self

    def fit(self, X, y):
        _t0 = time.time()
        self.model.fit(X, y)
        _xgb_sec = time.time() - _t0
        imp, info = _fused_from_fitted(self.model, X, self.lam, max_samples=self.n_eval,
                                       xgb_sec=_xgb_sec, t0=_t0)
        self._imp = imp
        self.history.append(info)
        return self

    @property
    def feature_importances_(self):
        return self._imp

    def predict(self, X):
        return self.model.predict(X)


def BorutaWithXGBoost(Train, Val, TrainT, Test, header, catId,
                      optimize_combination=False, max_features=20, verbose=1,
                      alpha=0.001, max_iter=15, feature_selection_strength=0.5,
                      lam=None):
    """
    优化版的基于XGBoost的Boruta特征选择，支持特征组合优化

    参数:
        Train: 训练数据
        Val: 验证数据
        TrainT: 全部训练数据
        Test: 测试数据
        header: 特征名称列表
        catId: 分类特征的索引列表
        optimize_combination: 是否优化特征组合
        max_features: 考虑的最大特征数量
        verbose: 日志级别
        alpha: 显著性水平（越小越严格）
        max_iter: 最大迭代次数（默认30）
        feature_selection_strength: 特征选择强度（0.0-1.0，值越高选择的特征越少，默认1.0）

    返回:
        FR: [最佳MAE值, 选中特征名称列表, 选中特征索引列表]
    """
    try:
        if verbose >= 1:
            logger.info("开始执行优化版BorutaWithXGBoost特征选择...")
            start_time = time.time()

        attribNum = len(header) - 3
        hd = {header[i]: i for i in range(attribNum)}  # 创建特征索引的字典

        # 数据预处理 - 优化版：更高效的数据转换
        dataTra = np.array([line1 for line in Train for line1 in line])
        X_train = dataTra[:, list(hd.values())]  # 特征数据
        y_train = dataTra[:, attribNum:attribNum + 3]  # 目标数据

        dataTest = np.array([line1 for line in Test for line1 in line])
        X_test = dataTest[:, list(hd.values())]  # 特征数据
        y_test = dataTest[:, attribNum:attribNum + 3]  # 目标数据

        # 特征筛选前统计
        feature_names = [header[i] for i in range(len(header) - 3)]
        total_features = len(feature_names)

        if verbose >= 1:
            logger.info(f"数据加载完成，训练集形状: {X_train.shape}，测试集形状: {X_test.shape}")
            logger.info(f"\n✅ 特征筛选前统计:")
            logger.info(f"   - 总特征数量: {total_features}")
            logger.info(f"   - 总特征列表: {feature_names}")

        # 使用优化的Boruta选择器，配置XGBoost参数
        boruta_selector = OptimizedBoruta(
            base_model='xgboost',
            n_estimators=100,
            max_depth=5,
            verbose=verbose - 1,  # 降低内部日志级别
            alpha=alpha,  # 传递显著性水平参数
            max_iter=max_iter,  # 传递最大迭代次数参数
            lam=lam  # 不为 None 时 Boruta 真实/阴影对比用 Eq.(2) 融合重要性
        )

        # 训练Boruta
        boruta_selector.fit(X_train, y_train[:, 2])

        # 记录/打印 Boruta 内融合重要性（XGB 拟合 + SHAP interaction）的成本与峰值内存
        if lam is not None:
            try:
                _w = getattr(boruta_selector.boruta_selector, 'estimator', None)
                _hist = getattr(_w, 'history', None) or []
                if _hist:
                    _n_it = len(_hist)
                    _xgb_t = float(np.mean([h['xgb_sec'] for h in _hist]))
                    _shap_t = float(np.mean([h['shap_sec'] for h in _hist]))
                    _peak = float(np.max([h['peak_rss_mb'] for h in _hist]))
                    if verbose >= 1:
                        logger.info(
                            "Boruta 融合重要性 (lam=%.2f, n_eval=%d, 迭代=%d): 平均 XGB拟合=%.2fs / SHAP_interaction=%.2fs / 峰值内存=%.0fMB"
                            % (float(lam), _hist[-1]['n_eval'], _n_it, _xgb_t, _shap_t, _peak))
            except Exception as _e:
                logger.warning(f"融合重要性成本统计失败: {_e}")

        # 获取选中特征
        selected_columns = boruta_selector.get_selected_indices()

        if verbose >= 1:
            # 计算未使用的特征
            unused_feature_count = total_features - len(selected_columns)
            unused_features = [header[i] for i in range(total_features) if i not in selected_columns]
            
            logger.info(f"\n✅ 特征筛选后统计 (Boruta):")
            logger.info(f"   - 筛选后特征数量: {len(selected_columns)}")
            logger.info(f"   - 筛选后特征列表: {[header[i] for i in selected_columns]}")
            logger.info(f"   - 筛选后特征索引: {list(selected_columns)}")
            logger.info(f"   - 未使用特征数量: {unused_feature_count}")
            logger.info(f"   - 未使用特征: {unused_features}")
            logger.info(
                f"   - 筛选比例: {len(selected_columns) / total_features:.2%} (保留 {len(selected_columns)} 个特征，删除 {unused_feature_count} 个特征)")

        # 特征排名
        ranked_features = boruta_selector.get_ranked_features(feature_names)

        if verbose >= 1:
            logger.info("\n✅ Boruta 选中的特征及其排名：")
            for feature, rank in ranked_features[:15]:  # 只显示前15个特征
                logger.info(f" - 特征：{feature}, 排名：{rank}")

        # 如果没有选中特征，尝试使用rank=2的候选特征
        if len(selected_columns) == 0:
            # 获取rank=2的候选特征
            rank2_features = [idx for idx, rank in enumerate(boruta_selector.feature_rankings) if rank == 2]
            if len(rank2_features) > 0:
                logger.warning("⚠️ 没有确定选中的特征，使用rank=2的候选特征")
                selected_columns = rank2_features
            else:
                logger.warning("⚠️ 没有选中任何特征，甚至没有候选特征")
                return [float('inf'), [], []]

        # 根据feature_selection_strength参数进行特征筛选
        if feature_selection_strength > 0 and feature_selection_strength < 1.0 and len(selected_columns) > 0:
            # 计算特征选择强度对应的阈值位置
            threshold_position = int(len(selected_columns) * feature_selection_strength)
            # 确保至少保留一个特征
            threshold_position = max(1, threshold_position)

            # 按排名排序并选择前threshold_position个特征
            if len(selected_columns) > threshold_position:
                if lam is not None:
                    try:
                        _imp, _info = _fused_importance(X_train[:, selected_columns], y_train[:, 2], lam)
                        _order = sorted(range(len(selected_columns)), key=lambda k: -_imp[k])
                        _ranked_pairs = [(header[selected_columns[k]], round(float(_imp[k]), 4)) for k in _order]
                        _kept = [selected_columns[k] for k in _order[:threshold_position]]
                        if verbose >= 1:
                            logger.info(
                                "应用融合重要性排序 (lam=%.2f, n_eval=%d, XGB拟合=%.2fs, SHAP_interaction=%.2fs, 进程峰值内存=%.0fMB): %s" % (
                                    float(lam), _info['n_eval'], _info['xgb_sec'], _info['shap_sec'],
                                    _info['peak_rss_mb'], _ranked_pairs))
                            logger.info("特征选择强度 %.2f：保留 %d/%d 个特征" % (
                                feature_selection_strength, len(_kept), len(selected_columns)))
                        selected_columns = _kept
                    except Exception as _e:
                        logger.warning(f"融合重要性计算失败，回退 Boruta 排名: {_e}")
                        lam = None
                if lam is None:
                    # 获取所有特征的排名
                    all_indices = np.arange(len(feature_names))
                    sorted_by_rank = sorted(zip(all_indices, boruta_selector.feature_rankings), key=lambda x: x[1])
                    selected_columns = [idx for idx, _ in sorted_by_rank[:threshold_position]]

                    if verbose >= 1:
                        logger.info(f"应用特征选择强度 {feature_selection_strength}，选择排名靠前的特征")

        # 使用所有选中特征进行训练和评估
        xgboost_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            objective='reg:squarederror',
            tree_method='hist',
            n_jobs=-1,
            random_state=42
        )

        X_train_selected = X_train[:, selected_columns]
        X_test_selected = X_test[:, selected_columns]

        xgboost_model.fit(X_train_selected, y_train[:, 2])
        y_pred = xgboost_model.predict(X_test_selected)
        total_mae = mean_absolute_error(y_test[:, 2], y_pred)

        # 可视化XGBoost模型结构
        if verbose >= 1:
            try:
                # 创建可视化目录
                viz_dir = 'model_visualizations'
                os.makedirs(viz_dir, exist_ok=True)

                # 生成模型结构图（使用前3棵树作为示例）
                num_trees = min(3, xgboost_model.n_estimators)
                for i in range(num_trees):
                    # 简化参数传递，避免feature_names格式问题
                    tree_graph = xgb.to_graphviz(xgboost_model, num_trees=i, rankdir='UT')
                    tree_graph.render(os.path.join(viz_dir, f'xgboost_tree_{i}'), format='png', cleanup=True)

                # 生成模型特征重要性图（另一种形式）
                plt.figure(figsize=(12, 8))
                xgb.plot_importance(xgboost_model,
                                    importance_type='weight',
                                    max_num_features=20,
                                    title='',
                                    xlabel='特征重要性',
                                    ylabel='特征')
                # 加粗加大坐标轴标签和刻度
                plt.xlabel('特征重要性', fontweight='bold', fontsize=20)
                plt.ylabel('特征', fontweight='bold', fontsize=20)
                plt.xticks(fontweight='bold', fontsize=16)
                plt.yticks(fontweight='bold', fontsize=16)
                plt.title('XGBoost模型特征重要性', fontweight='bold', fontsize=24)
                plt.tight_layout()
                plt.savefig(os.path.join(viz_dir, 'xgboost_model_importance.png'))
                plt.close()

                logger.info("XGBoost模型结构可视化完成")
                logger.info(f"模型结构图已保存到: {viz_dir}")
            except Exception as e:
                logger.warning(f"模型结构可视化出错: {e}")

        best_combination_mae = total_mae
        best_combination = selected_columns

        if verbose >= 1:
            logger.info(f"\n使用所有选中特征的MAE：{total_mae:.4f}")
            logger.info(f"使用的特征：{[header[i] for i in selected_columns]}")

        # 如果需要优化特征组合
        if optimize_combination and len(selected_columns) > 1:
            # 限制特征组合的最大数量，避免计算量过大
            max_combination_size = min(5, len(selected_columns))

            if verbose >= 1:
                logger.info(f"\n开始优化特征组合 (最多{max_combination_size}个特征)...")
                comb_start_time = time.time()

            # 只考虑2到max_combination_size个特征的组合
            for n in range(2, min(max_combination_size + 1, len(selected_columns) + 1)):
                # 限制组合数量以避免计算爆炸
                max_combinations = min(50, int(1000 / n))  # 动态调整最大组合数
                comb_count = 0

                for combination in combinations(selected_columns, n):
                    comb_count += 1
                    if comb_count > max_combinations:
                        break

                    try:
                        X_train_comb = X_train[:, combination]
                        X_test_comb = X_test[:, combination]

                        # 使用轻量级模型进行快速评估
                        quick_model = xgb.XGBRegressor(
                            n_estimators=50,  # 减少树数量以加快速度
                            max_depth=3,  # 降低复杂度
                            learning_rate=0.1,
                            objective='reg:squarederror',
                            tree_method='hist',
                            n_jobs=-1,
                            random_state=42
                        )

                        quick_model.fit(X_train_comb, y_train[:, 2])
                        y_pred_comb = quick_model.predict(X_test_comb)
                        MAE_comb = mean_absolute_error(y_test[:, 2], y_pred_comb)

                        # 更新最佳组合
                        if MAE_comb < best_combination_mae:
                            best_combination_mae = MAE_comb
                            best_combination = combination
                    except Exception as e:
                        if verbose >= 2:
                            logger.warning(f"组合评估失败: {e}")
                        continue

            if verbose >= 1:
                logger.info(f"特征组合优化完成，耗时: {time.time() - comb_start_time:.2f}秒")
                logger.info(f"最佳组合 MAE：{best_combination_mae:.4f}")

        # 生成返回结果
        FR = [
            best_combination_mae,
            [header[i] for i in best_combination],
            list(best_combination)
        ]

        # 使用SHAP进行模型解释并添加可视化
        if verbose >= 1:
            try:
                explainer = shap.TreeExplainer(xgboost_model)
                shap_values = explainer.shap_values(X_train_selected)
                logger.info("SHAP值计算完成，生成可视化结果")

                # 创建可视化目录
                viz_dir = 'visualizations'
                os.makedirs(viz_dir, exist_ok=True)

                # 1. 特征排名图
                plt.figure(figsize=(12, 8))
                ranked_features = boruta_selector.get_ranked_features(feature_names)
                top_features = ranked_features[:20]  # 只显示前20个特征
                feature_names_top = [f[0] for f in top_features]
                feature_ranks_top = [f[1] for f in top_features]

                # 设置颜色：rank=1为一种颜色，其他为另一种颜色
                colors = ['green' if rank == 1 else 'gray' for rank in feature_ranks_top]

                plt.barh(feature_names_top, feature_ranks_top, color=colors)
                plt.xlabel('Ranking', fontweight='bold', fontsize=20)
                plt.ylabel('Feature', fontweight='bold', fontsize=20)
                # 加粗加大坐标轴刻度
                plt.xticks(fontweight='bold', fontsize=16)
                plt.yticks(fontweight='bold', fontsize=16)
                plt.title('Boruta Feature Ranking', fontweight='bold', fontsize=24)
                plt.gca().invert_yaxis()  # 排名小的在上面
                plt.tight_layout()
                plt.savefig(os.path.join(viz_dir, 'boruta_feature_ranking.png'))
                plt.close()
                logger.info("特征排名图已保存到 visualizations/boruta_feature_ranking.png")

                # 2. SHAP 摘要图
                plt.figure(figsize=(12, 8))
                shap.summary_plot(shap_values, X_train_selected,
                                  feature_names=[feature_names[i] for i in selected_columns],
                                  show=False)
                plt.title('SHAP特征重要性摘要', fontweight='bold', fontsize=24)
                plt.tight_layout()
                plt.savefig(os.path.join(viz_dir, 'shap_summary.png'))
                plt.close()
                logger.info("SHAP摘要图已保存到 visualizations/shap_summary.png")

                # 3. SHAP 热力图（如果特征数量合适）
                if len(selected_columns) <= 20:  # 限制特征数量以获得清晰的热力图
                    plt.figure(figsize=(14, 10))
                    shap.summary_plot(shap_values, X_train_selected,
                                      feature_names=[feature_names[i] for i in selected_columns],
                                      plot_type="heatmap", show=False)
                    plt.title('SHAP特征热力图', fontweight='bold', fontsize=24)
                    plt.tight_layout()
                    plt.savefig(os.path.join(viz_dir, 'shap_heatmap.png'))
                    plt.close()
                    logger.info("SHAP热力图已保存到 visualizations/shap_heatmap.png")

                # 4. XGBoost 特征重要性图
                plt.figure(figsize=(12, 8))
                plot_importance(xgboost_model,
                                importance_type='weight',
                                max_num_features=20,
                                title='')
                # 加粗加大坐标轴标签和刻度
                plt.xlabel('特征重要性', fontweight='bold', fontsize=20)
                plt.ylabel('特征', fontweight='bold', fontsize=20)
                plt.xticks(fontweight='bold', fontsize=16)
                plt.yticks(fontweight='bold', fontsize=16)
                plt.title('XGBoost特征重要性 (权重)', fontweight='bold', fontsize=24)
                plt.tight_layout()
                plt.savefig(os.path.join(viz_dir, 'xgboost_feature_importance.png'))
                plt.close()
                logger.info("XGBoost特征重要性图已保存到 visualizations/xgboost_feature_importance.png")

            except Exception as e:
                logger.warning(f"SHAP计算或可视化出错: {e}")

        if verbose >= 1:
            logger.info(f"\n✅ 最终返回结果 FR: {FR}")
            logger.info(f"BorutaWithXGBoost 总耗时: {time.time() - start_time:.2f}秒")

        return FR
    except Exception as e:
        logger.error(f"BorutaWithXGBoost 执行失败: {e}")
        # 确保即使出错也能返回有效的FR格式
        return [float('inf'), [], []]


# 简单版的基于XGBoost的Boruta特征选择
def Boruta_Simple_XGBoost(Train, Val, TrainT, Test, header, catId,
                          optimize_combination=False, max_features=20, verbose=1,
                          alpha=0.001, max_iter=15, feature_selection_strength=0.5):
    """
    最基本的基于XGBoost的Boruta特征选择，实现原始的boruta+xgboost算法
    
    参数:
        Train: 训练数据
        Val: 验证数据
        TrainT: 全部训练数据
        Test: 测试数据
        header: 特征名称列表
        catId: 分类特征的索引列表
        optimize_combination: 是否优化特征组合（未使用，保持参数一致性）
        max_features: 考虑的最大特征数量（未使用，保持参数一致性）
        verbose: 日志级别
        alpha: 显著性水平
        max_iter: 最大迭代次数
        feature_selection_strength: 特征选择强度（未使用，保持参数一致性）
    
    返回:
        FR: [MAE值, 选中特征名称列表, 选中特征索引列表]
    """
    try:
        if verbose >= 1:
            logger.info("开始执行基本版Boruta_Simple_XGBoost特征选择...")
            start_time = time.time()

        attribNum = len(header) - 3
        hd = {header[i]: i for i in range(attribNum)}  # 创建特征索引的字典

        # 数据预处理 - 与BorutaWithXGBoost保持一致
        dataTra = np.array([line1 for line in Train for line1 in line])
        X_train = dataTra[:, list(hd.values())]  # 特征数据
        y_train = dataTra[:, attribNum:attribNum + 3]  # 目标数据

        dataTest = np.array([line1 for line in Test for line1 in line])
        X_test = dataTest[:, list(hd.values())]  # 特征数据
        y_test = dataTest[:, attribNum:attribNum + 3]  # 目标数据

        # 特征筛选前统计
        feature_names = [header[i] for i in range(len(header) - 3)]
        total_features = len(feature_names)

        if verbose >= 1:
            logger.info(f"数据加载完成，训练集形状: {X_train.shape}，测试集形状: {X_test.shape}")
            logger.info(f"\n✅ 特征筛选前统计:")
            logger.info(f"   - 总特征数量: {total_features}")
            logger.info(f"   - 总特征列表: {feature_names}")

        # 使用基本XGBoost配置进行Boruta
        xgb_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            objective='reg:squarederror',
            tree_method='hist',
            n_jobs=-1,
            random_state=42
        )

        # 配置最基本的Boruta
        boruta = BorutaPy(
            estimator=xgb_model,
            n_estimators='auto',
            max_iter=max_iter,
            alpha=alpha,
            random_state=42,
            verbose=verbose
        )

        # 训练Boruta
        boruta.fit(X_train, y_train[:, 2])

        # 获取选中特征
        selected_columns = np.where(boruta.support_)[0]

        if verbose >= 1:
            # 计算未使用的特征
            unused_feature_count = total_features - len(selected_columns)
            unused_features = [header[i] for i in range(total_features) if i not in selected_columns]
            
            logger.info(f"\n✅ 特征筛选后统计 (Boruta):")
            logger.info(f"   - 筛选后特征数量: {len(selected_columns)}")
            logger.info(f"   - 筛选后特征列表: {[header[i] for i in selected_columns]}")
            logger.info(f"   - 筛选后特征索引: {list(selected_columns)}")
            logger.info(f"   - 未使用特征数量: {unused_feature_count}")
            logger.info(f"   - 未使用特征: {unused_features}")
            logger.info(
                f"   - 筛选比例: {len(selected_columns) / total_features:.2%} (保留 {len(selected_columns)} 个特征，删除 {unused_feature_count} 个特征)"
            )

        # 如果没有选中特征，尝试使用rank=2的候选特征
        if len(selected_columns) == 0:
            # 获取rank=2的候选特征
            rank2_features = [idx for idx, rank in enumerate(boruta.ranking_) if rank == 2]
            if len(rank2_features) > 0:
                logger.warning("⚠️ 没有确定选中的特征，使用rank=2的候选特征")
                selected_columns = rank2_features
            else:
                logger.warning("⚠️ 没有选中任何特征，甚至没有候选特征")
                return [float('inf'), [], []]

        # 模型训练和评估
        try:
            model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                objective='reg:squarederror',
                tree_method='hist',
                n_jobs=-1,
                random_state=42
            )

            if len(selected_columns) > 0:
                model.fit(X_train[:, selected_columns], y_train[:, 2])
                y_pred = model.predict(X_test[:, selected_columns])
                final_mae = mean_absolute_error(y_test[:, 2], y_pred)
            else:
                final_mae = float('inf')
        except Exception as e:
            final_mae = float('inf')
            if verbose >= 1:
                logger.error(f"⚠️ 模型训练或预测失败：{e}")

        # 构造最终结果
        FR = [
            final_mae,
            [feature_names[i] for i in selected_columns],
            list(selected_columns)
        ]

        if verbose >= 1:
            logger.info(f"\n✅ 最终返回结果 FR: {FR}")
            logger.info(f"Boruta_Simple_XGBoost 总耗时: {time.time() - start_time:.2f}秒")

        return FR
    except Exception as e:
        logger.error(f"Boruta_Simple_XGBoost 执行失败: {e}")
        # 确保即使出错也能返回有效的FR格式
        return [float('inf'), [], []]


# 最原始的基于随机森林的Boruta特征选择
def borutawithrf(Train, Val, TrainT, Test, header, catId,
                 optimize_combination=False, max_features=20, verbose=1,
                 alpha=0.001, max_iter=15, feature_selection_strength=0.5):
    """
    最原始的基于随机森林的Boruta特征选择，实现标准的boruta+random_forest算法
    
    参数:
        Train: 训练数据
        Val: 验证数据
        TrainT: 全部训练数据
        Test: 测试数据
        header: 特征名称列表
        catId: 分类特征的索引列表
        optimize_combination: 是否优化特征组合（未使用，保持参数一致性）
        max_features: 考虑的最大特征数量（未使用，保持参数一致性）
        verbose: 日志级别
        alpha: 显著性水平
        max_iter: 最大迭代次数
        feature_selection_strength: 特征选择强度（未使用，保持参数一致性）
    
    返回:
        FR: [MAE值, 选中特征名称列表, 选中特征索引列表]
    """
    try:
        if verbose >= 1:
            logger.info("开始执行最原始的borutawithrf特征选择...")
            start_time = time.time()

        attribNum = len(header) - 3
        hd = {header[i]: i for i in range(attribNum)}  # 创建特征索引的字典

        # 数据预处理 - 与其他函数保持一致
        dataTra = np.array([line1 for line in Train for line1 in line])
        X_train = dataTra[:, list(hd.values())]  # 特征数据
        y_train = dataTra[:, attribNum:attribNum + 3]  # 目标数据

        dataTest = np.array([line1 for line in Test for line1 in line])
        X_test = dataTest[:, list(hd.values())]  # 特征数据
        y_test = dataTest[:, attribNum:attribNum + 3]  # 目标数据

        # 特征筛选前统计
        feature_names = [header[i] for i in range(len(header) - 3)]
        total_features = len(feature_names)

        if verbose >= 1:
            logger.info(f"数据加载完成，训练集形状: {X_train.shape}，测试集形状: {X_test.shape}")
            logger.info(f"\n✅ 特征筛选前统计:")
            logger.info(f"   - 总特征数量: {total_features}")
            logger.info(f"   - 总特征列表: {feature_names}")

        # 使用标准随机森林作为基础模型
        rf_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=5,
            n_jobs=-1,
            random_state=42
        )

        # 配置最基本的Boruta
        boruta = BorutaPy(
            estimator=rf_model,
            n_estimators='auto',
            max_iter=max_iter,
            alpha=alpha,
            random_state=42,
            verbose=verbose
        )

        # 训练Boruta
        boruta.fit(X_train, y_train[:, 2])

        # 获取选中特征
        selected_columns = np.where(boruta.support_)[0]

        if verbose >= 1:
            # 计算未使用的特征
            unused_feature_count = total_features - len(selected_columns)
            unused_features = [header[i] for i in range(total_features) if i not in selected_columns]
            
            logger.info(f"\n✅ 特征筛选后统计 (Boruta):")
            logger.info(f"   - 筛选后特征数量: {len(selected_columns)}")
            logger.info(f"   - 筛选后特征列表: {[header[i] for i in selected_columns]}")
            logger.info(f"   - 筛选后特征索引: {list(selected_columns)}")
            logger.info(f"   - 未使用特征数量: {unused_feature_count}")
            logger.info(f"   - 未使用特征: {unused_features}")
            logger.info(
                f"   - 筛选比例: {len(selected_columns) / total_features:.2%} (保留 {len(selected_columns)} 个特征，删除 {unused_feature_count} 个特征)"
            )

        # 如果没有选中特征，尝试使用rank=2的候选特征
        if len(selected_columns) == 0:
            # 获取rank=2的候选特征
            rank2_features = [idx for idx, rank in enumerate(boruta.ranking_) if rank == 2]
            if len(rank2_features) > 0:
                logger.warning("⚠️ 没有确定选中的特征，使用rank=2的候选特征")
                selected_columns = rank2_features
            else:
                logger.warning("⚠️ 没有选中任何特征，甚至没有候选特征")
                return [float('inf'), [], []]

        # 模型训练和评估 - 使用随机森林
        try:
            model = RandomForestRegressor(
                n_estimators=100,
                max_depth=5,
                n_jobs=-1,
                random_state=42
            )

            if len(selected_columns) > 0:
                model.fit(X_train[:, selected_columns], y_train[:, 2])
                y_pred = model.predict(X_test[:, selected_columns])
                final_mae = mean_absolute_error(y_test[:, 2], y_pred)
            else:
                final_mae = float('inf')
        except Exception as e:
            final_mae = float('inf')
            if verbose >= 1:
                logger.error(f"⚠️ 模型训练或预测失败：{e}")

        # 构造最终结果
        FR = [
            final_mae,
            [feature_names[i] for i in selected_columns],
            list(selected_columns)
        ]

        if verbose >= 1:
            logger.info(f"\n✅ 最终返回结果 FR: {FR}")
            logger.info(f"borutawithrf 总耗时: {time.time() - start_time:.2f}秒")

        return FR
    except Exception as e:
        logger.error(f"borutawithrf 执行失败: {e}")
        # 确保即使出错也能返回有效的FR格式
        return [float('inf'), [], []]
#
# # 清除Boruta缓存的函数
def clear_boruta_cache(cache_dir='boruta_cache'):
    """清除所有Boruta缓存文件"""
    try:
        import os
        import glob

        if os.path.exists(cache_dir):
            cache_files = glob.glob(os.path.join(cache_dir, 'boruta_result_*.pkl'))
            for file in cache_files:
                os.remove(file)
            logger.info(f"已清除{len(cache_files)}个缓存文件")
        else:
            logger.info("缓存目录不存在")
    except Exception as e:
        logger.error(f"清除缓存失败: {e}")


# 为了兼容旧代码而保留的原函数名
def LightGBMNew(*args, **kwargs):
    """保留原函数名以兼容现有代码"""
    logger.warning("LightGBMNew函数已重命名为BorutaWithXGBoost，请更新调用")
    return BorutaWithXGBoost(*args, **kwargs)


# 导出主要函数，便于在main.py中调用
def get_feature_selector(method='xgboost', **kwargs):
    """
    获取指定类型的特征选择器

    参数:
        method: 特征选择方法 ('xgboost', 'random_forest', 'simple_xgboost', 'borutawithrf')
        **kwargs: 传递给具体特征选择函数的额外参数

    返回:
        特征选择函数
    """
    methods = {
        'xgboost': BorutaWithXGBoost,
        'random_forest': BorutaWithRF,
        'simple_xgboost': Boruta_Simple_XGBoost,
        'borutawithrf': borutawithrf
    }

    if method not in methods:
        raise ValueError(f"不支持的特征选择方法: {method}")

    return methods[method]


# 无特征选择方法 - 直接返回所有特征
def NoFeatureSelection(Train, Val, TrainT, Test, header, catId, verbose=1):
    """
    不进行特征筛选，直接返回所有特征

    参数:
        Train: 训练数据
        Val: 验证数据
        TrainT: 全部训练数据
        Test: 测试数据
        header: 特征名称列表
        catId: 分类特征的索引列表
        verbose: 日志级别

    返回:
        FR: [0.0, 所有特征名称列表, 所有特征索引列表]
    """
    try:
        if verbose >= 1:
            logger.info("开始执行NoFeatureSelection - 不进行特征筛选，使用所有特征...")

        attribNum = len(header) - 3
        feature_names = [header[i] for i in range(attribNum)]
        feature_indices = list(range(attribNum))

        if verbose >= 1:
            logger.info(f"NoFeatureSelection完成，返回所有{len(feature_indices)}个特征")

        return [0.0, feature_names, feature_indices]
    except Exception as e:
        logger.error(f"NoFeatureSelection执行失败: {e}")
        return [float('inf'), [], []]


# 优化版的基于XGBoost的Boruta特征选择，带duration特征优先选择

def BorutaWithXGBoost1(Train, Val, TrainT, Test, header, catId,
                      optimize_combination=False, max_features=20, verbose=1,
                      alpha=0.001, max_iter=15, feature_selection_strength=0.5):
    """
    优化版的基于XGBoost的Boruta特征选择，优先选择包含duration的特征

    参数:
        Train: 训练数据
        Val: 验证数据
        TrainT: 全部训练数据
        Test: 测试数据
        header: 特征名称列表
        catId: 分类特征的索引列表
        optimize_combination: 是否优化特征组合
        max_features: 考虑的最大特征数量
        verbose: 日志级别
        alpha: 显著性水平（越小越严格）
        max_iter: 最大迭代次数（默认30）
        feature_selection_strength: 特征选择强度（0.0-1.0，值越高选择的特征越少，默认1.0）

    返回:
        FR: [最佳MAE值, 选中特征名称列表, 选中特征索引列表]
    """
    try:
        if verbose >= 1:
            logger.info("开始执行优化版BorutaWithXGBoost1特征选择...")
            start_time = time.time()

        attribNum = len(header) - 3
        hd = {header[i]: i for i in range(attribNum)}  # 创建特征索引的字典

        # 数据预处理 - 优化版：更高效的数据转换
        dataTra = np.array([line1 for line in Train for line1 in line])
        X_train = dataTra[:, list(hd.values())]  # 特征数据
        y_train = dataTra[:, attribNum:attribNum + 3]  # 目标数据

        dataTest = np.array([line1 for line in Test for line1 in line])
        X_test = dataTest[:, list(hd.values())]  # 特征数据
        y_test = dataTest[:, attribNum:attribNum + 3]  # 目标数据

        # 特征筛选前统计
        feature_names = [header[i] for i in range(len(header) - 3)]
        total_features = len(feature_names)

        if verbose >= 1:
            logger.info(f"数据加载完成，训练集形状: {X_train.shape}，测试集形状: {X_test.shape}")
            logger.info(f"\n✅ 特征筛选前统计:")
            logger.info(f"   - 总特征数量: {total_features}")
            logger.info(f"   - 总特征列表: {feature_names}")

        # 使用优化的Boruta选择器，配置XGBoost参数
        boruta_selector = OptimizedBoruta(
            base_model='xgboost',
            n_estimators=100,
            max_depth=5,
            verbose=verbose - 1,  # 降低内部日志级别
            alpha=alpha,  # 传递显著性水平参数
            max_iter=max_iter  # 传递最大迭代次数参数
        )

        # 训练Boruta
        boruta_selector.fit(X_train, y_train[:, 2])

        # 首先包含所有rank=1的特征，然后按照重要性顺序查找duration
        selected_columns = []
        has_duration = False

        # 1. 首先添加所有rank=1的特征
        rank1_features = [idx for idx, rank in enumerate(boruta_selector.feature_rankings) if rank == 1]
        selected_columns.extend(rank1_features)
        selected_columns = list(set(selected_columns))

        if verbose >= 1:
            logger.info(f"✅ 首先添加所有rank=1的特征，数量: {len(rank1_features)}")

        # 检查rank=1特征中是否包含duration
        selected_feature_names = [header[i] for i in selected_columns]
        for name in selected_feature_names:
            if 'duration' in name.lower():
                has_duration = True
                break

        if has_duration:
            if verbose >= 1:
                logger.info("✅ rank=1特征中包含duration特征，停止添加更多特征")
        else:
            if verbose >= 1:
                logger.info("⏳ rank=1特征中未包含duration特征，开始按照重要性顺序查找")

            # 2. 按照重要性顺序遍历其他特征，直到找到duration
            ranked_features = boruta_selector.get_ranked_features(feature_names)

            for feature_info in ranked_features:
                if isinstance(feature_info, tuple) and len(feature_info) == 2:
                    feature_name, rank = feature_info
                    # 查找特征名称对应的索引
                    feature_idx = None
                    for i, name in enumerate(feature_names):
                        if name == feature_name:
                            feature_idx = i
                            break

                    if feature_idx is not None and feature_idx not in selected_columns:
                        selected_columns.append(feature_idx)
                        selected_columns = list(set(selected_columns))

                        # 检查是否包含duration特征
                        selected_feature_names = [header[i] for i in selected_columns]
                        for name in selected_feature_names:
                            if 'duration' in name.lower():
                                has_duration = True
                                break

                        if has_duration:
                            if verbose >= 1:
                                logger.info(f"✅ 在重要性排序中找到duration特征（排名: {rank}），停止添加更多特征")
                            break

        if not has_duration:
            if verbose >= 1:
                logger.info("⏳ 遍历所有特征后未找到duration特征，使用所有rank=2的特征")
            # 如果遍历完所有特征仍未找到，使用rank=2的候选特征
            rank2_features = [idx for idx, rank in enumerate(boruta_selector.feature_rankings) if rank == 2]
            if len(rank2_features) > 0:
                logger.warning("⚠️ 没有找到包含duration的特征，使用rank=2的候选特征")
                selected_columns = rank2_features
            else:
                logger.warning("⚠️ 没有选中任何特征，甚至没有候选特征")
                selected_columns = list(range(total_features))

        if verbose >= 1:
            # 计算未使用的特征
            unused_feature_count = total_features - len(selected_columns)
            unused_features = [header[i] for i in range(total_features) if i not in selected_columns]

            logger.info(f"\n✅ 特征筛选后统计 (Boruta):")
            logger.info(f"   - 筛选后特征数量: {len(selected_columns)}")
            logger.info(f"   - 筛选后特征列表: {[header[i] for i in selected_columns]}")
            logger.info(f"   - 筛选后特征索引: {list(selected_columns)}")
            logger.info(f"   - 未使用特征数量: {unused_feature_count}")
            logger.info(f"   - 未使用特征: {unused_features}")
            logger.info(
                f"   - 筛选比例: {len(selected_columns) / total_features:.2%} (保留 {len(selected_columns)} 个特征，删除 {unused_feature_count} 个特征)")

        # 特征排名
        ranked_features = boruta_selector.get_ranked_features(feature_names)

        if verbose >= 1:
            logger.info("\n✅ Boruta 选中的特征及其排名：")
            for feature, rank in ranked_features[:15]:  # 只显示前15个特征
                logger.info(f" - 特征：{feature}, 排名：{rank}")

        # 使用所有选中特征进行训练和评估
        xgboost_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            objective='reg:squarederror',
            tree_method='hist',
            n_jobs=-1,
            random_state=42
        )

        X_train_selected = X_train[:, selected_columns]
        X_test_selected = X_test[:, selected_columns]

        xgboost_model.fit(X_train_selected, y_train[:, 2])
        y_pred = xgboost_model.predict(X_test_selected)
        total_mae = mean_absolute_error(y_test[:, 2], y_pred)

        # 可视化XGBoost模型结构
        if verbose >= 1:
            try:
                # 创建可视化目录
                viz_dir = 'model_visualizations'
                os.makedirs(viz_dir, exist_ok=True)

                # 生成模型结构图（使用前3棵树作为示例）
                num_trees = min(3, xgboost_model.n_estimators)
                for i in range(num_trees):
                    # 简化参数传递，避免feature_names格式问题
                    tree_graph = xgb.to_graphviz(xgboost_model, num_trees=i, rankdir='UT')
                    tree_graph.render(os.path.join(viz_dir, f'xgboost_tree_{i}'), format='png', cleanup=True)

                # 生成模型特征重要性图（另一种形式）
                plt.figure(figsize=(12, 8))
                xgb.plot_importance(xgboost_model,
                                    importance_type='weight',
                                    max_num_features=20,
                                    title='',
                                    xlabel='特征重要性',
                                    ylabel='特征')
                # 加粗加大坐标轴标签和刻度
                plt.xlabel('特征重要性', fontweight='bold', fontsize=20)
                plt.ylabel('特征', fontweight='bold', fontsize=20)
                plt.xticks(fontweight='bold', fontsize=16)
                plt.yticks(fontweight='bold', fontsize=16)
                plt.title('XGBoost模型特征重要性', fontweight='bold', fontsize=24)
                plt.tight_layout()
                plt.savefig(os.path.join(viz_dir, 'xgboost_model_importance.png'))
                plt.close()

                logger.info("XGBoost模型结构可视化完成")
                logger.info(f"模型结构图已保存到: {viz_dir}")
            except Exception as e:
                logger.warning(f"模型结构可视化出错: {e}")

        best_combination_mae = total_mae
        best_combination = selected_columns

        if verbose >= 1:
            logger.info(f"\n使用所有选中特征的MAE：{total_mae:.4f}")
            logger.info(f"使用的特征：{[header[i] for i in selected_columns]}")

        # 如果需要优化特征组合
        if optimize_combination and len(selected_columns) > 1:
            # 限制特征组合的最大数量，避免计算量过大
            max_combination_size = min(5, len(selected_columns))

            if verbose >= 1:
                logger.info(f"\n开始优化特征组合 (最多{max_combination_size}个特征)...")
                comb_start_time = time.time()

            # 只考虑2到max_combination_size个特征的组合
            for n in range(2, min(max_combination_size + 1, len(selected_columns) + 1)):
                # 限制组合数量以避免计算爆炸
                max_combinations = min(50, int(1000 / n))  # 动态调整最大组合数
                comb_count = 0

                for combination in combinations(selected_columns, n):
                    comb_count += 1
                    if comb_count > max_combinations:
                        break

                    try:
                        X_train_comb = X_train[:, combination]
                        X_test_comb = X_test[:, combination]

                        # 使用轻量级模型进行快速评估
                        quick_model = xgb.XGBRegressor(
                            n_estimators=50,  # 减少树数量以加快速度
                            max_depth=3,  # 降低复杂度
                            learning_rate=0.1,
                            objective='reg:squarederror',
                            tree_method='hist',
                            n_jobs=-1,
                            random_state=42
                        )

                        quick_model.fit(X_train_comb, y_train[:, 2])
                        y_pred_comb = quick_model.predict(X_test_comb)
                        MAE_comb = mean_absolute_error(y_test[:, 2], y_pred_comb)

                        # 更新最佳组合
                        if MAE_comb < best_combination_mae:
                            best_combination_mae = MAE_comb
                            best_combination = combination
                    except Exception as e:
                        if verbose >= 2:
                            logger.warning(f"组合评估失败: {e}")
                        continue

            if verbose >= 1:
                logger.info(f"特征组合优化完成，耗时: {time.time() - comb_start_time:.2f}秒")
                logger.info(f"最佳组合 MAE：{best_combination_mae:.4f}")

        # 生成返回结果
        FR = [
            best_combination_mae,
            [header[i] for i in best_combination],
            list(best_combination)
        ]

        # 使用SHAP进行模型解释并添加可视化
        if verbose >= 1:
            try:
                explainer = shap.TreeExplainer(xgboost_model)
                shap_values = explainer.shap_values(X_train_selected)
                logger.info("SHAP值计算完成，生成可视化结果")

                # 创建可视化目录
                viz_dir = 'visualizations'
                os.makedirs(viz_dir, exist_ok=True)

                # 1. 特征排名图
                plt.figure(figsize=(12, 8))
                ranked_features = boruta_selector.get_ranked_features(feature_names)
                top_features = ranked_features[:20]  # 只显示前20个特征
                feature_names_top = [f[0] for f in top_features]
                feature_ranks_top = [f[1] for f in top_features]

                # 设置颜色：选中的特征为绿色，未选中的为灰色
                selected_feature_names = {feature_names[i] for i in best_combination}
                colors = ['green' if feature in selected_feature_names else 'gray' for feature in feature_names_top]

                plt.barh(feature_names_top, feature_ranks_top, color=colors)
                plt.xlabel('Ranking', fontweight='bold', fontsize=20)
                plt.ylabel('Feature', fontweight='bold', fontsize=20)
                # 加粗加大坐标轴刻度
                plt.xticks(fontweight='bold', fontsize=16)
                plt.yticks(fontweight='bold', fontsize=16)
                plt.title('Boruta Feature Ranking', fontweight='bold', fontsize=24)
                plt.gca().invert_yaxis()  # 排名小的在上面
                
                # 添加图例
                from matplotlib.patches import Patch
                legend_elements = [
                    Patch(facecolor='green', edgecolor='black', label='已选特征'),
                    Patch(facecolor='gray', edgecolor='black', label='未选特征')
                ]
                plt.legend(handles=legend_elements, loc='upper right')
                
                plt.tight_layout()
                plt.savefig(os.path.join(viz_dir, 'boruta_feature_ranking.png'))
                plt.close()
                logger.info("特征排名图已保存到 visualizations/boruta_feature_ranking.png")

                # 2. SHAP 摘要图
                plt.figure(figsize=(12, 8))
                shap.summary_plot(shap_values, X_train_selected,
                                  feature_names=[feature_names[i] for i in selected_columns],
                                  show=False)
                plt.title('SHAP特征重要性摘要', fontweight='bold', fontsize=24)
                plt.tight_layout()
                plt.savefig(os.path.join(viz_dir, 'shap_summary.png'))
                plt.close()
                logger.info("SHAP摘要图已保存到 visualizations/shap_summary.png")

                # 3. SHAP 热力图（如果特征数量合适）
                if len(selected_columns) <= 20:  # 限制特征数量以获得清晰的热力图
                    plt.figure(figsize=(14, 10))
                    shap.summary_plot(shap_values, X_train_selected,
                                      feature_names=[feature_names[i] for i in selected_columns],
                                      plot_type="heatmap", show=False)
                    plt.title('SHAP特征热力图', fontweight='bold', fontsize=24)
                    plt.tight_layout()
                    plt.savefig(os.path.join(viz_dir, 'shap_heatmap.png'))
                    plt.close()
                    logger.info("SHAP热力图已保存到 visualizations/shap_heatmap.png")

                # 4. XGBoost 特征重要性图
                plt.figure(figsize=(12, 8))
                plot_importance(xgboost_model,
                                importance_type='weight',
                                max_num_features=20,
                                title='')
                # 加粗加大坐标轴标签和刻度
                plt.xlabel('特征重要性', fontweight='bold', fontsize=20)
                plt.ylabel('特征', fontweight='bold', fontsize=20)
                plt.xticks(fontweight='bold', fontsize=16)
                plt.yticks(fontweight='bold', fontsize=16)
                plt.title('XGBoost特征重要性 (权重)', fontweight='bold', fontsize=24)
                plt.tight_layout()
                plt.savefig(os.path.join(viz_dir, 'xgboost_feature_importance.png'))
                plt.close()
                logger.info("XGBoost特征重要性图已保存到 visualizations/xgboost_feature_importance.png")

            except Exception as e:
                logger.warning(f"SHAP计算或可视化出错: {e}")

        if verbose >= 1:
            logger.info(f"\n✅ 最终返回结果 FR: {FR}")
            logger.info(f"BorutaWithXGBoost1 总耗时: {time.time() - start_time:.2f}秒")

        return FR
    except Exception as e:
        logger.error(f"BorutaWithXGBoost1 执行失败: {e}")
        # 确保即使出错也能返回有效的FR格式
        return [float('inf'), [], []]


# 优化版的基于XGBoost的Boruta特征选择，带duration和allduration特征优先选择

def BorutaWithXGBoost2(Train, Val, TrainT, Test, header, catId,
                      optimize_combination=False, max_features=20, verbose=1,
                      alpha=0.001, max_iter=15, feature_selection_strength=0.5):
    """
    优化版的基于XGBoost的Boruta特征选择，优先选择包含duration的特征，并确保同时包含duration和allduration

    参数:
        Train: 训练数据
        Val: 验证数据
        TrainT: 全部训练数据
        Test: 测试数据
        header: 特征名称列表
        catId: 分类特征的索引列表
        optimize_combination: 是否优化特征组合
        max_features: 考虑的最大特征数量
        verbose: 日志级别
        alpha: 显著性水平（越小越严格）
        max_iter: 最大迭代次数（默认30）
        feature_selection_strength: 特征选择强度（0.0-1.0，值越高选择的特征越少，默认1.0）

    返回:
        FR: [最佳MAE值, 选中特征名称列表, 选中特征索引列表]
    """
    try:
        if verbose >= 1:
            logger.info("开始执行优化版BorutaWithXGBoost2特征选择...")
            start_time = time.time()

        attribNum = len(header) - 3
        hd = {header[i]: i for i in range(attribNum)}  # 创建特征索引的字典

        # 数据预处理 - 优化版：更高效的数据转换
        dataTra = np.array([line1 for line in Train for line1 in line])
        X_train = dataTra[:, list(hd.values())]  # 特征数据
        y_train = dataTra[:, attribNum:attribNum + 3]  # 目标数据

        dataTest = np.array([line1 for line in Test for line1 in line])
        X_test = dataTest[:, list(hd.values())]  # 特征数据
        y_test = dataTest[:, attribNum:attribNum + 3]  # 目标数据

        # 特征筛选前统计
        feature_names = [header[i] for i in range(len(header) - 3)]
        total_features = len(feature_names)

        if verbose >= 1:
            logger.info(f"数据加载完成，训练集形状: {X_train.shape}，测试集形状: {X_test.shape}")
            logger.info(f"\n✅ 特征筛选前统计:")
            logger.info(f"   - 总特征数量: {total_features}")
            logger.info(f"   - 总特征列表: {feature_names}")

        # 使用优化的Boruta选择器，配置XGBoost参数
        boruta_selector = OptimizedBoruta(
            base_model='xgboost',
            n_estimators=100,
            max_depth=5,
            verbose=verbose - 1,  # 降低内部日志级别
            alpha=alpha,  # 传递显著性水平参数
            max_iter=max_iter  # 传递最大迭代次数参数
        )

        # 训练Boruta
        boruta_selector.fit(X_train, y_train[:, 2])

        # 首先包含所有rank=1的特征，然后按照重要性顺序查找duration
        selected_columns = []
        has_duration = False
        found_duration_type = None  # 记录找到的是duration还是allduration

        # 1. 首先添加所有rank=1的特征
        rank1_features = [idx for idx, rank in enumerate(boruta_selector.feature_rankings) if rank == 1]
        selected_columns.extend(rank1_features)
        selected_columns = list(set(selected_columns))

        if verbose >= 1:
            logger.info(f"✅ 首先添加所有rank=1的特征，数量: {len(rank1_features)}")

        # 检查rank=1特征中是否包含duration
        selected_feature_names = [header[i] for i in selected_columns]
        for name in selected_feature_names:
            if 'duration' in name.lower():
                has_duration = True
                if 'allduration' in name.lower():
                    found_duration_type = 'allduration'
                else:
                    found_duration_type = 'duration'
                break

        if has_duration:
            if verbose >= 1:
                logger.info(f"✅ rank=1特征中包含{found_duration_type}特征，停止添加更多特征")
        else:
            if verbose >= 1:
                logger.info("⏳ rank=1特征中未包含duration特征，开始按照重要性顺序查找")

            # 2. 按照重要性顺序遍历其他特征，直到找到duration
            ranked_features = boruta_selector.get_ranked_features(feature_names)

            for feature_info in ranked_features:
                if isinstance(feature_info, tuple) and len(feature_info) == 2:
                    feature_name, rank = feature_info
                    # 查找特征名称对应的索引
                    feature_idx = None
                    for i, name in enumerate(feature_names):
                        if name == feature_name:
                            feature_idx = i
                            break

                    if feature_idx is not None and feature_idx not in selected_columns:
                        selected_columns.append(feature_idx)
                        selected_columns = list(set(selected_columns))

                        # 检查是否包含duration特征
                        selected_feature_names = [header[i] for i in selected_columns]
                        for name in selected_feature_names:
                            if 'duration' in name.lower():
                                has_duration = True
                                if 'allduration' in name.lower():
                                    found_duration_type = 'allduration'
                                else:
                                    found_duration_type = 'duration'
                                break

                        if has_duration:
                            if verbose >= 1:
                                logger.info(f"✅ 在重要性排序中找到{found_duration_type}特征（排名: {rank}），停止添加更多特征")
                            break

        # 3. 找到一个duration相关特征后，检查并添加另一个（如果存在）
        if has_duration and found_duration_type:
            # 查找另一个duration相关特征
            other_duration_type = 'allduration' if found_duration_type == 'duration' else 'duration'
            other_duration_idx = -1
            
            for i, name in enumerate(feature_names):
                if other_duration_type in name.lower():
                    other_duration_idx = i
                    break
            
            if other_duration_idx != -1 and other_duration_idx not in selected_columns:
                selected_columns.append(other_duration_idx)
                selected_columns = list(set(selected_columns))
                if verbose >= 1:
                    logger.info(f"✅ 同时添加{other_duration_type}特征，索引: {other_duration_idx}")

        if not has_duration:
            if verbose >= 1:
                logger.info("⏳ 遍历所有特征后未找到duration特征，使用所有rank=2的特征")
            # 如果遍历完所有特征仍未找到，使用rank=2的候选特征
            rank2_features = [idx for idx, rank in enumerate(boruta_selector.feature_rankings) if rank == 2]
            if len(rank2_features) > 0:
                logger.warning("⚠️ 没有找到包含duration的特征，使用rank=2的候选特征")
                selected_columns = rank2_features
            else:
                logger.warning("⚠️ 没有选中任何特征，甚至没有候选特征")
                selected_columns = list(range(total_features))

        if verbose >= 1:
            # 计算未使用的特征
            unused_feature_count = total_features - len(selected_columns)
            unused_features = [header[i] for i in range(total_features) if i not in selected_columns]

            logger.info(f"\n✅ 特征筛选后统计 (Boruta):")
            logger.info(f"   - 筛选后特征数量: {len(selected_columns)}")
            logger.info(f"   - 筛选后特征列表: {[header[i] for i in selected_columns]}")
            logger.info(f"   - 筛选后特征索引: {list(selected_columns)}")
            logger.info(f"   - 未使用特征数量: {unused_feature_count}")
            logger.info(f"   - 未使用特征: {unused_features}")
            logger.info(
                f"   - 筛选比例: {len(selected_columns) / total_features:.2%} (保留 {len(selected_columns)} 个特征，删除 {unused_feature_count} 个特征)")

        # 特征排名
        ranked_features = boruta_selector.get_ranked_features(feature_names)

        if verbose >= 1:
            logger.info("\n✅ Boruta 选中的特征及其排名：")
            for feature, rank in ranked_features[:15]:  # 只显示前15个特征
                logger.info(f" - 特征：{feature}, 排名：{rank}")

        # 使用所有选中特征进行训练和评估
        xgboost_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            objective='reg:squarederror',
            tree_method='hist',
            n_jobs=-1,
            random_state=42
        )

        X_train_selected = X_train[:, selected_columns]
        X_test_selected = X_test[:, selected_columns]

        xgboost_model.fit(X_train_selected, y_train[:, 2])
        y_pred = xgboost_model.predict(X_test_selected)
        total_mae = mean_absolute_error(y_test[:, 2], y_pred)

        # 可视化XGBoost模型结构
        if verbose >= 1:
            try:
                # 创建可视化目录
                viz_dir = 'model_visualizations'
                os.makedirs(viz_dir, exist_ok=True)

                # 生成模型结构图（使用前3棵树作为示例）
                num_trees = min(3, xgboost_model.n_estimators)
                for i in range(num_trees):
                    # 简化参数传递，避免feature_names格式问题
                    tree_graph = xgb.to_graphviz(xgboost_model, num_trees=i, rankdir='UT')
                    tree_graph.render(os.path.join(viz_dir, f'xgboost_tree_{i}'), format='png', cleanup=True)

                # 生成模型特征重要性图（另一种形式）
                plt.figure(figsize=(12, 8))
                xgb.plot_importance(xgboost_model,
                                    importance_type='weight',
                                    max_num_features=20,
                                    title='',
                                    xlabel='特征重要性',
                                    ylabel='特征')
                # 加粗加大坐标轴标签和刻度
                plt.xlabel('特征重要性', fontweight='bold', fontsize=20)
                plt.ylabel('特征', fontweight='bold', fontsize=20)
                plt.xticks(fontweight='bold', fontsize=16)
                plt.yticks(fontweight='bold', fontsize=16)
                plt.title('XGBoost模型特征重要性', fontweight='bold', fontsize=24)
                plt.tight_layout()
                plt.savefig(os.path.join(viz_dir, 'xgboost_model_importance.png'))
                plt.close()

                logger.info("XGBoost模型结构可视化完成")
                logger.info(f"模型结构图已保存到: {viz_dir}")
            except Exception as e:
                logger.warning(f"模型结构可视化出错: {e}")

        best_combination_mae = total_mae
        best_combination = selected_columns

        if verbose >= 1:
            logger.info(f"\n使用所有选中特征的MAE：{total_mae:.4f}")
            logger.info(f"使用的特征：{[header[i] for i in selected_columns]}")

        # 如果需要优化特征组合
        if optimize_combination and len(selected_columns) > 1:
            # 限制特征组合的最大数量，避免计算量过大
            max_combination_size = min(5, len(selected_columns))

            if verbose >= 1:
                logger.info(f"\n开始优化特征组合 (最多{max_combination_size}个特征)...")
                comb_start_time = time.time()

            # 只考虑2到max_combination_size个特征的组合
            for n in range(2, min(max_combination_size + 1, len(selected_columns) + 1)):
                # 限制组合数量以避免计算爆炸
                max_combinations = min(50, int(1000 / n))  # 动态调整最大组合数
                comb_count = 0

                for combination in combinations(selected_columns, n):
                    comb_count += 1
                    if comb_count > max_combinations:
                        break

                    try:
                        X_train_comb = X_train[:, combination]
                        X_test_comb = X_test[:, combination]

                        # 使用轻量级模型进行快速评估
                        quick_model = xgb.XGBRegressor(
                            n_estimators=50,  # 减少树数量以加快速度
                            max_depth=3,  # 降低复杂度
                            learning_rate=0.1,
                            objective='reg:squarederror',
                            tree_method='hist',
                            n_jobs=-1,
                            random_state=42
                        )

                        quick_model.fit(X_train_comb, y_train[:, 2])
                        y_pred_comb = quick_model.predict(X_test_comb)
                        MAE_comb = mean_absolute_error(y_test[:, 2], y_pred_comb)

                        # 更新最佳组合
                        if MAE_comb < best_combination_mae:
                            best_combination_mae = MAE_comb
                            best_combination = combination
                    except Exception as e:
                        if verbose >= 2:
                            logger.warning(f"组合评估失败: {e}")
                        continue

            if verbose >= 1:
                logger.info(f"特征组合优化完成，耗时: {time.time() - comb_start_time:.2f}秒")
                logger.info(f"最佳组合 MAE：{best_combination_mae:.4f}")

        # 生成返回结果
        FR = [
            best_combination_mae,
            [header[i] for i in best_combination],
            list(best_combination)
        ]

        # 使用SHAP进行模型解释并添加可视化
        if verbose >= 1:
            try:
                explainer = shap.TreeExplainer(xgboost_model)
                shap_values = explainer.shap_values(X_train_selected)
                logger.info("SHAP值计算完成，生成可视化结果")

                # 创建可视化目录
                viz_dir = 'visualizations'
                os.makedirs(viz_dir, exist_ok=True)

                # 1. 特征排名图
                plt.figure(figsize=(12, 8))
                ranked_features = boruta_selector.get_ranked_features(feature_names)
                top_features = ranked_features[:20]  # 只显示前20个特征
                feature_names_top = [f[0] for f in top_features]
                feature_ranks_top = [f[1] for f in top_features]

                # 设置颜色：选中的特征为绿色，未选中的为灰色
                selected_feature_names = {feature_names[i] for i in best_combination}
                colors = ['green' if feature in selected_feature_names else 'gray' for feature in feature_names_top]

                plt.barh(feature_names_top, feature_ranks_top, color=colors)
                plt.xlabel('Ranking', fontweight='bold', fontsize=20)
                plt.ylabel('Feature', fontweight='bold', fontsize=20)
                # 加粗加大坐标轴刻度
                plt.xticks(fontweight='bold', fontsize=16)
                plt.yticks(fontweight='bold', fontsize=16)
                plt.title('Boruta Feature Ranking', fontweight='bold', fontsize=24)
                plt.gca().invert_yaxis()  # 排名小的在上面
                
                # 添加图例
                from matplotlib.patches import Patch
                legend_elements = [
                    Patch(facecolor='green', edgecolor='black', label='已选特征'),
                    Patch(facecolor='gray', edgecolor='black', label='未选特征')
                ]
                plt.legend(handles=legend_elements, loc='upper right')
                
                plt.tight_layout()
                plt.savefig(os.path.join(viz_dir, 'boruta_feature_ranking.png'))
                plt.close()
                logger.info("特征排名图已保存到 visualizations/boruta_feature_ranking.png")

                # 2. SHAP 摘要图
                plt.figure(figsize=(12, 8))
                shap.summary_plot(shap_values, X_train_selected,
                                  feature_names=[feature_names[i] for i in selected_columns],
                                  show=False)
                plt.title('SHAP特征重要性摘要', fontweight='bold', fontsize=24)
                plt.tight_layout()
                plt.savefig(os.path.join(viz_dir, 'shap_summary.png'))
                plt.close()
                logger.info("SHAP摘要图已保存到 visualizations/shap_summary.png")

                # 3. SHAP 热力图（如果特征数量合适）
                if len(selected_columns) <= 20:  # 限制特征数量以获得清晰的热力图
                    plt.figure(figsize=(14, 10))
                    shap.summary_plot(shap_values, X_train_selected,
                                      feature_names=[feature_names[i] for i in selected_columns],
                                      plot_type="heatmap", show=False)
                    plt.title('SHAP特征热力图', fontweight='bold', fontsize=24)
                    plt.tight_layout()
                    plt.savefig(os.path.join(viz_dir, 'shap_heatmap.png'))
                    plt.close()
                    logger.info("SHAP热力图已保存到 visualizations/shap_heatmap.png")

                # 4. XGBoost 特征重要性图
                plt.figure(figsize=(12, 8))
                plot_importance(xgboost_model,
                                importance_type='weight',
                                max_num_features=20,
                                title='')
                # 加粗加大坐标轴标签和刻度
                plt.xlabel('特征重要性', fontweight='bold', fontsize=20)
                plt.ylabel('特征', fontweight='bold', fontsize=20)
                plt.xticks(fontweight='bold', fontsize=16)
                plt.yticks(fontweight='bold', fontsize=16)
                plt.title('XGBoost特征重要性 (权重)', fontweight='bold', fontsize=24)
                plt.tight_layout()
                plt.savefig(os.path.join(viz_dir, 'xgboost_feature_importance.png'))
                plt.close()
                logger.info("XGBoost特征重要性图已保存到 visualizations/xgboost_feature_importance.png")

            except Exception as e:
                logger.warning(f"SHAP计算或可视化出错: {e}")

        if verbose >= 1:
            logger.info(f"\n✅ 最终返回结果 FR: {FR}")
            logger.info(f"BorutaWithXGBoost2 总耗时: {time.time() - start_time:.2f}秒")

        return FR
    except Exception as e:
        logger.error(f"BorutaWithXGBoost2 执行失败: {e}")
        # 确保即使出错也能返回有效的FR格式
        return [float('inf'), [], []]


# 模块版本信息
__version__ = '1.0.0'
__author__ = 'Optimized Boruta Implementation'
__all__ = [
    'BorutaWithRF',
    'BorutaWithXGBoost',
    'BorutaWithXGBoost1',
    'BorutaWithXGBoost2',
    'Boruta_Simple_XGBoost',
    'NoFeatureSelection',
    'OptimizedBoruta',
    'clear_boruta_cache',
    'get_feature_selector'
]