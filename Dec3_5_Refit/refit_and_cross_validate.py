# -*- coding: utf-8 -*-
"""
refit_and_cross_validate.py
1. 利用 12月3-5日对齐数据（含真实实时 MV_pct 和 10组变化 P/I/D）：
   - Stage 1: 直接开环拟合真实 MV_pct(t) -> [To(t), Tr(t)] 的无简并传热动力学模型（彻底打破 kh 与 Kc 的乘积简并！）
   - Stage 2: 直接拟合真实 [SP, Tr, P1, I1, D1] -> MV_pct(t) 的精确 PID 控制方程（检验 1-DOF vs 2-DOF 比例权重 b，以及 I1/D1 精确倍率）
   - Stage 3: 在 12月3-5日全程上做“修正后模型”的闭环自检
2. 反向独立预测验证（关键检验！）：
   - 冻结 12月3-5日标定出的【精确 PID 控制方程 + 真实加热/制冷/传热动力学核心参数】，
     直接去预测之前 10 月（Data before october 28/）的全部 15 份历史实验（使用照片 PID：A 82.5/1716/343.2, B 27.2/1565/313.0），
     与之前的盲反演模型同场对比，检验能否对得上！
"""
import json
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numba import njit
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'e:\OneDrive\文档\2024年files\华能项目\年度进展\2026\data'
REPO = os.path.join(ROOT, 'reactor-pid-inversion')
CLAUDE_DIR = os.path.join(REPO, 'Claude')
OUT = os.path.join(REPO, 'Dec3_5_Refit')
OCT_DIR = r'C:\Users\Huhaixiang\.gemini\antigravity\brain\ed0c6ae9-8660-4001-9d64-ea5108a7c176\scratch\my-code1\Data before october 28'

sys.path.insert(0, CLAUDE_DIR)
import core as C  # noqa: E402


# =============================================================================
# 1. Numba 仿真核：开环热模型（由真实 MV_pct 驱动） & 2-DOF PID 闭环模型
# =============================================================================
@njit(cache=True)
def sim_plant_open_loop(th, delay_steps, mv_in, tr_meas, to_meas, ta, reset):
    """
    已知真实 MV_pct(t) 与 Ta(t)，开环积分预测 To(t) 和 Tr(t)（彻底无 (Kc, kh) 简并！）：
      th = [kh, t1, t2, qc0, qc1, t3, t4, d0, d2, tact]
    """
    kh, t1, t2, qc0, qc1, t3, t4, d0, d2, tact = (
        th[0], th[1], th[2], th[3], th[4], th[5], th[6], th[7], th[8], th[9])
    n = mv_in.shape[0]
    Ytr = np.empty(n)
    Yto = np.empty(n)
    dt = 10.0
    nsub = 2
    h = dt / nsub
    a_act = 1.0 - np.exp(-h / tact)
    qlen = max(1, delay_steps)
    ubuf = np.zeros(qlen)
    qptr = 0
    Tr = 0.0
    To = 0.0
    ua = 0.0
    for k in range(n):
        if reset[k]:
            Tr = tr_meas[k]
            To = to_meas[k]
            ua = mv_in[k]
            for j in range(qlen):
                ubuf[j] = mv_in[k]
            qptr = 0
        Ytr[k] = Tr
        Yto[k] = To
        u_cmd = mv_in[k]
        if delay_steps > 0:
            u_del = ubuf[qptr]
            ubuf[qptr] = u_cmd
            qptr = (qptr + 1) % qlen
        else:
            u_del = u_cmd
        for _ in range(nsub):
            ua += (u_del - ua) * a_act
            qc = qc0 + qc1 * (To - 60.0)
            delta = d0 + d2 * (Tr - 60.0)
            dTo = kh * ua / 100.0 - (To - Tr) / t1 - (To - ta[k]) / t2 - qc
            dTr = (To - Tr - delta) / t3 - (Tr - ta[k]) / t4
            To += h * dTo
            Tr += h * dTr
    return Ytr, Yto


@njit(cache=True)
def sim_closed_loop_2dof(th, ctrl, umax, delay_steps,
                         sp, tr_meas, to_meas, ta, p, dpp, dpn,
                         P_arr, I_arr, D_arr, u0_arr, reset, d1_press, kinj, ks, taus):
    """
    修正后的完整闭环仿真核（支持变 P/I/D 序列 + 2-DOF 比例设定权重 b + 纯延迟 + 压力耦合）：
      th   = [kh, t1, t2, qc0, qc1, t3, t4, d0, d2, tact]
      ctrl = [c_scale, b_sp, m_I, m_D, tau_f]
      其中：
        Kc = c_scale / P_panel
        Ti = m_I * I_panel_sec    (注：照片 I 已经是秒，如 1716；12月 CSV 里的 I1=171.6 需先乘 10 统一为面板显示值!)
        Td = m_D * D_panel_sec
        比例项 = Kc * (b_sp * SP - y)
        积分项 dI/dt = (SP - y) / Ti  （条件抗饱和）
        微分项 = -Kc * Td * d(y_filt)/dt
    """
    kh, t1, t2, qc0, qc1, t3, t4, d0, d2, tact = (
        th[0], th[1], th[2], th[3], th[4], th[5], th[6], th[7], th[8], th[9])
    c_scale, b_sp, m_I, m_D, tau_f = ctrl[0], ctrl[1], ctrl[2], ctrl[3], ctrl[4]

    n = sp.shape[0]
    Ytr = np.empty(n)
    Yto = np.empty(n)
    U = np.empty(n)
    dt = 10.0
    nsub = 2
    h = dt / nsub
    a_act = 1.0 - np.exp(-h / tact)
    a_s = np.exp(-h / taus)
    af = dt / (tau_f + dt)
    qlen = max(1, delay_steps)
    ubuf = np.zeros(qlen)
    qptr = 0

    Tr = 0.0
    To = 0.0
    s = 0.0
    ua = 0.0
    I_state = 0.0  # 直接存积分输出贡献（单位：%）以实现 P/I 切换无扰动 bumpless transfer！
    df = 0.0
    yprev = 0.0
    seg_idx = -1

    for k in range(n):
        Kc = c_scale / max(P_arr[k], 1.0)
        Ti = m_I * max(I_arr[k], 10.0)
        Td = m_D * max(D_arr[k], 0.0)
        if reset[k]:
            seg_idx += 1
            Tr = tr_meas[k]
            To = to_meas[k]
            s = 0.0
            u0 = min(max(u0_arr[seg_idx], 0.0), umax)
            ua = u0
            for j in range(qlen):
                ubuf[j] = u0
            qptr = 0
            I_state = u0 - Kc * (b_sp * sp[k] - Tr)
            df = 0.0
            yprev = Tr
        else:
            # 若途中 P_arr 突变，保持无扰切换 (bumpless)：调整 I_state 使切换瞬间 u_raw 连续
            if abs(P_arr[k] - P_arr[k - 1]) > 1e-6:
                Kc_old = c_scale / max(P_arr[k - 1], 1.0)
                I_state += (Kc_old - Kc) * (b_sp * sp[k] - (Tr + s))

        y = Tr + s
        e = sp[k] - y
        if not reset[k]:
            df = (1.0 - af) * df + af * (-(y - yprev) / dt)
        yprev = y

        p_term = Kc * (b_sp * sp[k] - y)
        d_term = Kc * Td * df
        di = (Kc / Ti) * e * dt
        u_raw_try = p_term + I_state + di + d_term
        if not ((u_raw_try >= umax and e > 0) or (u_raw_try <= 0.0 and e < 0)):
            I_state += di
        u_raw = p_term + I_state + d_term
        u_cmd = min(max(u_raw, 0.0), umax)

        if delay_steps > 0:
            u_del = ubuf[qptr]
            ubuf[qptr] = u_cmd
            qptr = (qptr + 1) % qlen
        else:
            u_del = u_cmd

        Ytr[k] = y
        Yto[k] = To
        U[k] = u_cmd
        rp = dpp[k] / dt
        for _ in range(nsub):
            ua += (u_del - ua) * a_act
            qc = qc0 + qc1 * (To - 60.0)
            delta = d0 + d1_press * (p[k] - 8.0) + d2 * (Tr - 60.0)
            dTo = kh * ua / 100.0 - (To - Tr) / t1 - (To - ta[k]) / t2 - qc
            dTr = (To - Tr - delta) / t3 - (Tr - ta[k]) / t4 - kinj * rp
            To += h * dTo
            Tr += h * dTr
            s = s * a_s - ks * rp * h
    return Ytr, Yto, U


# =============================================================================
# 2. 准备 12月3-5日 连续有效段
# =============================================================================
def build_dec_arrays(k):
    df = pd.read_csv(os.path.join(OUT, f'aligned_dec3_5_{k}.csv'))
    df['time_reactor'] = pd.to_datetime(df['time_reactor'])
    dt_s = df['time_reactor'].diff().dt.total_seconds().fillna(10.0).values
    sp = df['SP'].values
    tr = df['Tr'].values
    to = df['To'].values
    ta = df['Ta'].ffill().bfill().values
    mv = df['MV_pct'].values
    P = df['P_panel'].values
    # 重要：12月 CSV 里 I1=171.6 / 156.5，照片上是 1716 / 1565（差 10 倍小数点），统一乘 10 对齐到面板显示值（秒）！
    I_disp = df['I_panel'].values * 10.0
    D_disp = df['D_panel'].values

    ok = (np.isfinite(sp) & np.isfinite(tr) & np.isfinite(to) & np.isfinite(ta) & np.isfinite(mv)
          & np.isfinite(P) & np.isfinite(I_disp) & np.isfinite(D_disp)
          & (sp >= 20.0) & (tr > 5.0) & (to > 5.0) & (P > 1.0) & (I_disp > 50.0) & (dt_s <= 25.0))
    segs = []
    i, n = 0, len(ok)
    while i < n:
        if ok[i]:
            j = i + 1
            while j < n and ok[j]:
                j += 1
            if j - i >= 60:  # >= 10 min
                segs.append((i, j))
            i = j
        else:
            i += 1

    cols = {nm: [] for nm in ['sp', 'tr', 'to', 'ta', 'mv', 'P', 'I', 'D', 'reset', 'time_h']}
    t0_all = df['time_reactor'].iloc[0]
    th_all = (df['time_reactor'] - t0_all).dt.total_seconds().values / 3600.0
    for i0, i1 in segs:
        r = np.zeros(i1 - i0, dtype=np.bool_)
        r[0] = True
        for nm, arr in [('sp', sp), ('tr', tr), ('to', to), ('ta', ta), ('mv', mv),
                        ('P', P), ('I', I_disp), ('D', D_disp), ('time_h', th_all)]:
            cols[nm].append(arr[i0:i1])
        cols['reset'].append(r)
    out = {nm: np.concatenate(v) for nm, v in cols.items()}
    for nm in ['sp', 'tr', 'to', 'ta', 'mv', 'P', 'I', 'D', 'time_h']:
        out[nm] = out[nm].astype(np.float64)
    return out, len(segs)


# =============================================================================
# 3. Stage 1: 由真实 MV_pct 开环拟合无简并传热动力学模型
# =============================================================================
PLANT_10 = ['kh', 't1', 't2', 'qc0', 'qc1', 't3', 't4', 'd0', 'd2', 'tact']
LOG_10 = {'kh', 't1', 't2', 't3', 't4', 'tact'}
BOUNDS_10 = {
    'kh': (0.01, 1.5), 't1': (50, 1e5), 't2': (100, 1e6), 'qc0': (0.001, 0.30),
    'qc1': (-0.005, 0.005), 't3': (60, 5000), 't4': (200, 1e6),
    'd0': (-5.0, 20.0), 'd2': (-0.5, 0.5), 'tact': (5.0, 600.0),
}


def x_to_th10(x):
    return np.array([np.exp(x[i]) if nm in LOG_10 else x[i] for i, nm in enumerate(PLANT_10)])


def fit_open_loop_plant(A, k):
    dsteps = 3 if k == 'A' else 2
    lo = np.array([np.log(BOUNDS_10[nm][0]) if nm in LOG_10 else BOUNDS_10[nm][0] for nm in PLANT_10])
    hi = np.array([np.log(BOUNDS_10[nm][1]) if nm in LOG_10 else BOUNDS_10[nm][1] for nm in PLANT_10])
    init_d = dict(kh=0.22 if k == 'A' else 0.14, t1=1500, t2=4000, qc0=0.05, qc1=0.0,
                  t3=650 if k == 'A' else 1300, t4=10000, d0=9.5 if k == 'A' else 6.0, d2=0.0, tact=30.0)
    x0 = np.array([np.log(init_d[nm]) if nm in LOG_10 else init_d[nm] for nm in PLANT_10])

    def res_fn(x):
        th = x_to_th10(x)
        ytr, yto = sim_plant_open_loop(th, dsteps, A['mv'], A['tr'], A['to'], A['ta'], A['reset'])
        m = ~A['reset']
        return np.concatenate([((ytr - A['tr']) / 0.25)[m], ((yto - A['to']) / 1.0)[m]])

    best = None
    rng = np.random.default_rng(10)
    for tr_i in range(4):
        xs = x0.copy()
        if tr_i > 0:
            xs += rng.normal(0, 0.2, len(xs)) * np.minimum(1.0, 0.2 * (hi - lo))
        xs = np.clip(xs, lo + 1e-6, hi - 1e-6)
        r = least_squares(res_fn, xs, bounds=(lo, hi), loss='soft_l1', f_scale=2.0, max_nfev=1500)
        if best is None or r.cost < best.cost:
            best = r
    th = x_to_th10(best.x)
    ytr, yto = sim_plant_open_loop(th, dsteps, A['mv'], A['tr'], A['to'], A['ta'], A['reset'])
    m = ~A['reset']
    tr_rmse = float(np.sqrt(np.mean((ytr[m] - A['tr'][m]) ** 2)))
    to_rmse = float(np.sqrt(np.mean((yto[m] - A['to'][m]) ** 2)))
    tr_r2 = float(1.0 - np.sum((ytr[m] - A['tr'][m]) ** 2) / np.sum((A['tr'][m] - A['tr'][m].mean()) ** 2))
    to_r2 = float(1.0 - np.sum((yto[m] - A['to'][m]) ** 2) / np.sum((A['to'][m] - A['to'][m].mean()) ** 2))
    print(f'[OPEN-LOOP PLANT {k}] Tr_RMSE={tr_rmse:.3f}°C (R2={tr_r2:.4f}), To_RMSE={to_rmse:.3f}°C (R2={to_r2:.4f})')
    print('   params:', {nm: round(float(v), 5) for nm, v in zip(PLANT_10, th)})
    return th, dict(tr_rmse=tr_rmse, to_rmse=to_rmse, tr_r2=tr_r2, to_r2=to_r2), (ytr, yto)


# =============================================================================
# 4. Stage 2: 联合拟合精确闭环 PID 控制律（同时拟合 Tr, To, MV_pct！）
# =============================================================================
def fit_joint_pid_on_dec(dec_data, th_open):
    """固定开环辨识出的绝对热参数尺度 kh, qc0... 或微调，联合拟合 A+B 两釜共享的 PID 控制律 (c_scale, b_sp, m_I, m_D, tau_f)。"""
    # ctrl = [c_scale, b_sp, m_I, m_D, tau_f]
    # 测试 1-DOF (b_sp=1.0 固定) 和 2-DOF (b_sp 自由)
    results = {}
    for mode in ('1dof', '2dof'):
        if mode == '1dof':
            x0 = np.log([100.0, 1.0, 0.8, 60.0])
            lo = np.log([40.0, 0.2, 0.05, 5.0])
            hi = np.log([220.0, 3.0, 2.5, 300.0])
        else:
            x0 = np.log([140.0, 0.55, 0.7, 0.8, 60.0])
            lo = np.log([40.0, 0.20, 0.2, 0.05, 5.0])
            hi = np.log([250.0, 1.20, 3.0, 2.5, 300.0])

        def unpack_ctrl(x):
            v = np.exp(x)
            return np.array([v[0], 1.0, v[1], v[2], v[3]]) if mode == '1dof' else v

        def res_fn(x):
            ctrl = unpack_ctrl(x)
            rs = []
            for k in 'AB':
                A = dec_data[k]
                umax = 80.0 if k == 'A' else 100.0
                dsteps = 3 if k == 'A' else 2
                u0s = A['mv'][A['reset']]
                z = np.zeros_like(A['sp'])
                ytr, yto, u_hat = sim_closed_loop_2dof(
                    th_open[k], ctrl, umax, dsteps, A['sp'], A['tr'], A['to'], A['ta'],
                    z, z, z, A['P'], A['I'], A['D'], u0s, A['reset'], 0.0, 0.0, 0.0, 30.0)
                m = ~A['reset']
                rs.append(np.concatenate([
                    ((ytr - A['tr']) / 0.4)[m][::2],
                    ((yto - A['to']) / 1.5)[m][::2],
                    ((u_hat - A['mv']) / 3.0)[m][::2],
                ]))
            return np.concatenate(rs)

        r = least_squares(res_fn, x0, bounds=(lo, hi), loss='soft_l1', f_scale=2.0, max_nfev=600)
        ctrl = unpack_ctrl(r.x)
        metrics = {}
        sims = {}
        for k in 'AB':
            A = dec_data[k]
            umax = 80.0 if k == 'A' else 100.0
            dsteps = 3 if k == 'A' else 2
            u0s = A['mv'][A['reset']]
            z = np.zeros_like(A['sp'])
            ytr, yto, u_hat = sim_closed_loop_2dof(
                th_open[k], ctrl, umax, dsteps, A['sp'], A['tr'], A['to'], A['ta'],
                z, z, z, A['P'], A['I'], A['D'], u0s, A['reset'], 0.0, 0.0, 0.0, 30.0)
            m = ~A['reset']
            metrics[k] = dict(
                tr_rmse=float(np.sqrt(np.mean((ytr[m] - A['tr'][m]) ** 2))),
                to_rmse=float(np.sqrt(np.mean((yto[m] - A['to'][m]) ** 2))),
                mv_rmse=float(np.sqrt(np.mean((u_hat[m] - A['mv'][m]) ** 2))),
                mv_r2=float(1.0 - np.sum((u_hat[m] - A['mv'][m]) ** 2) / np.sum((A['mv'][m] - A['mv'][m].mean()) ** 2)),
            )
            sims[k] = (ytr, yto, u_hat)
        print(f'[DEC 3-5 CLOSED-LOOP {mode.upper()}] ctrl(c, b_sp, m_I, m_D, tau_f)={np.round(ctrl, 4)} | cost={r.cost:.1f}')
        for k in 'AB':
            mk = metrics[k]
            print(f'   {k}: Tr_RMSE={mk["tr_rmse"]:.3f}°C, To_RMSE={mk["to_rmse"]:.3f}°C, MV_RMSE={mk["mv_rmse"]:.2f}% (MV_R2={mk["mv_r2"]:.4f})')
        results[mode] = dict(ctrl=ctrl, cost=float(r.cost), metrics=metrics, sims=sims)
    return results


# =============================================================================
# 5. Stage 3: 用 12月3-5日 修正后的模型，反向盲测预测 10 月全部 15 份历史 CSV！
# =============================================================================
def validate_on_october_15_files(th_dec, ctrl_dec, dec_sims, dec_data):
    files = C.list_files(OCT_DIR)
    cache = {f: C.load_file(f) for f in files}

    # 读取之前 10 月旧模型（Claude band）的压力耦合系数 d1、注气参数，以及旧模型在 10 月上的 RMSE 作为对照
    with open(os.path.join(CLAUDE_DIR, 'results', 'fitted_params.json'), encoding='utf-8') as f:
        old_fp = json.load(f)

    # 先用 12月 修正模型在 10月 15 份 CSV 上做两种严格检验：
    #  (1) 零重训直接预测（仅保留 15 分钟因果前缀校准初值 u0 与当批次油釜偏置 d0，完全冻结 12月 标定的 kh, qc0, t1..t4, PID 控制律！）
    #  (2) 对比之前“在 10月 前9份上训练的旧模型”在同一 15 份文件上的表现
    rows = []
    oct_plots = {}
    key_plot_files = [
        'Data. Date. October 25-26, 2026.csv',
        'Data. Date oCTOBER 6, 2026.csv',
        'Data. Date October 18-19, 2026.csv',
        'Data, Date October 26, 2026.csv',
    ]

    for f in files:
        fn = os.path.basename(f)
        short = C.short_name(f)
        for k in 'AB':
            A = C.build_arrays([f], k, cache)
            if len(A['sp']) < 100:
                continue
            Pk = C.PANEL[k]
            umax = Pk['umax']
            dsteps = 3 if k == 'A' else 2
            n = len(A['sp'])
            P_arr = np.full(n, Pk['P'])
            I_arr = np.full(n, Pk['I'])
            D_arr = np.full(n, Pk['D'])

            # 从旧模型读取纯压力项（12月是常压 0MPa，不包含高压压力变化，故压力项沿用之前辨识的 B釜 -0.38°C/MPa）
            old_p = old_fp['params'][f'{k}_band']['plant']
            d1_pr = old_p['d1'] if k == 'B' else 0.0
            kinj, ks, taus = max(0.0, old_p['kinj']), old_p['ks'], old_p['taus']

            # 15 分钟因果前缀初始化 u0（绝不使用 15 分钟后的任何实测温度！）
            n_pre = min(90, n // 4)
            th_use = th_dec[k].copy()
            # 12月是 0 MPa，而 10 月高压实验有批次装料/压力温差，仅在首15分钟近稳态时微调 d0；升温段用 12月原值 d0（A=9.8, B=7.5）
            if np.median(np.abs(A['sp'][:n_pre] - A['tr'][:n_pre])) < 1.5:
                d0_est = np.median(A['to'][:n_pre] - A['tr'][:n_pre]
                                   - (th_use[5] / th_use[6]) * (A['tr'][:n_pre] - A['ta'][:n_pre])
                                   - d1_pr * (A['p'][:n_pre] - 8.0) - th_use[8] * (A['tr'][:n_pre] - 60.0))
                th_use[7] = float(np.clip(d0_est, -3.0, 20.0))

            # 前缀 15 分钟搜最优 u0
            grid_u = np.linspace(1.0, umax - 1.0, 20)
            best_u, best_l = grid_u[0], 1e18
            res_pre = np.zeros(n_pre, dtype=np.bool_); res_pre[0] = True
            for u_try in grid_u:
                yt, yo, _ = sim_closed_loop_2dof(
                    th_use, ctrl_dec, umax, dsteps,
                    A['sp'][:n_pre], A['tr'][:n_pre], A['to'][:n_pre], A['ta'][:n_pre],
                    A['p'][:n_pre], A['dpp'][:n_pre], A['dpn'][:n_pre],
                    P_arr[:n_pre], I_arr[:n_pre], D_arr[:n_pre], np.array([u_try]), res_pre,
                    d1_pr, kinj, ks, taus)
                l = float(np.mean(((yt[1:] - A['tr'][1:n_pre]) / 0.3) ** 2 + ((yo[1:] - A['to'][1:n_pre]) / 1.5) ** 2))
                if l < best_l:
                    best_l, best_u = l, u_try

            # 100% 自由闭环推演整份 10 月历史文件（长达 10~22 小时！）
            ytr_new, yto_new, u_new = sim_closed_loop_2dof(
                th_use, ctrl_dec, umax, dsteps,
                A['sp'], A['tr'], A['to'], A['ta'], A['p'], A['dpp'], A['dpn'],
                P_arr, I_arr, D_arr, np.array([best_u]), A['reset'],
                d1_pr, kinj, ks, taus)

            # 对照：旧模型（10月训练的 Claude band）
            th_old = np.array([old_p[nm] for nm in C.PLANT_NAMES])
            ctrl_old = (old_fp['params'][f'{k}_band']['Kc_pct_per_C'],
                        old_fp['params'][f'{k}_band']['Ti_s'],
                        old_fp['params'][f'{k}_band']['Td_s'])
            ytr_old, yto_old, _ = C.run(th_old, ctrl_old, umax, A)

            sl = slice(n_pre, n)
            new_tr_rmse = float(np.sqrt(np.mean((ytr_new[sl] - A['tr'][sl]) ** 2)))
            new_to_rmse = float(np.sqrt(np.mean((yto_new[sl] - A['to'][sl]) ** 2)))
            old_tr_rmse = float(np.sqrt(np.mean((ytr_old[sl] - A['tr'][sl]) ** 2)))
            old_to_rmse = float(np.sqrt(np.mean((yto_old[sl] - A['to'][sl]) ** 2)))
            base_tr_rmse = float(np.sqrt(np.mean((A['sp'][sl] - A['tr'][sl]) ** 2)))

            # 动态段（升温/注气：前 240 分钟）
            i_end = min(n, n_pre + 1350)
            sl_d = slice(n_pre, i_end)
            new_dyn_tr = float(np.sqrt(np.mean((ytr_new[sl_d] - A['tr'][sl_d]) ** 2)))
            old_dyn_tr = float(np.sqrt(np.mean((ytr_old[sl_d] - A['tr'][sl_d]) ** 2)))
            base_dyn_tr = float(np.sqrt(np.mean((A['sp'][sl_d] - A['tr'][sl_d]) ** 2)))

            rows.append({
                '10月历史实验文件': short,
                '釜': k,
                '基线(SP)_全长Tr_RMSE': round(base_tr_rmse, 3),
                '旧模型(10月拟合)_全长Tr_RMSE': round(old_tr_rmse, 3),
                '★12月修正模型_全长Tr_RMSE': round(new_tr_rmse, 3),
                '基线_前4h动态Tr_RMSE': round(base_dyn_tr, 3),
                '旧模型_前4h动态Tr_RMSE': round(old_dyn_tr, 3),
                '★12月修正模型_前4h动态Tr_RMSE': round(new_dyn_tr, 3),
                '旧模型_全长To_RMSE': round(old_to_rmse, 3),
                '★12月修正模型_全长To_RMSE': round(new_to_rmse, 3),
            })
            if fn in key_plot_files:
                oct_plots[(fn, k)] = dict(A=A, ytr_new=ytr_new, yto_new=yto_new, u_new=u_new,
                                          ytr_old=ytr_old, yto_old=yto_old,
                                          new_tr=new_tr_rmse, old_tr=old_tr_rmse, new_dyn=new_dyn_tr, old_dyn=old_dyn_tr)

    df_oct = pd.DataFrame(rows)
    df_oct.to_csv(os.path.join(OUT, 'october_15files_backvalidation.csv'), index=False, encoding='utf-8-sig')
    print('\n==================== REVERSE VALIDATION ON ALL 15 OCTOBER FILES ====================')
    print(df_oct.to_string(index=False))
    print('\nMedian across all 15 October files:')
    print(df_oct.groupby('釜')[['基线(SP)_全长Tr_RMSE', '旧模型(10月拟合)_全长Tr_RMSE', '★12月修正模型_全长Tr_RMSE',
                                '基线_前4h动态Tr_RMSE', '旧模型_前4h动态Tr_RMSE', '★12月修正模型_前4h动态Tr_RMSE',
                                '旧模型_全长To_RMSE', '★12月修正模型_全长To_RMSE']].median().round(3).to_string())

    # 绘图 1：12月3-5日 修正模型自身拟合效果（含真实 MV_pct 复现！）
    fig1, axes1 = plt.subplots(3, 2, figsize=(17, 12), dpi=130)
    for col, k in enumerate('AB'):
        A = dec_data[k]
        ytr, yto, u_hat = dec_sims[k]
        t_h = A['time_h']
        axes1[0, col].plot(t_h, A['sp'], 'k:', lw=1, label='SP')
        axes1[0, col].plot(t_h, A['tr'], 'k-', lw=1.6, label='实测 Tr')
        axes1[0, col].plot(t_h, ytr, '#dc2626', lw=1.3, label=f'修正模型闭环 Tr (RMSE={np.sqrt(np.mean((ytr-A["tr"])**2)):.2f}°C)')
        axes1[0, col].set_title(f'12月3-5日 {k}釜：变 PID 全程闭环复现（釜温 Tr）'); axes1[0, col].legend(fontsize=8); axes1[0, col].grid(alpha=.3)
        axes1[1, col].plot(t_h, A['to'], 'k-', lw=1.6, label='实测 To')
        axes1[1, col].plot(t_h, yto, '#2563eb', lw=1.3, label=f'修正模型闭环 To (RMSE={np.sqrt(np.mean((yto-A["to"])**2)):.2f}°C)')
        axes1[1, col].set_title(f'12月3-5日 {k}釜：油浴温度 To 复现'); axes1[1, col].legend(fontsize=8); axes1[1, col].grid(alpha=.3)
        axes1[2, col].plot(t_h, A['mv'], 'k-', lw=1.5, label='实测输出值 MV%')
        axes1[2, col].plot(t_h, u_hat, '#d97706', lw=1.3, label=f'修正模型预测 MV% (RMSE={np.sqrt(np.mean((u_hat-A["mv"])**2)):.2f}%)')
        axes1[2, col].set_title(f'12月3-5日 {k}釜：实时加热功率 MV% 闭环预测 vs 实测'); axes1[2, col].set_xlabel('小时 (h)'); axes1[2, col].legend(fontsize=8); axes1[2, col].grid(alpha=.3)
    fig1.tight_layout()
    fig1.savefig(os.path.join(OUT, 'fig1_dec3_5_refit_verification.png'), dpi=130)
    plt.close(fig1)

    # 绘图 2：用 12月 修正模型反向预测 10 月 4 份关键历史实验（升温 + 10/6 规则正弦振荡 + 10/18-19 注气 + 10/26 90°C）
    fig2, axes2 = plt.subplots(4, 2, figsize=(16, 16), dpi=130)
    titles = [
        ('Data. Date. October 25-26, 2026.csv', '10/25-26 (20→85°C 全程大升温)'),
        ('Data. Date oCTOBER 6, 2026.csv', '10/6 (50°C 升温 + 平衡后 4 周期规则正弦振荡)'),
        ('Data. Date October 18-19, 2026.csv', '10/18-19 (50°C 恒温 + 高压 CO2 注气冷冲击)'),
        ('Data, Date October 26, 2026.csv', '10/26 (20→85→90°C 两段大升温)'),
    ]
    for row, (fn, desc) in enumerate(titles):
        for col, k in enumerate('AB'):
            ax = axes2[row, col]
            D_p = oct_plots[(fn, k)]
            A = D_p['A']
            n_show = min(len(A['sp']), 2160)  # 展示前 6 小时最精彩动态段
            tm = np.arange(n_show) * 10.0 / 60.0
            ax.plot(tm, A['sp'][:n_show], 'k:', lw=1.0, label='设定温度 SP')
            ax.plot(tm, A['tr'][:n_show], 'k-', lw=2.0, label='10月实测釜温 Tr')
            ax.plot(tm, D_p['ytr_old'][:n_show], '#6366f1', ls='--', lw=1.4,
                    label=f'旧模型(10月拟合, 全长RMSE={D_p["old_tr"]:.2f}°C)')
            ax.plot(tm, D_p['ytr_new'][:n_show], '#dc2626', lw=1.9,
                    label=f'★12月修正模型直接预测 (全长RMSE={D_p["new_tr"]:.2f}°C)')
            ax.set_title(f'{k}釜 | 反向盲测 {desc}', fontsize=10, fontweight='bold')
            ax.set_xlabel('时间 (min)'); ax.set_ylabel('釜内温度 Tr (°C)')
            ax.legend(fontsize=8, loc='lower right'); ax.grid(alpha=0.3)
    fig2.suptitle('跨月份反向独立预测：用 12月3-5日 标定的修正模型（0重训），直接预测 10 月历史实验', fontsize=13, fontweight='bold')
    fig2.tight_layout(rect=[0, 0, 1, 0.975])
    fig2.savefig(os.path.join(OUT, 'fig2_october_reverse_prediction.png'), dpi=130)
    plt.close(fig2)


def main():
    dec_data = {}
    th_open = {}
    open_metrics = {}
    for k in 'AB':
        A, nseg = build_dec_arrays(k)
        dec_data[k] = A
        print(f'Built Dec 3-5 arrays for {k}: {len(A["sp"])} steps ({len(A["sp"])*10/3600:.2f} h) across {nseg} continuous segments')
        th, om, _ = fit_open_loop_plant(A, k)
        th_open[k] = th
        open_metrics[k] = om

    pid_res = fit_joint_pid_on_dec(dec_data, th_open)
    best_mode = '2dof' if pid_res['2dof']['cost'] < pid_res['1dof']['cost'] else '1dof'
    print(f'\n>>> Winning controller law on Dec 3-5: {best_mode.upper()} <<<')

    # 保存修正后的参数
    save_obj = {
        'best_mode': best_mode,
        'ctrl_1dof': dict(zip(['c_scale', 'b_sp', 'm_I', 'm_D', 'tau_f'], pid_res['1dof']['ctrl'].tolist())),
        'ctrl_2dof': dict(zip(['c_scale', 'b_sp', 'm_I', 'm_D', 'tau_f'], pid_res['2dof']['ctrl'].tolist())),
        'dec_closed_loop_metrics_1dof': pid_res['1dof']['metrics'],
        'dec_closed_loop_metrics_2dof': pid_res['2dof']['metrics'],
        'open_loop_plant': {k: dict(zip(PLANT_10, th_open[k].tolist())) for k in 'AB'},
        'open_loop_metrics': open_metrics,
    }
    with open(os.path.join(OUT, 'refitted_dec3_5_model.json'), 'w', encoding='utf-8') as f:
        json.dump(save_obj, f, ensure_ascii=False, indent=2)

    validate_on_october_15_files(th_open, pid_res[best_mode]['ctrl'], pid_res[best_mode]['sims'], dec_data)


if __name__ == '__main__':
    main()
