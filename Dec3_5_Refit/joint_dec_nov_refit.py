# -*- coding: utf-8 -*-
"""
joint_dec_nov_refit.py
联合利用：
  [核心锚定集] 12月3-5日对齐数据（含真实实时 MV_pct 与 10 组变化 P/I/D，彻底打破 (Kc, kh) 尺度简并）
  [高压辅助集] E:\OneDrive\lebeza-shared\experimental data with PID parameters\ 下的 4 组高压变 PID 实验
              （Oct 30, Nov 2, Nov 13, Nov 14，无 MV% 但涵盖 40~90°C、5~15 MPa 及多组不同面板 PID）
做联合辨识，随后在两套完全未参与拟合的独立留出集上做 0 重训盲测：
  1) 11月留出集：Nov 16 + Nov 17
  2) 10月历史全集：Data before october 28/ 全部 15 份 CSV
"""
import glob
import json
import os
import shutil
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'e:\OneDrive\文档\2024年files\华能项目\年度进展\2026\data'
REPO = os.path.join(ROOT, 'reactor-pid-inversion')
CLAUDE_DIR = os.path.join(REPO, 'Claude')
OUT = os.path.join(REPO, 'Dec3_5_Refit')
OUT_LOCAL = os.path.join(ROOT, 'Dec3_5_Refit')
NOV_BASE = r'E:\OneDrive\lebeza-shared\experimental data with PID parameters'
OCT_DIR = r'C:\Users\Huhaixiang\.gemini\antigravity\brain\ed0c6ae9-8660-4001-9d64-ea5108a7c176\scratch\my-code1\Data before october 28'

sys.path.insert(0, CLAUDE_DIR)
sys.path.insert(0, OUT)
import core as C  # noqa: E402
import refit_and_cross_validate as R  # noqa: E402

NOV_TRAIN_META = [
    ('October 30 data', {'A': (36.5, 1158.0, 231.6), 'B': (16.5, 855.0, 171.0)}),
    ('November 2 data', {'A': (45.6, 1374.0, 274.8), 'B': (16.5, 855.0, 171.0)}),
    ('November 13 data', {'A': (45.6, 1374.0, 274.8), 'B': (27.2, 1565.0, 313.0)}),
    ('November 14 data', {'A': (41.2, 1327.0, 265.4), 'B': (24.7, 1672.0, 334.4)}),
]
NOV_TEST_META = [
    ('November 16 data', {'A': (82.5, 1716.0, 343.2), 'B': (27.2, 1565.0, 313.0)}),
    ('November 17 data', {'A': (82.5, 1716.0, 343.2), 'B': (27.2, 1565.0, 313.0)}),
]


def load_nov_set(meta_list, k):
    """读取 11 月子文件夹 CSV，按 10s 网格统一并附加各组对应的真实照片 (P, I, D)。"""
    items = []
    for sub, pids in meta_list:
        fs = glob.glob(os.path.join(NOV_BASE, sub, '*.csv'))
        if not fs:
            continue
        df = C.load_file(fs[0])
        A = C.build_arrays([fs[0]], k, {fs[0]: df})
        if len(A['sp']) < 60:
            continue
        n = len(A['sp'])
        P0, I0, D0 = pids[k]
        A['P_arr'] = np.full(n, P0, dtype=np.float64)
        A['I_arr'] = np.full(n, I0, dtype=np.float64)
        A['D_arr'] = np.full(n, D0, dtype=np.float64)
        items.append((sub, pids[k], A))
    return items


def fit_joint_dec_plus_nov():
    # 读取前面仅 12月 拟合结果作为初值
    with open(os.path.join(OUT, 'refitted_dec3_5_model.json'), encoding='utf-8') as f:
        dec_json = json.load(f)

    # 先确保 aligned_dec3_5_*.csv 在本地可读
    for k in 'AB':
        p_repo = os.path.join(OUT, f'aligned_dec3_5_{k}.csv')
        p_loc = os.path.join(OUT_LOCAL, f'aligned_dec3_5_{k}.csv')
        if not os.path.exists(p_repo) and os.path.exists(p_loc):
            shutil.copyfile(p_loc, p_repo)

    dec_data = {k: R.build_dec_arrays(k)[0] for k in 'AB'}
    nov_tr = {k: load_nov_set(NOV_TRAIN_META, k) for k in 'AB'}
    nov_te = {k: load_nov_set(NOV_TEST_META, k) for k in 'AB'}
    print('Loaded Nov train sets:', {k: [(x[0], len(x[2]['sp'])) for x in nov_tr[k]] for k in 'AB'})
    print('Loaded Nov test  sets:', {k: [(x[0], len(x[2]['sp'])) for x in nov_te[k]] for k in 'AB'})

    # 参数向量：
    #   ctrl (5): [c_scale, b_sp, m_I, m_D, tau_f]  (两釜共享!)
    #   每釜热模型 (13): [kh, t1, t2, qc0, qc1, t3, t4, d0, d2, tact, d1_press, kinj, ks]  (taus 固定 30s)
    #   加上 4 组 11 月训练文件的每批初始输出 u0 (每釜 4 个)
    c_init = dec_json['ctrl_2dof']
    x_ctrl0 = np.log([c_init['c_scale'], c_init['b_sp'], c_init['m_I'], c_init['m_D'], max(10.0, c_init['tau_f'])])
    lo_ctrl = np.log([50.0, 0.30, 0.40, 0.15, 5.0])
    hi_ctrl = np.log([180.0, 1.15, 2.00, 1.80, 180.0])

    # 10 个基础热参 bounds + d1_press, kinj, ks
    lo_10 = [np.log(R.BOUNDS_10[nm][0]) if nm in R.LOG_10 else R.BOUNDS_10[nm][0] for nm in R.PLANT_10]
    hi_10 = [np.log(R.BOUNDS_10[nm][1]) if nm in R.LOG_10 else R.BOUNDS_10[nm][1] for nm in R.PLANT_10]
    lo_p13 = np.array(lo_10 + [-1.2, 0.0, 0.01])
    hi_p13 = np.array(hi_10 + [0.5, 5.0, 15.0])

    x_p0 = {}
    for k in 'AB':
        op = dec_json['open_loop_plant'][k]
        v10 = [np.log(op[nm]) if nm in R.LOG_10 else op[nm] for nm in R.PLANT_10]
        x_p0[k] = np.array(v10 + [-0.35 if k == 'B' else 0.0, 0.05, 0.5])

    n_nov = {k: len(nov_tr[k]) for k in 'AB'}
    u0_init = [35.0] * n_nov['A'] + [45.0] * n_nov['B']
    lo_u0 = [2.0] * (n_nov['A'] + n_nov['B'])
    hi_u0 = [78.0] * n_nov['A'] + [98.0] * n_nov['B']

    x0 = np.concatenate([x_ctrl0, x_p0['A'], x_p0['B'], u0_init])
    lo = np.concatenate([lo_ctrl, lo_p13, lo_p13, lo_u0])
    hi = np.concatenate([hi_ctrl, hi_p13, hi_p13, hi_u0])
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)

    def unpack(x):
        ctrl = np.exp(x[:5])
        pA = x[5:18]
        pB = x[18:31]
        uA = x[31:31 + n_nov['A']]
        uB = x[31 + n_nov['A']:]
        th = {}
        extra = {}
        for k, pk in [('A', pA), ('B', pB)]:
            th[k] = R.x_to_th10(pk[:10])
            extra[k] = (pk[10], pk[11], pk[12])  # d1_press, kinj, ks
        return ctrl, th, extra, {'A': uA, 'B': uB}

    def res_fn(x):
        ctrl, th, extra, u_nov = unpack(x)
        rs = []
        for k in 'AB':
            umax = 80.0 if k == 'A' else 100.0
            dsteps = 3 if k == 'A' else 2
            d1_pr, kinj, ks = extra[k]

            # 1) 12月3-5日 核心锚定残差（同时拟合 Tr, To, 真实 MV_pct! 权重高以锚定绝对功率尺度）
            A = dec_data[k]
            u0s = A['mv'][A['reset']]
            z = np.zeros_like(A['sp'])
            ytr, yto, u_hat = R.sim_closed_loop_2dof(
                th[k], ctrl, umax, dsteps, A['sp'], A['tr'], A['to'], A['ta'],
                z, z, z, A['P'], A['I'], A['D'], u0s, A['reset'], 0.0, 0.0, 0.0, 30.0)
            m = ~A['reset']
            rs.append(np.concatenate([
                ((ytr - A['tr']) / 0.45)[m][::3],
                ((yto - A['to']) / 1.6)[m][::3],
                ((u_hat - A['mv']) / 2.8)[m][::3],
            ]))

            # 2) 11月 4 组高压辅助数据残差（拟合高压下的 Tr 与 To，学习高压传热与多组 PID 泛化）
            for idx_n, (sub, pids, An) in enumerate(nov_tr[k]):
                # 为兼容 11 月不同批次的装料偏置，采用首 15 分钟因果偏置对齐 d0（仅用于热平衡）
                th_n = th[k].copy()
                n_pre = min(90, len(An['sp']) // 4)
                if np.median(np.abs(An['sp'][:n_pre] - An['tr'][:n_pre])) < 1.5:
                    d0_e = np.median(An['to'][:n_pre] - An['tr'][:n_pre]
                                     - (th_n[5] / th_n[6]) * (An['tr'][:n_pre] - An['ta'][:n_pre])
                                     - d1_pr * (An['p'][:n_pre] - 8.0) - th_n[8] * (An['tr'][:n_pre] - 60.0))
                    th_n[7] = float(np.clip(d0_e, -3.0, 20.0))
                yt_n, yo_n, _ = R.sim_closed_loop_2dof(
                    th_n, ctrl, umax, dsteps,
                    An['sp'], An['tr'], An['to'], An['ta'], An['p'], An['dpp'], An['dpn'],
                    An['P_arr'], An['I_arr'], An['D_arr'], np.array([u_nov[k][idx_n]]), An['reset'],
                    d1_pr, kinj, ks, 30.0)
                mn = ~An['reset']
                rs.append(np.concatenate([
                    ((yt_n - An['tr']) / 0.5)[mn][::4],
                    ((yo_n - An['to']) / 2.2)[mn][::4],
                ]))
        r = np.concatenate(rs)
        r[~np.isfinite(r)] = 1e3
        return np.clip(r, -1e3, 1e3)

    t0 = time.time()
    res = least_squares(res_fn, x0, bounds=(lo, hi), loss='soft_l1', f_scale=2.0,
                        x_scale='jac', diff_step=1e-4, max_nfev=1200)
    ctrl, th, extra, _ = unpack(res.x)
    print(f'\n[JOINT DEC+NOV FIT] cost={res.cost:.1f}, sec={time.time()-t0:.1f}s')
    print('  Shared 2-DOF PID ctrl (c_scale, b_sp, m_I, m_D, tau_f):', np.round(ctrl, 4))
    for k in 'AB':
        print(f'  Plant {k}:', {nm: round(float(v), 5) for nm, v in zip(R.PLANT_10, th[k])},
              f'd1={extra[k][0]:.4f}, kinj={extra[k][1]:.4f}, ks={extra[k][2]:.4f}')

    # 1. 评估在 12月3-5日上的 MV% 与温度复现精度
    dec_eval = {}
    for k in 'AB':
        A = dec_data[k]
        umax = 80.0 if k == 'A' else 100.0
        dsteps = 3 if k == 'A' else 2
        u0s = A['mv'][A['reset']]
        z = np.zeros_like(A['sp'])
        ytr, yto, u_hat = R.sim_closed_loop_2dof(
            th[k], ctrl, umax, dsteps, A['sp'], A['tr'], A['to'], A['ta'],
            z, z, z, A['P'], A['I'], A['D'], u0s, A['reset'], 0.0, 0.0, 0.0, 30.0)
        m = ~A['reset']
        dec_eval[k] = dict(
            tr_rmse=round(float(np.sqrt(np.mean((ytr[m] - A['tr'][m]) ** 2))), 3),
            to_rmse=round(float(np.sqrt(np.mean((yto[m] - A['to'][m]) ** 2))), 3),
            mv_rmse=round(float(np.sqrt(np.mean((u_hat[m] - A['mv'][m]) ** 2))), 3),
            mv_r2=round(float(1.0 - np.sum((u_hat[m] - A['mv'][m]) ** 2) / np.sum((A['mv'][m] - A['mv'][m].mean()) ** 2)), 4),
        )
    print('  Dec 3-5 self-check:', dec_eval)

    # 2. 在 11月 独立留出集 (Nov 16 + Nov 17) 和 10月 全部 15 份历史文件上盲测，并与“仅12月模型”和“旧10月模型”对比！
    def eval_on_dataset(A, k, th_k, ctrl_k, extra_k):
        umax = 80.0 if k == 'A' else 100.0
        dsteps = 3 if k == 'A' else 2
        d1_pr, kinj, ks = extra_k
        n = len(A['sp'])
        n_pre = min(90, n // 4)
        th_u = th_k.copy()
        if np.median(np.abs(A['sp'][:n_pre] - A['tr'][:n_pre])) < 1.5:
            d0_e = np.median(A['to'][:n_pre] - A['tr'][:n_pre]
                             - (th_u[5] / th_u[6]) * (A['tr'][:n_pre] - A['ta'][:n_pre])
                             - d1_pr * (A['p'][:n_pre] - 8.0) - th_u[8] * (A['tr'][:n_pre] - 60.0))
            th_u[7] = float(np.clip(d0_e, -3.0, 20.0))
        grid_u = np.linspace(1.0, umax - 1.0, 20)
        best_u, best_l = grid_u[0], 1e18
        res_pre = np.zeros(n_pre, dtype=np.bool_); res_pre[0] = True
        for u_try in grid_u:
            yt, yo, _ = R.sim_closed_loop_2dof(
                th_u, ctrl_k, umax, dsteps,
                A['sp'][:n_pre], A['tr'][:n_pre], A['to'][:n_pre], A['ta'][:n_pre],
                A['p'][:n_pre], A['dpp'][:n_pre], A['dpn'][:n_pre],
                A['P_arr'][:n_pre], A['I_arr'][:n_pre], A['D_arr'][:n_pre], np.array([u_try]), res_pre,
                d1_pr, kinj, ks, 30.0)
            l = float(np.mean(((yt[1:] - A['tr'][1:n_pre]) / 0.3) ** 2 + ((yo[1:] - A['to'][1:n_pre]) / 1.5) ** 2))
            if l < best_l:
                best_l, best_u = l, u_try
        ytr, yto, u_hat = R.sim_closed_loop_2dof(
            th_u, ctrl_k, umax, dsteps,
            A['sp'], A['tr'], A['to'], A['ta'], A['p'], A['dpp'], A['dpn'],
            A['P_arr'], A['I_arr'], A['D_arr'], np.array([best_u]), A['reset'],
            d1_pr, kinj, ks, 30.0)
        sl = slice(n_pre, n)
        sl_d = slice(n_pre, min(n, n_pre + 1350))
        return (
            float(np.sqrt(np.mean((ytr[sl] - A['tr'][sl]) ** 2))),
            float(np.sqrt(np.mean((yto[sl] - A['to'][sl]) ** 2))),
            float(np.sqrt(np.mean((ytr[sl_d] - A['tr'][sl_d]) ** 2))),
            float(np.sqrt(np.mean((A['sp'][sl] - A['tr'][sl]) ** 2))),
            ytr, yto,
        )

    # 评估 11 月留出集 (Nov 16, Nov 17)
    nov_rows = []
    for k in 'AB':
        for sub, pids, An in nov_te[k]:
            tr_r, to_r, dyn_r, base_r, _, _ = eval_on_dataset(An, k, th[k], ctrl, extra[k])
            nov_rows.append(dict(实验=sub, 釜=k, PID=f'{pids[0]}/{int(pids[1])}/{pids[2]}',
                                 基线SP_Tr_RMSE=round(base_r, 3), 联合模型_全长Tr_RMSE=round(tr_r, 3),
                                 联合模型_前4h动态Tr_RMSE=round(dyn_r, 3), 联合模型_全长To_RMSE=round(to_r, 3)))
    df_nov_te = pd.DataFrame(nov_rows)
    print('\n=== INDEPENDENT HELD-OUT TEST ON NOV 16 & NOV 17 ===')
    print(df_nov_te.to_string(index=False))

    # 评估 10 月全部 15 份历史文件（与 12月单独模型、旧10月模型对比）
    old_oct_df = pd.read_csv(os.path.join(OUT, 'october_15files_backvalidation.csv'))
    oct_files = C.list_files(OCT_DIR)
    oct_cache = {f: C.load_file(f) for f in oct_files}
    joint_full_tr, joint_dyn_tr, joint_full_to = [], [], []
    for _, row in old_oct_df.iterrows():
        short, k = row['10月历史实验文件'], row['釜']
        f_match = [f for f in oct_files if C.short_name(f) == short][0]
        Ao = C.build_arrays([f_match], k, oct_cache)
        n = len(Ao['sp'])
        Pk = C.PANEL[k]
        Ao['P_arr'] = np.full(n, Pk['P'])
        Ao['I_arr'] = np.full(n, Pk['I'])
        Ao['D_arr'] = np.full(n, Pk['D'])
        tr_r, to_r, dyn_r, _, _, _ = eval_on_dataset(Ao, k, th[k], ctrl, extra[k])
        joint_full_tr.append(round(tr_r, 3))
        joint_dyn_tr.append(round(dyn_r, 3))
        joint_full_to.append(round(to_r, 3))

    old_oct_df['★★12月+11月联合模型_全长Tr_RMSE'] = joint_full_tr
    old_oct_df['★★12月+11月联合模型_前4h动态Tr_RMSE'] = joint_dyn_tr
    old_oct_df['★★12月+11月联合模型_全长To_RMSE'] = joint_full_to
    old_oct_df.to_csv(os.path.join(OUT, 'october_15files_3way_comparison.csv'), index=False, encoding='utf-8-sig')
    df_nov_te.to_csv(os.path.join(OUT, 'nov16_17_holdout_validation.csv'), index=False, encoding='utf-8-sig')

    print('\n=== 3-WAY COMPARISON ON 10/18~10/26 (6 STRICT UNSEEN OCTOBER HELD-OUT FILES) ===')
    late_oct = old_oct_df[old_oct_df['10月历史实验文件'].str.contains('October 18|october 20|October 23|October 25|October 26')]
    cols_show = ['10月历史实验文件', '釜', '基线(SP)_全长Tr_RMSE', '旧模型(10月拟合)_全长Tr_RMSE',
                 '★12月修正模型_全长Tr_RMSE', '★★12月+11月联合模型_全长Tr_RMSE', '★★12月+11月联合模型_全长To_RMSE']
    print(late_oct[cols_show].to_string(index=False))
    print('\nMedian across ALL 15 October files:')
    print(old_oct_df.groupby('釜')[['基线(SP)_全长Tr_RMSE', '旧模型(10月拟合)_全长Tr_RMSE',
                                    '★12月修正模型_全长Tr_RMSE', '★★12月+11月联合模型_全长Tr_RMSE',
                                    '旧模型_全长To_RMSE', '★12月修正模型_全长To_RMSE', '★★12月+11月联合模型_全长To_RMSE']].median().round(3).to_string())

    # 保存最终联合模型 JSON
    save_joint = dict(
        ctrl_2dof=dict(zip(['c_scale', 'b_sp', 'm_I', 'm_D', 'tau_f'], ctrl.tolist())),
        plant={k: {**dict(zip(R.PLANT_10, th[k].tolist())), 'd1_press': extra[k][0], 'kinj': extra[k][1], 'ks': extra[k][2]} for k in 'AB'},
        dec3_5_eval=dec_eval,
    )
    with open(os.path.join(OUT, 'joint_dec_nov_model.json'), 'w', encoding='utf-8') as f:
        json.dump(save_joint, f, ensure_ascii=False, indent=2)

    # 画三代模型演进对比柱状图 fig3_three_gen_evolution.png
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=130)
    for col, k in enumerate('AB'):
        sub = late_oct[late_oct['釜'] == k]
        x = np.arange(len(sub))
        w = 0.26
        ax = axes[col]
        ax.bar(x - w, sub['旧模型(10月拟合)_全长Tr_RMSE'], w, label='第1代：10月盲反演 (无MV%)', color='#94a3b8')
        ax.bar(x, sub['★12月修正模型_全长Tr_RMSE'], w, label='第2代：仅12月真实MV%修正', color='#2563eb')
        ax.bar(x + w, sub['★★12月+11月联合模型_全长Tr_RMSE'], w, label='第3代：12月MV% + 11月高压变PID联合', color='#dc2626')
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace('Data', '').replace('Date', '').replace('date', '').replace('2026', '').strip(' ,.') for s in sub['10月历史实验文件']],
                           rotation=15, fontsize=9)
        ax.set_ylabel('全长自由闭环 Tr RMSE (°C)')
        ax.set_title(f'{k}釜：三代模型在 10 月下旬 6 份独立留出实验上的盲测对比')
        ax.legend(fontsize=8.5); ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig3_three_gen_evolution.png'), dpi=130)
    plt.close(fig)

    # 同步到本地工作目录 Dec3_5_Refit
    for fn in ['joint_dec_nov_refit.py', 'joint_dec_nov_model.json', 'october_15files_3way_comparison.csv',
               'nov16_17_holdout_validation.csv', 'fig3_three_gen_evolution.png']:
        shutil.copyfile(os.path.join(OUT, fn), os.path.join(OUT_LOCAL, fn))


if __name__ == '__main__':
    fit_joint_dec_plus_nov()
