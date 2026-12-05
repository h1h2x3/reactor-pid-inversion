# -*- coding: utf-8 -*-
"""
decode_exact_pid_and_plant.py
利用 12月3-5日 带有真实实时 MV_pct(输出值) 和 10组变化 (P1, I1, D1) 的对齐数据：
  Part 1: 直接解码仪表内部确切的 PID 控制方程（测试 ΔMV vs Δe, e*dt, Δ²Tr 等增量形式与位置形式，
          精确求出比例带分子 c、I1 换算倍率 m_I、D1 换算倍率 m_D、微分模式 pv vs err、滤波 τ_f）
  Part 2: 用真实 MV_pct 直接开环辨识无简并的油浴-釜内传热动力学模型（kh, qc0, qc1, t1, t2, t3, t4, d0, delay_s, tact）
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

OUT = r'e:\OneDrive\文档\2024年files\华能项目\年度进展\2026\data\reactor-pid-inversion\Dec3_5_Refit'


def load_aligned(k):
    df = pd.read_csv(os.path.join(OUT, f'aligned_dec3_5_{k}.csv'))
    df['time_test'] = pd.to_datetime(df['time_test'])
    df['time_reactor'] = pd.to_datetime(df['time_reactor'])
    return df


def decode_pid_exact():
    print('==================== PART 1: EXACT PID EQUATION DECODING ====================')
    # 检验增量式回归: 在未饱和 (1 < MV < umax-1) 且 PID 参数与 SP 不跳变的连续步上：
    #   ΔMV[k] = (c/P) * Δe[k] + (c/(P * m_I * I)) * e[k]*dt + (c * m_D * D / P) * Δd_filt[k]
    # 我们可以直接把 A、B 两釜全部未饱和动态步合在一起，测试不同的 (deriv_mode, tau_f)！
    data = {k: load_aligned(k) for k in 'AB'}
    umax_map = {'A': 80.0, 'B': 100.0}

    # 先打印每个釜在 SP 或 P 突变时的几行原始数据，肉眼也能直接看穿控制律！
    for k in 'AB':
        df = data[k]
        # 找 SP 阶跃的时刻
        dsp = df['SP'].diff().abs()
        jumps = np.where((dsp > 5) & (df['SP'] > 20))[0]
        print(f'\n--- Reactor {k} SP step snapshots (found {len(jumps)}) ---')
        for idx in jumps[:3]:
            sl = df.iloc[max(0, idx - 2):min(len(df), idx + 8)][['time_reactor', 'SP', 'Tr', 'To', 'P_panel', 'I_panel', 'D_panel', 'MV_pct']]
            print(sl.to_string())

    # 再在连续工作段（SP >= 30，不跨缺口，不跨 P/I/D 切换）上做完整闭环式 MV(t) 重建拟合！
    # 注意：已知 SP(t), Tr(t), P(t), I(t), D(t)，只要给定控制器参数 (c, m_I, m_D, tau_f, deriv_mode)，
    # 就可以逐点前向算出 MV_pred(t)，直接跟实测 MV_pct(t) 算 RMSE 和 R²！
    def extract_pid_runs(df, k):
        sp = df['SP'].values
        tr = df['Tr'].values
        mv = df['MV_pct'].values
        P = df['P_panel'].values
        I = df['I_panel'].values
        D = df['D_panel'].values
        dt_arr = df['time_reactor'].diff().dt.total_seconds().fillna(10.0).values
        ok = (np.isfinite(sp) & np.isfinite(tr) & np.isfinite(mv) & np.isfinite(P)
              & (sp >= 25.0) & (P > 1.0) & (I > 1.0) & (dt_arr <= 15.0))
        # 切分连续段（也在 P/I/D 变化时断开，避免切换瞬间内部状态重置的干扰）
        pid_chg = (np.abs(np.diff(P, prepend=P[0])) > 0.01) | (np.abs(np.diff(I, prepend=I[0])) > 0.01) | (np.abs(np.diff(D, prepend=D[0])) > 0.01)
        segs = []
        i, n = 0, len(ok)
        while i < n:
            if ok[i] and not pid_chg[i]:
                j = i + 1
                while j < n and ok[j] and not pid_chg[j]:
                    j += 1
                if j - i >= 30:  # >= 5 min
                    segs.append((i, j))
                i = j
            else:
                i += 1
        return segs

    def sim_mv(df, segs, umax, c, m_I, m_D, tau_f, deriv_mode='pv', anti_windup='clamp'):
        sp = df['SP'].values
        tr = df['Tr'].values
        mv = df['MV_pct'].values
        P = df['P_panel'].values
        I_p = df['I_panel'].values
        D_p = df['D_panel'].values
        dt = 10.0
        af = dt / (tau_f + dt) if tau_f > 0 else 1.0
        preds, trues = [], []
        for i0, i1 in segs:
            # 跳过段首前 2 个点防切换瞬态
            i0 = i0 + 2
            if i1 - i0 < 20:
                continue
            Kc = c / P[i0]
            Ti = m_I * I_p[i0]
            Td = m_D * D_p[i0]
            e0 = sp[i0] - tr[i0]
            # 积分项初值由首点实测 MV 锚定（确保无初值偏差）
            integ = mv[i0] / max(Kc, 1e-9) - e0
            df_val = 0.0
            prev_tr = tr[i0]
            prev_e = e0
            u_hat = np.empty(i1 - i0)
            for idx, t_i in enumerate(range(i0, i1)):
                e = sp[t_i] - tr[t_i]
                if idx > 0:
                    d_in = -(tr[t_i] - prev_tr) / dt if deriv_mode == 'pv' else (e - prev_e) / dt
                    df_val = (1.0 - af) * df_val + af * d_in
                    di = e * dt / Ti
                    raw_try = Kc * (e + integ + di + Td * df_val)
                    if anti_windup == 'clamp':
                        if not ((raw_try > umax and e > 0) or (raw_try < 0.0 and e < 0)):
                            integ += di
                    else:
                        integ += di
                raw = Kc * (e + integ + Td * df_val)
                u_hat[idx] = min(umax, max(0.0, raw))
                prev_tr = tr[t_i]
                prev_e = e
            preds.append(u_hat[1:])
            trues.append(mv[i0 + 1:i1])
        return np.concatenate(preds), np.concatenate(trues)

    segs_A = extract_pid_runs(data['A'], 'A')
    segs_B = extract_pid_runs(data['B'], 'B')
    print(f'\nExtracted PID segments: A={len(segs_A)}, B={len(segs_B)}')

    # 扫描 deriv_mode ('pv' vs 'err')，拟合 (c, m_I, m_D, tau_f)
    # 1) 分别单釜拟合；2) A、B 两釜共享同一套 (c, m_I, m_D, tau_f) 联合拟合！
    pid_results = {}
    for dm in ('pv', 'err'):
        def res_joint(x):
            c, m_I, m_D, tau_f = np.exp(x)
            pA, tA = sim_mv(data['A'], segs_A, 80.0, c, m_I, m_D, tau_f, dm)
            pB, tB = sim_mv(data['B'], segs_B, 100.0, c, m_I, m_D, tau_f, dm)
            return np.concatenate([pA - tA, pB - tB])

        best = None
        for m_I_init in (1.0, 10.0):
            x0 = np.log([100.0, m_I_init, 1.0, 30.0])
            lo = np.log([10.0, 0.05, 0.001, 1.0])
            hi = np.log([500.0, 100.0, 20.0, 600.0])
            r = least_squares(res_joint, x0, bounds=(lo, hi), loss='soft_l1', f_scale=2.0, max_nfev=400)
            if best is None or r.cost < best.cost:
                best = r
        c, m_I, m_D, tau_f = np.exp(best.x)
        pA, tA = sim_mv(data['A'], segs_A, 80.0, c, m_I, m_D, tau_f, dm)
        pB, tB = sim_mv(data['B'], segs_B, 100.0, c, m_I, m_D, tau_f, dm)
        rmseA = float(np.sqrt(np.mean((pA - tA) ** 2)))
        r2A = float(1.0 - np.sum((pA - tA) ** 2) / np.sum((tA - tA.mean()) ** 2))
        rmseB = float(np.sqrt(np.mean((pB - tB) ** 2)))
        r2B = float(1.0 - np.sum((pB - tB) ** 2) / np.sum((tB - tB.mean()) ** 2))
        print(f'  [JOINT A+B | deriv={dm}] c={c:.3f}, m_I={m_I:.4f} (=> Ti=m_I*I1_csv), m_D={m_D:.4f}, tau_f={tau_f:.1f}s | '
              f'A: RMSE={rmseA:.3f}% R2={r2A:.4f} | B: RMSE={rmseB:.3f}% R2={r2B:.4f}')
        pid_results[f'joint_{dm}'] = dict(c=c, m_I=m_I, m_D=m_D, tau_f=tau_f,
                                          rmseA=rmseA, r2A=r2A, rmseB=rmseB, r2B=r2B)

    # 也单独拟合 A 和 B 检查两釜参数是否一致
    for k, segs in [('A', segs_A), ('B', segs_B)]:
        for dm in ('pv', 'err'):
            def res_one(x):
                c, m_I, m_D, tau_f = np.exp(x)
                p, t = sim_mv(data[k], segs, umax_map[k], c, m_I, m_D, tau_f, dm)
                return p - t
            best = None
            for m_I_init in (1.0, 10.0):
                x0 = np.log([100.0, m_I_init, 1.0, 30.0])
                lo = np.log([10.0, 0.05, 0.001, 1.0])
                hi = np.log([500.0, 100.0, 20.0, 600.0])
                r = least_squares(res_one, x0, bounds=(lo, hi), loss='soft_l1', f_scale=2.0, max_nfev=400)
                if best is None or r.cost < best.cost:
                    best = r
            c, m_I, m_D, tau_f = np.exp(best.x)
            p, t = sim_mv(data[k], segs, umax_map[k], c, m_I, m_D, tau_f, dm)
            rmse = float(np.sqrt(np.mean((p - t) ** 2)))
            r2 = float(1.0 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2))
            print(f'  [SINGLE {k} | deriv={dm}] c={c:.3f}, m_I={m_I:.4f}, m_D={m_D:.4f}, tau_f={tau_f:.1f}s | RMSE={rmse:.3f}% R2={r2:.4f}')
            pid_results[f'{k}_{dm}'] = dict(c=c, m_I=m_I, m_D=m_D, tau_f=tau_f, rmse=rmse, r2=r2)

    with open(os.path.join(OUT, 'decoded_pid_law.json'), 'w', encoding='utf-8') as f:
        json.dump(pid_results, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    decode_pid_exact()
