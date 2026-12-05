# -*- coding: utf-8 -*-
"""
inspect_and_align.py —— 勘探 12月3-5日新实验数据、识别各列物理含义、精确校准 Test data 与 reactor A/B 的时间偏移并合并对齐。
"""
import os
import numpy as np
import pandas as pd

D = r'E:\OneDrive\lebeza-shared\Test Data december 3-5'
OUT = r'e:\OneDrive\文档\2024年files\华能项目\年度进展\2026\data\reactor-pid-inversion\Dec3_5_Refit'
os.makedirs(OUT, exist_ok=True)


def load_csv(fn):
    d = pd.read_csv(os.path.join(D, fn), encoding='gb18030', low_memory=False)
    d['t'] = pd.to_datetime(d['MCGS_TIME'])
    return d


def main():
    # 1. 读取并汇总 reactor A & B
    ra = load_csv('Data for reactor A.pid,12.3.csv')
    rb = load_csv('Data for reactor B. pid,12.3.csv')
    for k, df in [('A', ra), ('B', rb)]:
        print(f'\n================ REACTOR {k} ================')
        print('Time:', df['t'].min(), '->', df['t'].max(), 'rows:', len(df))
        print('dt counts:', df['t'].diff().dt.total_seconds().value_counts().head(5).to_dict())
        print(df.drop(columns=['MCGS_TIME', 't']).describe().T[['min', '50%', 'max', 'mean']].round(3).to_string())
        key = df[['P1', 'I1', 'D1']].round(3).astype(str).agg('/'.join, axis=1)
        grp = (key != key.shift()).cumsum()
        print('PID segments:')
        for _, g in df.groupby(grp):
            dur = (g['t'].iloc[-1] - g['t'].iloc[0]).total_seconds() / 60.0
            sp = g['油浴设定温度']
            mv = g['输出值']
            if len(g) >= 3:
                print(f"  {g['t'].iloc[0]} ~ {g['t'].iloc[-1]} ({dur:6.1f}m, n={len(g):4d}) | "
                      f"P={g['P1'].iloc[0]:5.1f} I={g['I1'].iloc[0]:6.1f} D={g['D1'].iloc[0]:5.1f} | "
                      f"SP=[{sp.min():4.1f},{sp.max():4.1f}] | MV=[{mv.min():5.1f},{mv.max():5.1f}]")

    # 2. 读取并合并两份 Test data
    t1 = load_csv('Test data december 3-4, 2026.csv')
    t2 = load_csv('Test Data, Date December 4-5.csv')
    td = pd.concat([t1, t2], ignore_index=True).sort_values('t').drop_duplicates(subset=['t'], keep='last')
    print('\n================ TEST DATA (MERGED) ================')
    print('Time:', td['t'].min(), '->', td['t'].max(), 'rows:', len(td))
    print('dt counts:', td['t'].diff().dt.total_seconds().value_counts().head(5).to_dict())
    print('Test data A/B PID non-zero check:')
    for col in ['油浴A_P', '油浴A_I', '油浴A_D', '油浴A_输出功率百分比', '油浴B_P', '油浴B_I', '油浴B_D', '油浴B_输出功率百分比']:
        nz = td[col][td[col] != 0]
        print(f'  {col}: non-zero={len(nz)}, unique(head 5)={nz.unique()[:5]}')

    # 3. 精确校准时间偏移：将 Test data 与 reactor A/B 均重采样到 1s 网格，
    #    扫描 shift ∈ [-600s, +600s]（步长 1s），同时检验 reactor 哪两列分别对应 Test data 的 实际温度 / 油浴温度
    td_1s = td.set_index('t')[['A釜设定温度', 'A釜实际温度', 'A釜油浴温度', 'A釜压力',
                               'B釜设定温度', 'B釜实际温度', 'B釜油浴温度', 'B釜压力', '室温']].resample('1s').mean().interpolate(limit=15)

    specs = [
        ('A', ra, ['油浴实际温度2', '油浴实际温度12'], 'A釜实际温度', 'A釜油浴温度', 'A釜设定温度'),
        ('B', rb, ['油浴实际温度', '油浴实际温度1'], 'B釜实际温度', 'B釜油浴温度', 'B釜设定温度'),
    ]
    align_info = {}
    for k, r_df, r_cols, td_tr, td_to, td_sp in specs:
        # 粗检哪个列对应釜温、哪个列对应油浴温度
        r_10s = r_df.set_index('t')[['油浴设定温度', r_cols[0], r_cols[1], 'P1', 'I1', 'D1', '输出值']].resample('10s').mean().interpolate(limit=3)
        print(f'\n--- Time alignment for Reactor {k} ---')
        best_overall = None
        for swap in (False, True):
            c_tr = r_cols[1] if swap else r_cols[0]
            c_to = r_cols[0] if swap else r_cols[1]
            # 先粗扫 -600..600 步长 5s
            best_s, best_err = 0, 1e9
            r_idx = r_10s.index
            r_tr_v = r_10s[c_tr].values
            r_to_v = r_10s[c_to].values
            for sh in range(-600, 601, 5):
                shifted = r_idx + pd.Timedelta(seconds=sh)
                td_sub = td_1s.reindex(shifted)
                m = np.isfinite(r_tr_v) & np.isfinite(td_sub[td_tr].values) & (r_tr_v > 10) & (td_sub[td_tr].values > 10)
                if m.sum() < 500:
                    continue
                err = float(np.sqrt(np.mean((r_tr_v[m] - td_sub[td_tr].values[m]) ** 2 +
                                            (r_to_v[m] - td_sub[td_to].values[m]) ** 2)))
                if err < best_err:
                    best_err, best_s = err, sh
            # 再在 best_s ± 10s 精扫步长 1s
            for sh in range(best_s - 10, best_s + 11, 1):
                shifted = r_idx + pd.Timedelta(seconds=sh)
                td_sub = td_1s.reindex(shifted)
                m = np.isfinite(r_tr_v) & np.isfinite(td_sub[td_tr].values) & (r_tr_v > 10) & (td_sub[td_tr].values > 10)
                if m.sum() < 500:
                    continue
                err = float(np.sqrt(np.mean((r_tr_v[m] - td_sub[td_tr].values[m]) ** 2 +
                                            (r_to_v[m] - td_sub[td_to].values[m]) ** 2)))
                if err < best_err:
                    best_err, best_s = err, sh
            print(f'  mapping ({c_tr} -> {td_tr}, {c_to} -> {td_to}): best shift = {best_s:+d} s ({best_s/60:+.2f} min), joint RMSE = {best_err:.4f} °C')
            if best_overall is None or best_err < best_overall[0]:
                best_overall = (best_err, best_s, c_tr, c_to)

        err, sh, c_tr, c_to = best_overall
        # 分别打印对齐后的 Tr, To, SP RMSE
        shifted = r_10s.index + pd.Timedelta(seconds=sh)
        td_sub = td_1s.reindex(shifted)
        for rn, tn in [(c_tr, td_tr), (c_to, td_to), ('油浴设定温度', td_sp)]:
            rv, tv = r_10s[rn].values, td_sub[tn].values
            m = np.isfinite(rv) & np.isfinite(tv) & (rv > 5) & (tv > 5)
            rmse = float(np.sqrt(np.mean((rv[m] - tv[m]) ** 2)))
            maxe = float(np.max(np.abs(rv[m] - tv[m])))
            print(f'    CHECK {rn} vs {tn}: n={m.sum()}, RMSE={rmse:.4f}°C, max_abs={maxe:.3f}°C, median_diff={np.median(rv[m]-tv[m]):+.4f}°C')

        # 导出对齐后的 10s 干净表格（以 Test data 时间轴为准：t_test = t_reactor + sh）
        merged = pd.DataFrame({
            'time_test': shifted,
            'time_reactor': r_10s.index,
            'SP': r_10s['油浴设定温度'].values,
            'Tr': r_10s[c_tr].values,
            'To': r_10s[c_to].values,
            'P_panel': r_10s['P1'].values,
            'I_panel': r_10s['I1'].values,
            'D_panel': r_10s['D1'].values,
            'MV_pct': r_10s['输出值'].values,
            'SP_test': td_sub[td_sp].values,
            'Tr_test': td_sub[td_tr].values,
            'To_test': td_sub[td_to].values,
            'Pressure_MPa': td_sub[f'{k}釜压力'].values,
            'Ta': td_sub['室温'].values,
        })
        out_csv = os.path.join(OUT, f'aligned_dec3_5_{k}.csv')
        merged.to_csv(out_csv, index=False, encoding='utf-8-sig')
        align_info[k] = dict(shift_sec=sh, tr_col=c_tr, to_col=c_to, joint_rmse=err)
        print('  Saved:', out_csv, len(merged))

    import json
    with open(os.path.join(OUT, 'alignment_info.json'), 'w', encoding='utf-8') as f:
        json.dump(align_info, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
