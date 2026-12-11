# -*- coding: utf-8 -*-
"""
V0-V5 连续仓位策略 —— 全区间回测前置数据准备脚本（路线一）

与「运行V0-V5_前置数据准备.py」的区别：
  - 原脚本：bt = 707行（2024-01-02 ~ 2026-12-03）
  - 本脚本：bt = 全量行情（约2020-07 ~ 2026-12-04，覆盖2021-2022熊市）
    起点后移到 features 第120行之后，因为 V4 的 vol_ratio/downside_ratio
    需要 120 日预热，否则 V4 信号为 NaN 会触发主代码 ValueError。

数据口径（尽量保持 2024+ 与原始结果一致）：
  - bt 行情：rotation_research_data.csv 的 open800/close800/open_div/close_div
    （与 original_backtest.csv 重叠段逐值完全一致，已验证 max diff = 0）
  - V0 position：
      2024-01-02 起 -> 用 original_backtest.csv 的原始 position（精确复刻）
      2020-01 ~ 2023-12 -> 用 5/10/20 相对动量多数投票补齐
  - 基准净值：CSI800 = nav800，Dividend = nav_div，EqualWeight = 二者等权
  - V0 净值：position * ret_div + (1-position) * ret800 累乘（同原始 strategy_ret 口径）

用法：
  C:\\ProgramData\\anaconda3\\python.exe 运行全区间回测_前置数据准备.py
输出（均带「全区间_」前缀，不覆盖已同步到 git 的短区间结果）：
  结果全区间_绩效总表.csv / 结果全区间_{name}_逐日.csv
  结果全区间_切换统计.csv / 图全区间_{NN}_诊断.png
"""

import numpy as np
import pandas as pd
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DDIR = os.path.join(BASE, 'ETF_Rotation_Research')

INITIAL_CASH = 1_000_000
TRADING_DAYS = 252
COST_RATE = 0.0005

WARMUP = 125          # V4 风险因子预热窗口（120日）+ shift(1) 缓冲，避免首日信号NaN
VOTE_WINDOWS = (5, 10, 20)

# ------------------------------------------------------------
# 1. 读取全量行情与因子长历史（两者日期完全对齐）
# ------------------------------------------------------------
raw = pd.read_csv(os.path.join(DDIR, 'rotation_research_data.csv'), encoding='utf-8-sig')
raw['date'] = pd.to_datetime(raw['date'])
raw = raw.set_index('date').sort_index()

obs = pd.read_csv(os.path.join(DDIR, 'original_backtest.csv'), encoding='utf-8-sig')
obs['date'] = pd.to_datetime(obs['date'])
obs = obs.set_index('date').sort_index()

# data：因子用全量（1678行），列名映射与主代码一致
data = pd.DataFrame(index=raw.index)
rename_map = {
    'close800': 'market_close', 'close_div': 'dividend_close',
    'open800': 'market_open', 'open_div': 'dividend_open',
    'money800': 'market_money', 'money_div': 'dividend_money',
}
for src, dst in rename_map.items():
    if src in raw.columns:
        data[dst] = raw[src].values

# ------------------------------------------------------------
# 2. 全区间 V0 信号：5/10/20 相对动量多数投票
#    2024+ 用原始 position 精确覆盖，2020-2023 用投票补齐
# ------------------------------------------------------------
P_M, P_D = raw['close800'], raw['close_div']
votes = []
for w in VOTE_WINDOWS:
    rel_mom = P_D.pct_change(w) - P_M.pct_change(w)
    votes.append(np.sign(rel_mom))
vote_sum = sum(votes)                       # -3..+3
valid = votes[0].notna() & votes[1].notna() & votes[2].notna()
pos_vote = (vote_sum > 0).astype(float)     # 多数看多红利 -> 持红利(1)
pos_vote = pos_vote.where(valid, 0.0)       # 预热期默认持800

pos = pos_vote.copy()
orig_pos = obs['position'].reindex(pos.index)
mask_orig = orig_pos.notna()
pos[mask_orig] = orig_pos[mask_orig]        # 2024+ 精确复刻原始 position

data['target_close'] = pos.values
data['bull_ratio'] = pos.values             # 与原前置脚本口径一致
data['bear_ratio'] = 1.0 - pos.values

# ------------------------------------------------------------
# 3. bt：回测行情从 WARMUP 之后开始，避开 V4 预热 NaN
# ------------------------------------------------------------
bt = pd.DataFrame({
    'market_open': raw['open800'], 'market_close': raw['close800'],
    'dividend_open': raw['open_div'], 'dividend_close': raw['close_div'],
}, index=raw.index)
bt = bt.iloc[WARMUP:].copy()
bt.index.name = 'date'
idx = bt.index

# ------------------------------------------------------------
# 4. 构造 results 基准（全量重算）
# ------------------------------------------------------------
def build_result(nav_values, div_weight_values, index):
    nav = pd.Series(np.asarray(nav_values, dtype=float), index=index)
    nav = nav / nav.iloc[0]
    ret = nav.pct_change().fillna(nav.iloc[0] - 1.0)
    rebuilt = (1 + ret).cumprod()
    dw = np.asarray(div_weight_values, dtype=float)
    return pd.DataFrame({
        'NAV': rebuilt.values, 'return': ret.values,
        'portfolio_value': rebuilt.values * INITIAL_CASH,
        'market_weight': 1 - dw, 'dividend_weight': dw,
        'cash': np.zeros(len(index)), 'fee': np.zeros(len(index)),
        'turnover': np.zeros(len(index)),
        'need_trade': np.zeros(len(index), dtype=int),
        'switch_count': np.zeros(len(index), dtype=int),
    }, index=index)

ret800 = raw['close800'].pct_change().fillna(0.0)
retdiv = raw['close_div'].pct_change().fillna(0.0)
# V0 也走 T日信号 T+1执行（与 V1-V5 回测引擎、聚宽口径一致），
# 否则用当日 position×当日收益会引入前视偏差，V0 收益虚高。
pos_lag = pos.shift(1)
v0_ret = pos_lag * retdiv + (1 - pos_lag) * ret800
v0_nav = (1 + v0_ret.fillna(0.0)).cumprod()

nav800 = raw['nav800'] if 'nav800' in raw.columns else raw['close800'] / raw['close800'].iloc[0]
navdiv = raw['nav_div'] if 'nav_div' in raw.columns else raw['close_div'] / raw['close_div'].iloc[0]

results = {
    'Momentum':    build_result(v0_nav.reindex(idx).values, pos_lag.reindex(idx).fillna(0.0).values, idx),
    'CSI800':      build_result(nav800.reindex(idx).values, np.zeros(len(idx)), idx),
    'Dividend':    build_result(navdiv.reindex(idx).values, np.ones(len(idx)), idx),
    'EqualWeight': build_result(
        (0.5 * nav800 / nav800.iloc[0] + 0.5 * navdiv / navdiv.iloc[0]).reindex(idx).values,
        np.full(len(idx), 0.5), idx),
}

# ------------------------------------------------------------
# 5. rebalance / performance（与短区间脚本完全一致）
# ------------------------------------------------------------
def rebalance(open_values, cash, weights):
    total = open_values.sum() + cash
    w = np.array(weights, dtype=float)
    traded = np.abs(total * w - open_values).sum() / 2.0
    fee = traded * COST_RATE
    investable = total - fee
    target_values = investable * w
    return target_values, 0.0, fee, traded


def performance(result, benchmark_return):
    nav = result['NAV']
    ret = result['return']
    total_return = nav.iloc[-1] / nav.iloc[0] - 1
    n = len(ret)
    years = n / TRADING_DAYS
    annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0.0
    annual_vol = ret.std() * np.sqrt(TRADING_DAYS)
    sharpe = annual_return / annual_vol if annual_vol > 0 else 0.0
    downside = ret[ret < 0]
    down_vol = downside.std() * np.sqrt(TRADING_DAYS) if len(downside) > 1 else 0.0
    sortino = annual_return / down_vol if down_vol > 0 else 0.0
    dd = nav / nav.cummax() - 1
    mdd = dd.min()
    calmar = annual_return / abs(mdd) if mdd < 0 else 0.0
    bench = benchmark_return.reindex(ret.index).fillna(0)
    active = ret - bench
    total_excess = active.sum()
    annual_excess = (1 + total_excess) ** (1 / years) - 1 if years > 0 else 0.0
    ir = active.mean() / active.std() * np.sqrt(TRADING_DAYS) if active.std() > 0 else 0.0
    beta = np.cov(ret, bench)[0][1] / np.var(bench) if np.var(bench) > 0 else 0.0
    div_w = result['dividend_weight'].mean() if 'dividend_weight' in result else np.nan
    fee = result['fee'].sum() if 'fee' in result else 0.0
    turnover = result['turnover'].sum() if 'turnover' in result else 0.0
    trade_days = int(result['need_trade'].sum()) if 'need_trade' in result else 0
    return {
        'Total_Return': total_return, 'Annual_Return': annual_return,
        'Total_Excess': total_excess, 'Annual_Excess': annual_excess,
        'Annual_Vol': annual_vol, 'Max_Drawdown': mdd, 'Sharpe': sharpe,
        'Sortino': sortino, 'Calmar': calmar,
        'Information_Ratio': ir, 'Beta': beta,
        'Dividend_Weight': div_w, 'Trade_Days': trade_days,
        'Total_Fee': fee, 'Annual_Turnover': turnover / years if years > 0 else 0.0,
    }


print('=' * 70)
print('全区间前置数据准备完成')
print(f'  data : {len(data)} 行（因子，2020起）')
print(f'  bt   : {len(bt)} 行（回测 {bt.index[0].date()} ~ {bt.index[-1].date()}）')
print(f'  position: 原始段 {int(mask_orig.sum())} 天 / 投票补齐 {int((~mask_orig).sum())} 天')
print(f'  results: {list(results.keys())}')
print('=' * 70)

# ------------------------------------------------------------
# 6. 执行主策略代码（V0-V5）
# ------------------------------------------------------------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
_orig_show = plt.show
_fig_counter = {'n': 0}

def _save_show(*args, **kwargs):
    for fig_num in plt.get_fignums():
        _fig_counter['n'] += 1
        f = plt.figure(fig_num)
        f.savefig(os.path.join(BASE, f'图全区间_{_fig_counter["n"]:02d}_诊断.png'),
                  dpi=110, bbox_inches='tight')
    plt.close('all')
plt.show = _save_show

target_file = os.path.join(BASE, 'ETF轮动_V0-V5连续仓位策略.py')
print(f'\n>>> 开始执行 V1-V5 策略代码: {os.path.basename(target_file)}')
with open(target_file, encoding='utf-8') as f:
    code = f.read()
exec(compile(code, target_file, 'exec'), globals())
print('\n>>> V1-V5 策略代码执行完毕')

# ------------------------------------------------------------
# 7. 导出结果（全区间前缀）
# ------------------------------------------------------------
try:
    opt_summary.to_csv(os.path.join(BASE, '结果全区间_绩效总表.csv'), encoding='utf-8-sig')
    for name, res in opt_results.items():
        res.to_csv(os.path.join(BASE, f'结果全区间_{name}_逐日.csv'), encoding='utf-8-sig')
    sw = pd.DataFrame({
        name: {
            '调仓天数': int(res['need_trade'].sum()),
            '主导仓位切换次数': int(res['switch_count'].iloc[-1]),
            '期末红利仓位': res['dividend_weight'].iloc[-1],
            '平均红利仓位': res['dividend_weight'].mean(),
        }
        for name, res in opt_results.items()
    }).T
    sw.to_csv(os.path.join(BASE, '结果全区间_切换统计.csv'), encoding='utf-8-sig')

    print('\n' + '=' * 70)
    print('=== 全区间绩效总表 ===')
    cols = ['Total_Return', 'Annual_Return', 'Annual_Excess_vs_Dividend',
            'Excess_vs_V0', 'Excess_vs_Matched', 'Max_Drawdown', 'Sharpe',
            'Sortino', 'Calmar', 'Information_Ratio', 'Beta']
    print(opt_summary[[c for c in cols if c in opt_summary.columns]].round(4).to_string())
    print('\n=== 切换统计 ===')
    print(sw.round(4).to_string())
except Exception as e:
    print('结果导出时出错:', repr(e))
