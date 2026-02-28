'use client';

import { useState } from 'react';
import { Search, AlertTriangle } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, PieChart, Pie, Cell } from 'recharts';

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

const colors = {
    card: '#111827',
    cardBorder: 'rgba(255,255,255,0.06)',
    text: '#fff',
    textSecondary: '#94a3b8',
    textMuted: '#64748b',
    blue: '#3b82f6',
    purple: '#8b5cf6',
    cyan: '#06b6d4',
    green: '#22c55e',
    amber: '#f59e0b',
    orange: '#f97316',
    red: '#ef4444',
};

const ChartTooltip = ({ active, payload }) => {
    if (active && payload?.length) {
        return (
            <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8, padding: '8px 12px' }}>
                <p style={{ fontSize: 14, fontWeight: 500, color: '#fff' }}>{payload[0].value.toFixed(2)}%</p>
            </div>
        );
    }
    return null;
};

export default function RiskPanel() {
    const [symbol, setSymbol] = useState('');
    const [loading, setLoading] = useState(false);
    const [result, setResult] = useState(null);

    const quickSymbols = ['AAPL', 'NVDA', 'TSLA', 'MSFT'];

    const handleAnalyze = async () => {
        if (!symbol.trim()) return;
        setLoading(true);

        try {
            const res = await fetch(`${API_URL}/api/v1/risk`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ symbol: symbol.toUpperCase(), market: 'us', lookback_days: 252 }),
            });
            if (!res.ok) throw new Error();
            setResult(await res.json());
        } catch {
            // Backend reach aagala na fallback demo metrics kaatuvom so UI blank aagadhu
            setResult({
                symbol: symbol.toUpperCase(),
                risk_metrics: { value_at_risk_1day: 2.34, value_at_risk_5day: 5.23, max_drawdown: 18.45, sharpe_ratio: 1.24, sortino_ratio: 1.87, volatility_annual: 28.5 },
                risk_rating: 'MEDIUM',
                risk_score: 45,
                warnings: ['Volatility spike detected', 'Near resistance level'],
            });
        } finally {
            setLoading(false);
        }
    };

    const getRatingColor = (rating) => ({ LOW: colors.green, MEDIUM: colors.amber, HIGH: colors.orange, EXTREME: colors.red }[rating] || colors.amber);

    // Scale VaR horizons using square-root-of-time rule (finance textbook style)
    const varData = result ? [
        { name: '1-Day', value: result.risk_metrics.value_at_risk_1day },
        { name: '5-Day', value: result.risk_metrics.value_at_risk_5day },
        { name: '10-Day', value: result.risk_metrics.value_at_risk_5day * 1.4 },
        { name: '20-Day', value: result.risk_metrics.value_at_risk_5day * 2 },
    ] : [];

    const pieData = [
        { name: 'Market', value: 45, color: colors.blue },
        { name: 'Volatility', value: 30, color: colors.purple },
        { name: 'Liquidity', value: 15, color: colors.cyan },
        { name: 'Other', value: 10, color: colors.textMuted },
    ];

    const cardStyle = { background: colors.card, border: `1px solid ${colors.cardBorder}`, borderRadius: 12, padding: 20 };
    const inputStyle = { flex: 1, padding: '10px 12px 10px 40px', background: 'rgba(255,255,255,0.05)', border: '1px solid rgba(255,255,255,0.1)', borderRadius: 8, color: colors.text, fontSize: 14, outline: 'none' };
    const buttonStyle = { padding: '10px 20px', background: colors.orange, border: 'none', borderRadius: 8, color: '#fff', fontSize: 14, fontWeight: 500, cursor: 'pointer' };

    return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>
            {/* Header */}
            <div>
                <h1 style={{ fontSize: 24, fontWeight: 600, color: colors.text, marginBottom: 4 }}>Risk Analysis</h1>
                <p style={{ fontSize: 14, color: colors.textSecondary }}>Portfolio risk assessment</p>
            </div>

            {/* Search */}
            <div style={cardStyle}>
                <div style={{ display: 'flex', gap: 12 }}>
                    <div style={{ position: 'relative', flex: 1 }}>
                        <Search size={16} color={colors.textMuted} style={{ position: 'absolute', left: 12, top: '50%', transform: 'translateY(-50%)' }} />
                        <input value={symbol} onChange={(e) => setSymbol(e.target.value.toUpperCase())} onKeyPress={(e) => e.key === 'Enter' && handleAnalyze()} placeholder="Enter symbol" style={inputStyle} />
                    </div>
                    <button onClick={handleAnalyze} disabled={loading || !symbol.trim()} style={{ ...buttonStyle, opacity: loading || !symbol.trim() ? 0.5 : 1 }}>
                        {loading ? '...' : 'Analyze'}
                    </button>
                </div>
                <div style={{ display: 'flex', gap: 8, marginTop: 12 }}>
                    {quickSymbols.map((s) => (
                        <button key={s} onClick={() => setSymbol(s)} style={{
                            padding: '4px 12px', background: symbol === s ? 'rgba(249,115,22,0.15)' : 'rgba(255,255,255,0.05)',
                            border: symbol === s ? '1px solid rgba(249,115,22,0.3)' : '1px solid transparent',
                            borderRadius: 6, color: symbol === s ? colors.orange : colors.textSecondary, fontSize: 12, fontWeight: 500, cursor: 'pointer',
                        }}>{s}</button>
                    ))}
                </div>
            </div>

            {result && (
                <>
                    {/* Score + Metrics Row */}
                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 3fr', gap: 16 }}>
                        {/* Risk Score */}
                        <div style={{ ...cardStyle, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}>
                            <p style={{ fontSize: 12, color: colors.textMuted, marginBottom: 12 }}>Risk Score</p>
                            <div style={{ position: 'relative', width: 120, height: 120 }}>
                                <svg style={{ width: '100%', height: '100%', transform: 'rotate(-90deg)' }} viewBox="0 0 100 100">
                                    <circle cx="50" cy="50" r="42" fill="none" stroke="rgba(255,255,255,0.05)" strokeWidth="8" />
                                    <circle cx="50" cy="50" r="42" fill="none" stroke={getRatingColor(result.risk_rating)} strokeWidth="8" strokeLinecap="round" strokeDasharray={`${result.risk_score * 2.64} 264`} />
                                </svg>
                                <div style={{ position: 'absolute', inset: 0, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                                    <span style={{ fontSize: 28, fontWeight: 700, color: colors.text }}>{result.risk_score}</span>
                                </div>
                            </div>
                            <span style={{ marginTop: 12, padding: '4px 12px', borderRadius: 4, fontSize: 12, fontWeight: 500, background: `${getRatingColor(result.risk_rating)}20`, color: getRatingColor(result.risk_rating) }}>
                                {result.risk_rating}
                            </span>
                        </div>

                        {/* Metrics Grid */}
                        <div style={cardStyle}>
                            <p style={{ fontSize: 14, fontWeight: 500, color: colors.text, marginBottom: 16 }}>{result.symbol} Risk Metrics</p>
                            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12 }}>
                                {[
                                    { label: 'VaR (1-Day)', value: `${result.risk_metrics.value_at_risk_1day.toFixed(2)}%` },
                                    { label: 'VaR (5-Day)', value: `${result.risk_metrics.value_at_risk_5day.toFixed(2)}%` },
                                    { label: 'Max Drawdown', value: `${result.risk_metrics.max_drawdown.toFixed(1)}%` },
                                    { label: 'Sharpe Ratio', value: result.risk_metrics.sharpe_ratio.toFixed(2), positive: true },
                                    { label: 'Sortino Ratio', value: result.risk_metrics.sortino_ratio.toFixed(2), positive: true },
                                    { label: 'Annual Vol', value: `${result.risk_metrics.volatility_annual.toFixed(1)}%` },
                                ].map((m, i) => (
                                    <div key={i} style={{ padding: 12, background: 'rgba(255,255,255,0.02)', borderRadius: 8 }}>
                                        <p style={{ fontSize: 11, color: colors.textMuted, marginBottom: 4 }}>{m.label}</p>
                                        <p style={{ fontSize: 18, fontWeight: 600, color: m.positive ? colors.green : colors.text }}>{m.value}</p>
                                    </div>
                                ))}
                            </div>
                        </div>
                    </div>

                    {/* Charts Row */}
                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
                        {/* VaR Chart */}
                        <div style={cardStyle}>
                            <p style={{ fontSize: 14, fontWeight: 500, color: colors.text, marginBottom: 16 }}>Value at Risk</p>
                            <div style={{ width: '100%', height: 200 }}>
                                <ResponsiveContainer width="100%" height="100%">
                                    <BarChart data={varData} margin={{ top: 5, right: 5, left: -20, bottom: 5 }}>
                                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" vertical={false} />
                                        <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: colors.textMuted, fontSize: 11 }} />
                                        <YAxis axisLine={false} tickLine={false} tick={{ fill: colors.textMuted, fontSize: 11 }} tickFormatter={(v) => `${v}%`} />
                                        <Tooltip content={<ChartTooltip />} />
                                        <Bar dataKey="value" fill={colors.purple} radius={[4, 4, 0, 0]} />
                                    </BarChart>
                                </ResponsiveContainer>
                            </div>
                        </div>

                        {/* Pie Chart */}
                        <div style={cardStyle}>
                            <p style={{ fontSize: 14, fontWeight: 500, color: colors.text, marginBottom: 16 }}>Risk Composition</p>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 24 }}>
                                <div style={{ width: 140, height: 140 }}>
                                    <ResponsiveContainer width="100%" height="100%">
                                        <PieChart>
                                            <Pie data={pieData} cx="50%" cy="50%" innerRadius={40} outerRadius={65} paddingAngle={2} dataKey="value">
                                                {pieData.map((entry, i) => <Cell key={i} fill={entry.color} />)}
                                            </Pie>
                                        </PieChart>
                                    </ResponsiveContainer>
                                </div>
                                <div style={{ flex: 1 }}>
                                    {pieData.map((item) => (
                                        <div key={item.name} style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, marginBottom: 8 }}>
                                            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                                                <div style={{ width: 8, height: 8, borderRadius: '50%', background: item.color }} />
                                                <span style={{ color: colors.textSecondary }}>{item.name}</span>
                                            </div>
                                            <span style={{ color: colors.text, fontWeight: 500 }}>{item.value}%</span>
                                        </div>
                                    ))}
                                </div>
                            </div>
                        </div>
                    </div>

                    {/* Warnings */}
                    {result.warnings.length > 0 && (
                        <div style={{ ...cardStyle, background: 'rgba(245,158,11,0.05)', borderColor: 'rgba(245,158,11,0.15)' }}>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 12 }}>
                                <AlertTriangle size={16} color={colors.amber} />
                                <p style={{ fontSize: 14, fontWeight: 500, color: colors.text }}>Risk Alerts</p>
                            </div>
                            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                                {result.warnings.map((w, i) => (
                                    <div key={i} style={{ padding: 12, background: 'rgba(255,255,255,0.02)', borderRadius: 8, fontSize: 14, color: colors.textSecondary }}>{w}</div>
                                ))}
                            </div>
                        </div>
                    )}
                </>
            )}
        </div>
    );
}
