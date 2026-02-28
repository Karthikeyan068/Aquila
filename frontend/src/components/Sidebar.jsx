'use client';

import { BarChart3, Brain, Shield, TrendingUp } from 'lucide-react';

const styles = {
    sidebar: {
        position: 'fixed',
        left: 0,
        top: 0,
        height: '100vh',
        width: 220,
        backgroundColor: '#0d1117',
        borderRight: '1px solid rgba(255,255,255,0.06)',
        display: 'flex',
        flexDirection: 'column',
    },
    logoSection: {
        height: 60,
        padding: '0 20px',
        display: 'flex',
        alignItems: 'center',
        borderBottom: '1px solid rgba(255,255,255,0.06)',
    },
    logoIcon: {
        width: 32,
        height: 32,
        borderRadius: 8,
        background: 'linear-gradient(135deg, #3b82f6, #8b5cf6)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        marginRight: 12,
    },
    logoText: {
        fontSize: 18,
        fontWeight: 600,
        color: '#fff',
    },
    nav: {
        flex: 1,
        padding: 12,
    },
    navItem: {
        display: 'flex',
        alignItems: 'center',
        gap: 12,
        padding: '10px 12px',
        borderRadius: 8,
        border: 'none',
        background: 'transparent',
        color: '#94a3b8',
        fontSize: 14,
        fontWeight: 500,
        cursor: 'pointer',
        width: '100%',
        textAlign: 'left',
        marginBottom: 4,
        transition: 'all 0.15s ease',
    },
    navItemActive: {
        backgroundColor: 'rgba(59, 130, 246, 0.1)',
        color: '#60a5fa',
    },
    status: {
        padding: 16,
        borderTop: '1px solid rgba(255,255,255,0.06)',
    },
    statusDot: {
        width: 8,
        height: 8,
        borderRadius: '50%',
        backgroundColor: '#22c55e',
        marginRight: 8,
        animation: 'pulse 2s infinite',
    },
    statusText: {
        fontSize: 12,
        color: '#64748b',
    },
};

// Left navigation rail — tabs switcher + live backend indicator
export default function Sidebar({ activeTab, onTabChange }) {
    const navItems = [
        { id: 'dashboard', label: 'Dashboard', icon: BarChart3 },
        { id: 'predict', label: 'Predict', icon: Brain },
        { id: 'risk', label: 'Risk', icon: Shield },
    ];

    return (
        <aside style={styles.sidebar}>
            <div style={styles.logoSection}>
                <div style={styles.logoIcon}>
                    <TrendingUp size={16} color="#fff" />
                </div>
                <span style={styles.logoText}>Aquila</span>
            </div>

            <nav style={styles.nav}>
                {navItems.map((item) => {
                    const Icon = item.icon;
                    const isActive = activeTab === item.id;

                    return (
                        <button
                            key={item.id}
                            onClick={() => onTabChange(item.id)}
                            style={{
                                ...styles.navItem,
                                ...(isActive ? styles.navItemActive : {}),
                            }}
                            onMouseEnter={(e) => {
                                if (!isActive) e.target.style.backgroundColor = 'rgba(255,255,255,0.05)';
                            }}
                            onMouseLeave={(e) => {
                                if (!isActive) e.target.style.backgroundColor = 'transparent';
                            }}
                        >
                            <Icon size={18} />
                            <span>{item.label}</span>
                        </button>
                    );
                })}
            </nav>

            <div style={styles.status}>
                <div style={{ display: 'flex', alignItems: 'center' }}>
                    <div style={styles.statusDot} />
                    <span style={styles.statusText}>All systems online</span>
                </div>
            </div>
        </aside>
    );
}
