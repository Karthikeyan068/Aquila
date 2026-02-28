'use client';

import { useState } from 'react';
import Sidebar from '@/components/Sidebar';
import Dashboard from '@/components/Dashboard';
import PredictionPanel from '@/components/PredictionPanel';
import RiskPanel from '@/components/RiskPanel';

const styles = {
    container: {
        minHeight: '100vh',
        backgroundColor: '#0a0e17',
    },
    main: {
        marginLeft: 220,
        minHeight: '100vh',
        padding: 24,
    },
    content: {
        maxWidth: 1200,
    },
};

export default function Home() {
    const [activeTab, setActiveTab] = useState('dashboard');

    return (
        <div style={styles.container}>
            <Sidebar activeTab={activeTab} onTabChange={setActiveTab} />
            <main style={styles.main}>
                <div style={styles.content}>
                    {activeTab === 'dashboard' && <Dashboard />}
                    {activeTab === 'predict' && <PredictionPanel />}
                    {activeTab === 'risk' && <RiskPanel />}
                </div>
            </main>
        </div>
    );
}
