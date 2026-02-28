import './globals.css';

export const metadata = {
    title: 'Aquila AI - Stock Market Intelligence',
    description: 'AI-powered stock predictions with explainable ML models',
    keywords: 'stock prediction, AI trading, machine learning, financial analysis',
};

export default function RootLayout({ children }) {
    return (
        <html lang="en" className="dark">
            <head>
                <link rel="preconnect" href="https://fonts.googleapis.com" />
                <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="" />
                <link
                    href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap"
                    rel="stylesheet"
                />
            </head>
            <body className="min-h-screen bg-dark-bg antialiased">
                <div className="flex min-h-screen">
                    {children}
                </div>
            </body>
        </html>
    );
}
