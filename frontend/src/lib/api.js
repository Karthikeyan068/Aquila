// Thin fetch wrapper for Aquila v1 endpoints (ellaa API calls inga irundhu pogum)
const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

class ApiClient {
    constructor(baseUrl = API_BASE_URL) {
        this.baseUrl = baseUrl;
    }

    async request(endpoint, options = {}) {
        const response = await fetch(`${this.baseUrl}/api/v1${endpoint}`, {
            ...options,
            headers: {
                'Content-Type': 'application/json',
                ...options.headers,
            },
        });

        if (!response.ok) {
            throw new Error(`API Error: ${response.status}`);
        }

        return response.json();
    }

    async predict(request) {
        return this.request('/predict', {
            method: 'POST',
            body: JSON.stringify(request),
        });
    }

    async analyzeRisk(request) {
        return this.request('/risk', {
            method: 'POST',
            body: JSON.stringify(request),
        });
    }

    async healthCheck() {
        return this.request('/health');
    }
}

export const api = new ApiClient();
export default api;
