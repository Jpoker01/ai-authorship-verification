//a trailing slash would make the request path //predict/, which the backend does not know
export const API_BASE_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '');

export const MIN_CHAR_COUNT : number = 20_000;
export const MAX_CHAR_COUNT : number = 100_000;