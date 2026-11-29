import { API_BASE_URL, MIN_CHAR_COUNT, MAX_CHAR_COUNT } from './config';

export interface PredictionRequest {
  text1: string;
  text2: string;
}

//description of the served model and its results on the test set
export interface ModelInfo {
  name: string;
  test_f1: number;
  test_accuracy: number;
  test_pairs: number;
}

export interface PredictionResponse {
  same_author: boolean;
  score: number;
  model: ModelInfo;
}

export class ApiError extends Error {
  statusCode?: number;
  details?: unknown;

  constructor(
    message: string,
    statusCode?: number,
    details?: unknown
  ) {
    super(message);
    this.name = 'ApiError';
    this.statusCode = statusCode;
    this.details = details;
  }
}

//the backend sends a text in "detail" for its own errors and a list for request validation errors
function getErrorMessage(statusCode: number, detail: unknown): string {
  if (typeof detail === 'string') {
    return detail;
  }
  if (statusCode === 422) {
    return `The texts were not accepted. Each text has to have ${MIN_CHAR_COUNT.toLocaleString('en-US')} to ${MAX_CHAR_COUNT.toLocaleString('en-US')} characters.`;
  }
  return `API request failed with status ${statusCode}`;
}

export async function predictAuthorship(
  text1: string,
  text2: string
): Promise<PredictionResponse> {
  try {
    //the trimmed texts are both checked and sent, so the backend counts the same characters
    const trimmedText1 = text1.trim();
    const trimmedText2 = text2.trim();
    const text1_length = trimmedText1.length;
    const text2_length = trimmedText2.length;

    if (text1_length < MIN_CHAR_COUNT ||  text2_length < MIN_CHAR_COUNT) {
      throw new ApiError(`Text has less than ${MIN_CHAR_COUNT} characters. Please provide longer text.`);
    } else if (text1_length >  MAX_CHAR_COUNT || text2_length > MAX_CHAR_COUNT) {
      throw new ApiError(`Text has more then ${MAX_CHAR_COUNT} characters. Please provide shorter text.`);
    }

    const response = await fetch(`${API_BASE_URL}/predict/`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      //convert to JSON
      body: JSON.stringify({
        text1: trimmedText1,
        text2: trimmedText2,
      }),
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new ApiError(
        getErrorMessage(response.status, errorData.detail),
        response.status,
        errorData
      );
    }

    const data: PredictionResponse = await response.json();
    return data;
  } catch (error) {
    if (error instanceof ApiError) {
      throw error;
    }

    // Network or other errors
    throw new ApiError(
      'Failed to connect to the API. Please ensure the backend is running.',
      undefined,
      error
    );
  }
}

export async function checkHealth(): Promise<boolean> {
  try {
    const response = await fetch(`${API_BASE_URL}/health`);
    return response.ok;
  } catch {
    return false;
  }
}