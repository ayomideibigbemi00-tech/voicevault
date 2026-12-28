export interface HealthStatus {
  ok: boolean;
  product: string;
  version: string;
  auth_required?: boolean;
  whisper_installed: boolean;
  whisper_backend?: string;
  whisper_model: string;
  ollama_reachable: boolean;
  llm_backend?: string;
  ollama_model: string;
  embed_model: string;
}

export interface AuthUser {
  id: string;
  name: string;
  email: string;
}

export interface RecordingSummary {
  id: string;
  title: string;
  mode: "lecture" | "meeting";
  filename: string;
  duration_sec: number;
  language: string;
  status: string;
  progress_message?: string;
  error_message?: string;
  analysis_provider?: string;
  summary: string;
  created_at: string;
  segment_count: number;
}

export interface TranscriptSegment {
  id: number;
  idx: number;
  start_sec: number;
  end_sec: number;
  speaker: string;
  text: string;
}

export interface KeyPoint {
  text: string;
  start_sec: number;
}

export interface ActionItem {
  task: string;
  owner: string;
  start_sec: number;
}

export interface Flashcard {
  question: string;
  answer: string;
  start_sec: number;
}

export interface RecordingDetail extends RecordingSummary {
  mime_type: string;
  key_points: KeyPoint[];
  action_items: ActionItem[];
  flashcards: Flashcard[];
  segments: TranscriptSegment[];
}

export interface Citation {
  segment_id: number;
  recording_id: string;
  recording_title: string;
  start_sec: number;
  end_sec: number;
  speaker: string;
  text: string;
  rrf_score?: number;
}

export interface AskResponse {
  answer: string;
  citations: Citation[];
  retrieval_mode: string;
  provider: string;
}
