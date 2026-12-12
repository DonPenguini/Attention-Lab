export interface TokenInfo {
  index: number;
  token_id: number;
  text: string;
  is_prompt: boolean;
}

export interface TopTokenProb {
  token_id: number;
  text: string;
  prob: number;
}

export interface GenerationConfig {
  temperature: number;
  top_k: number;
  top_p: number;
  max_new_tokens: number;
  seed: number | null;
}

export interface InterventionSpec {
  layers: number[];
  heads: number[] | null;
  query_positions: number[];
  key_positions: number[];
  operation: "bias" | "suppress";
  bias: number;
}

export interface GenerateResponse {
  prompt: string;
  prompt_tokens: TokenInfo[];
  generated_tokens: TokenInfo[];
  generated_text: string;
  full_text: string;
  token_ids: number[];
  next_token_top: TopTokenProb[];
  config: GenerationConfig;
  intervention_applied: boolean;
  device: string;
}

export interface PredictionComparison {
  next_token_top: TopTokenProb[];
  generated_text: string;
  token_ids: number[];
}

export interface InterveneResponse {
  prompt_tokens: TokenInfo[];
  original: PredictionComparison;
  modified: PredictionComparison;
  original_attention: number[][] | null;
  modified_attention: number[][] | null;
  attention_max_delta: number | null;
  intervention: InterventionSpec;
  config: GenerationConfig;
}

export interface ModelInfo {
  model_name: string;
  architecture: string;
  parameter_count: number;
  n_layers: number;
  n_heads: number;
  d_model: number;
  d_head: number;
  n_ctx: number;
  vocab_size: number;
  tokenizer_name: string;
  tokenizer_vocab_size: number;
  loaded: boolean;
  device: string;
  transformer_lens_api: string;
}

export interface Health {
  status: string;
  model_name: string;
  model_loaded: boolean;
  device: string;
  cuda_available: boolean;
  detail: string | null;
}
