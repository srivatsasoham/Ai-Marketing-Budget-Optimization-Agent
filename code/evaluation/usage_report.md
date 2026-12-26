# Token Usage and Cost Analysis

- **Execution Mode**: `local` (LLM=`local-deterministic-engine`, VLM=`local-multimodal-cache`, live_api_calls=`False`)
- **Scored Requests Processed**: 500
- **Total Model API Calls**: 0
- **Total Input Tokens**: 0
- **Total Output Tokens**: 0
- **Total Tokens**: 0
- **Average Tokens per Request**: 0.0
- **Estimated Total Cost (USD)**: $0.000000
- **Estimated Cost per Request (USD)**: $0.000000

## Per-Model Breakdown

| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| local | local-deterministic-engine | 0 | 0 | 0 | 0 | $0.000000 |

## Notes
- When no external LLM/VLM API key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`) is configured, the pipeline executes using the deterministic optimization, retrieval, and cached multimodal visual-inspection engine with 0 external model API tokens.
- Creative visual observations are cached per unique media asset in `code/cache/media_vision_cache.json` to avoid repeated VLM calls.
