
"""
    groq_model_transform(model_id::String)::String

Transform OpenRouter model IDs to Groq-specific model IDs.
Handles various model mappings for Groq's native API.

# Examples
```julia
groq_model_transform("moonshotai/kimi-k2-0905")  # => "moonshotai/kimi-k2-instruct-0905"
groq_model_transform("other/model")              # => "other/model"
```
"""
function groq_model_transform(m_id::AbstractString)::AbstractString
    m_id == "moonshotai/kimi-k2-0905" && return "moonshotai/kimi-k2-instruct-0905"
    m_id == "moonshotai/kimi-k2-0905:exacto" && return "moonshotai/kimi-k2-instruct-0905"
    m_id == "meta-llama/llama-4-scout" && return "meta-llama/llama-4-scout-17b-16e-instruct"
    m_id == "meta-llama/llama-4-maverick" && return "meta-llama/llama-4-maverick-17b-128e-instruct"
    m_id == "meta-llama/llama-3.1-8b-instruct" && return "llama-3.1-8b-instant"
    m_id == "meta-llama/llama-3.3-70b-instruct" && return "llama-3.3-70b-versatile"
    m_id == "openai/gpt-oss-120b:exacto" && return "openai/gpt-oss-120b"
    return m_id
end

"""
    openai_model_transform(model_id::String)::String

Transform model IDs for OpenAI. Removes openai/ prefix and handles specific mappings.
"""
function openai_model_transform(model_id::AbstractString)::AbstractString
    # Remove provider prefix first
    base_id = strip_provider_prefix(model_id, "openai")
    
    # Handle specific mappings
    base_id == "gpt-4o:extended" && return "gpt-4o"
    base_id == "codex-mini" && return "codex-mini-latest"
    base_id == "o4-mini-high" && return "o4-mini"
    base_id == "gpt-5-chat" && return "gpt-5-chat-latest"
    base_id == "gpt-5.1-chat" && return "gpt-5.1-chat-latest"
    base_id == "o3-mini-high" && return "o3-mini"
    
    return base_id
end

"""
    anthropic_model_transform(model_id::String)::String

Transform model IDs for Anthropic. Removes anthropic/ prefix and replaces dots with dashes.
Also handles special cases and version matching.
"""
function anthropic_model_transform(model_id::AbstractString)::AbstractString
    # Remove provider prefix first
    base_id = strip_provider_prefix(model_id, "anthropic")
    
    # Remove any :thinking or other suffixes for matching
    base_id = split(base_id, ':')[1]
    
    # Replace dots with dashes in version numbers (e.g., "4.5" -> "4-5")
    base_id = replace(base_id, r"(\d+)\.(\d+)" => s"\1-\2")
    
    # Handle specific model mappings to match native API format
    # Note: We return the base transformed ID, not the full dated version
    # The matching logic should handle partial matching
    base_id == "claude-3-opus" && return "claude-3-opus-20240229"
    base_id == "claude-3-haiku" && return "claude-3-haiku-20240307"
    base_id == "claude-3-5-haiku" && return "claude-3-5-haiku-20241022"
    base_id == "claude-3-7-sonnet" && return "claude-3-7-sonnet-20250219"
    base_id == "claude-sonnet-4" && return "claude-sonnet-4-20250514"
    base_id == "claude-opus-4" && return "claude-opus-4-20250514"
    base_id == "claude-opus-4-1" && return "claude-opus-4-1-20250805"
    base_id == "claude-opus-4-6" && return "claude-opus-4-6"
    base_id == "claude-sonnet-4-5" && return "claude-sonnet-4-5-20250929"
    base_id == "claude-haiku-4-5" && return "claude-haiku-4-5-20251001"
    
    return base_id
end

"""
    bedrock_eu_model_transform(model_id)

Bedrock EU inference profile id: `anthropic/claude-haiku-5.5` → `eu.anthropic.claude-haiku-5-5`;
dated legacy ids get Bedrock's `-v1:0` (`…haiku-4-5-20251001` → `…-20251001-v1:0`).
"""
function bedrock_eu_model_transform(model_id::AbstractString)::AbstractString
    id = anthropic_model_transform(model_id)
    occursin(r"-\d{8}$", id) && (id *= "-v1:0")
    return "eu.anthropic." * id
end

"""
    vertex_model_transform(model_id)

Vertex AI Claude id: bare dashed name, no date (`anthropic/claude-haiku-4.5` → `claude-haiku-4-5`).
"""
vertex_model_transform(model_id::AbstractString)::AbstractString =
    replace(anthropic_model_transform(model_id), r"-\d{8}$" => "")

"""
    google_model_transform(model_id::String)::String

Transform model IDs for Google. Removes google/ prefix.
"""
function google_model_transform(model_id::AbstractString)::AbstractString
    return strip_provider_prefix(model_id, "google")
end

"""
    cerebras_model_transform(model_id::String)::String

Transform model IDs for Cerebras.
"""
function cerebras_model_transform(m_id::AbstractString)::AbstractString
    m_id == "meta-llama/llama-3.1-8b-instruct" && return "llama3.1-8b"
    m_id == "qwen/qwen3-32b" && return "qwen-3-32b"
    m_id == "openai/gpt-oss-120b" && return "gpt-oss-120b"
    m_id == "qwen/qwen3-235b-a22b-2507" && return "qwen-3-235b-a22b-instruct-2507"
    m_id == "meta-llama/llama-3.3-70b-instruct" && return "llama-3.3-70b"
    m_id == "z-ai/glm-4.6" && return "zai-glm-4.6"
    m_id == "z-ai/glm-4.7" && return "zai-glm-4.7"
    return m_id
end

"""
    together_model_transform(model_id::String)::String

Transform model IDs for Together. Currently returns unchanged.
"""
function together_model_transform(model_id::AbstractString)::AbstractString
    return model_id
end

"""
    mistral_model_transform(model_id::String)::String

Transform OpenRouter ids to native Mistral API ids by stripping the `mistralai/`
prefix (e.g. "mistralai/ministral-8b-2512" -> "ministral-8b-2512").
"""
function mistral_model_transform(model_id::AbstractString)::AbstractString
    startswith(lowercase(model_id), "mistralai/") && return model_id[(length("mistralai/")+1):end]
    return model_id
end

"""
    meta_model_transform(model_id::String)::String

Transform OpenRouter ids to native Meta Model API ids by stripping the `meta/`
prefix (e.g. "meta/muse-spark-1.3" -> "muse-spark-1.3"). Where OpenRouter drops
the version suffix the native API requires, `META_NATIVE_IDS` maps it back.
"""
const META_NATIVE_IDS = Dict("muse-wonder" => "muse-wonder-1.0", "muse-ember" => "muse-ember-1.0")

function meta_model_transform(model_id::AbstractString)::AbstractString
    id = startswith(lowercase(model_id), "meta/") ? model_id[(length("meta/")+1):end] : model_id
    return get(META_NATIVE_IDS, id, id)
end

"""
    fireworks_model_transform(model_id::String)::String

Transform OpenRouter ids to native Fireworks ids, which are namespaced under
`accounts/fireworks/models/` (e.g. "openai/gpt-oss-120b" ->
"accounts/fireworks/models/gpt-oss-120b"). Already-namespaced ids pass through.
"""
function fireworks_model_transform(model_id::AbstractString)::AbstractString
    startswith(model_id, "accounts/") && return model_id
    return "accounts/fireworks/models/" * last(split(model_id, "/"))
end

"""
    deepseek_model_transform(model_id::String)::String

Transform model IDs for DeepSeek. Currently returns unchanged.
"""
const DEEPSEEK_MODEL_MAP = Dict{String,String}(
    # OpenRouter -> native DeepSeek API
    "deepseek/deepseek-v3.2" => "deepseek-chat",
    "deepseek/deepseek-v3.2-speciale" => "deepseek-reasoner",
    # V4.1 Flash's canonical native name is the undated `deepseek-flash` (docs
    # updated 2026-09-10); the versioned id 400s with "supported API model names
    # are deepseek-flash, deepseek-v4-pro".
    "deepseek/deepseek-v4.1-flash" => "deepseek-flash",
    # The dated OpenRouter id pins the release for reporting; the native API
    # exposes that same V4.1-Flash-1214 release as `deepseek-flash`.
    "deepseek/deepseek-v4.1-flash-1214" => "deepseek-flash",
)

function deepseek_model_transform(model_id::AbstractString)::AbstractString
    key = lowercase(model_id)
    mapped = get(DEEPSEEK_MODEL_MAP, key, nothing)
    mapped !== nothing && return mapped
    # Strip deepseek/ prefix for native API (e.g. deepseek/deepseek-v4-pro -> deepseek-v4-pro).
    # The native API rejects dated v4 release tags: it only accepts the base name
    # (deepseek-v4-pro-0813 -> deepseek-v4-pro, deepseek-v4-flash-0731 -> deepseek-v4-flash).
    # Scoped to `v4-(pro|flash)` so dated ids that ARE valid native models (e.g.
    # deepseek-r1-0528, deepseek-chat-v3-0324) are left intact.
    if startswith(key, "deepseek/")
        native = key[(length("deepseek/")+1):end]
        return replace(native, r"^(deepseek-v4-(?:pro|flash))-\d{4}$" => s"\1")
    end
    return model_id
end

"""
    sambanova_model_transform(model_id::String)::String

Transform model IDs for SambaNova. Currently returns unchanged.
"""
function sambanova_model_transform(model_id::AbstractString)::AbstractString
    return model_id
end

"""
    xai_model_transform(model_id::String)::String

Transform model IDs for xAI. Removes x-ai/ prefix and handles specific mappings.
"""
function xai_model_transform(m_id::AbstractString)::AbstractString
    # Remove provider prefix first
    base_id = strip_provider_prefix(m_id, "x-ai")

    # Handle specific mappings
    base_id == "grok-4-fast" && return "grok-4-fast-reasoning"
    base_id == "grok-3-mini-beta" && return "grok-3-mini"
    base_id == "grok-4" && return "grok-4-0709"
    base_id == "grok-3-beta" && return "grok-3"

    return base_id
end

"""
    moonshotai_model_transform(model_id::String)::String

Transform model IDs for MoonshotAI. Strips the "moonshotai/" prefix since
the native API at api.moonshot.ai expects bare IDs (e.g. "kimi-k2.6").
"""
function moonshotai_model_transform(model_id::AbstractString)::AbstractString
    return startswith(model_id, "moonshotai/") ? model_id[length("moonshotai/")+1:end] : model_id
end

"""OpenCode Go expects bare IDs, while the shared catalog uses author/model IDs."""
opencode_go_model_transform(model_id::AbstractString)::AbstractString = String(last(split(model_id, "/")))

"""
    minimax_model_transform(model_id::String)::String

Transform catalog IDs into the CamelCase IDs MiniMax's native API expects:
`minimax/minimax-m3` -> `MiniMax-M3` (the API 404s on the lowercase form).
"""
function minimax_model_transform(model_id::AbstractString)::AbstractString
    bare = last(split(model_id, "/"))
    startswith(lowercase(bare), "minimax-") || return bare
    # Match the native listing exactly: MiniMax-M3, MiniMax-M2.7-highspeed.
    return "MiniMax-" * uppercase_first(bare[length("minimax-")+1:end])
end

"Uppercase only the leading model letter (m3 -> M3), leaving the rest intact."
uppercase_first(s::AbstractString) = isempty(s) ? s : uppercase(s[1:1]) * s[2:end]

"""
    xiaomi_model_transform(model_id::String)::String

Transform model IDs for Xiaomi MiMo. Strips the "xiaomi/" prefix since
the native API expects bare IDs.
"""
function xiaomi_model_transform(model_id::AbstractString)::AbstractString
    return startswith(model_id, "xiaomi/") ? model_id[length("xiaomi/")+1:end] : model_id
end

"""
    ollama_model_transform(model_id::String)::String

Transform namespaced catalog IDs into the bare IDs expected by Ollama.
"""
function ollama_model_transform(model_id::AbstractString)::AbstractString
    for prefix in ("ollama_cloud/", "ollama/")
        startswith(model_id, prefix) && return model_id[length(prefix)+1:end]
    end
    return model_id
end

"""
    cohere_model_transform(model_id::String)::String

Transform model IDs for Cohere. Currently returns unchanged.
"""
function cohere_model_transform(model_id::AbstractString)::AbstractString
    return model_id
end

"""
    atlascloud_model_transform(model_id::String)::String

Transform model IDs for AtlasCloud. Maps DeepSeek models to the
provider's `deepseek-ai/...` namespace.
"""
function atlascloud_model_transform(model_id::AbstractString)::AbstractString
    if startswith(model_id, "deepseek/")
        suffix = model_id[(length("deepseek/") + 1):end]
        return "deepseek-ai/" * suffix
    end
    return model_id
end

"""
    siliconflow_model_transform(model_id::String)::String

Map OpenRouter model IDs to SiliconFlow's native IDs (case and prefix
differences). Extend this map as SiliconFlow adds or renames models.
"""
const SILICONFLOW_MODEL_MAP = Dict{String,String}(
    "qwen/qwen3.8-27b" => "Qwen/Qwen3.8-27B",
    "qwen/qwen3-vl-235b-a22b-instruct" => "Qwen/Qwen3-VL-235B-A22B-Instruct",
    "qwen/qwen3-vl-235b-a22b-thinking" => "Qwen/Qwen3-VL-235B-A22B-Thinking",
    "qwen/qwen3-vl-30b-a3b-thinking" => "Qwen/Qwen3-VL-30B-A3B-Thinking",
    "qwen/qwen3-vl-30b-a3b-instruct" => "Qwen/Qwen3-VL-30B-A3B-Instruct",
    "qwen/qwen3-32b" => "Qwen/Qwen3-32B",
    "qwen/qwen3-30b-a3b" => "Qwen/Qwen3-30B-A3B",
    "qwen/qwen3-30b-a3b-instruct-2507" => "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "qwen/qwen3-30b-a3b-thinking-2507" => "Qwen/Qwen3-30B-A3B-Thinking-2507",
    "qwen/qwen3-235b-a22b-2507" => "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "qwen/qwen3-235b-a22b-thinking-2507" => "Qwen/Qwen3-235B-A22B-Thinking-2507",
    "qwen/qwen3-next-80b-a3b-instruct" => "Qwen/Qwen3-Next-80B-A3B-Instruct",
    "qwen/qwq-32b" => "Qwen/QwQ-32B",
    "qwen/qwen3-coder-30b-a3b-instruct" => "Qwen/Qwen3-Coder-30B-A3B-Instruct",

    "deepseek/deepseek-v3.2" => "deepseek-ai/DeepSeek-V3.2",
    "deepseek/deepseek-v3.2-exp" => "deepseek-ai/DeepSeek-V3.2-Exp",
    "deepseek/deepseek-v3.1-terminus" => "deepseek-ai/DeepSeek-V3.1-Terminus",
    "deepseek/deepseek-chat-v3.1" => "deepseek-ai/DeepSeek-V3.1",

    "moonshotai/kimi-k2-0905" => "moonshotai/Kimi-K2-Instruct-0905",
    "moonshotai/kimi-k2-thinking" => "moonshotai/Kimi-K2-Thinking",
    "moonshotai/kimi-k2.5" => "moonshotai/Kimi-K2.5",
    "moonshotai/kimi-k2.6" => "moonshotai/Kimi-K2.6",
    "moonshotai/kimi-dev-72b" => "moonshotai/Kimi-Dev-72B",

    "tencent/hunyuan-a13b-instruct" => "tencent/Hunyuan-A13B-Instruct",
    "baidu/ernie-4.5-300b-a47b" => "baidu/ERNIE-4.5-300B-A47B",
    "z-ai/glm-4.5-air" => "z-ai/GLM-4.5-Air",
    "z-ai/glm-4.6" => "zai-org/GLM-4.6",
    "meta-llama/llama-3.1-8b-instruct" => "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "minimax/minimax-m1" => "MiniMaxAI/MiniMax-M1-80k",
)

# DeepInfra shares most of SiliconFlow's IDs but uses Meta's repository name here.
function deepinfra_model_transform(model_id::AbstractString)
    lowercase(model_id) == "meta/muse-glimmer-1.5" && return "meta-models/Muse-Glimmer-1.5-30B"
    return siliconflow_model_transform(model_id)
end

function siliconflow_model_transform(model_id::AbstractString)::AbstractString
    key = lowercase(model_id)
    return get(SILICONFLOW_MODEL_MAP, key, model_id)
end

"""
    zai_model_transform(model_id::String)::String

Transform model IDs for z.ai. Strips the `z-ai/` prefix.
"""
zai_model_transform(model_id::AbstractString)::AbstractString = strip_provider_prefix(model_id, "z-ai")

"""
    novita_model_transform(model_id::String)::String

Transform OpenRouter model IDs to Novita's native namespace. Novita hosts
Z.AI's GLM models under the `zai-org/` prefix instead of OpenRouter's `z-ai/`.
"""
function novita_model_transform(model_id::AbstractString)::AbstractString
    startswith(model_id, "z-ai/") && return "zai-org/" * model_id[(length("z-ai/") + 1):end]
    return model_id
end

"""
    nebius_model_transform(model_id::String)::String

Map OpenRouter model IDs to Nebius Token Factory's native (cased) IDs. Unknown ids
pass through unchanged. Extend from https://tokenfactory.nebius.com/api/public/models_info.
"""
const NEBIUS_MODEL_MAP = Dict{String,String}(
    "deepseek/deepseek-v4.1-flash" => "deepseek-ai/DeepSeek-V4.1-Flash",
    "google/gemma-3-27b-it" => "google/gemma-3-27b-it",
    "meta/muse-spark-open" => "meta-models/muse-spark-open",
    "moonshotai/kimi-k2.7-code" => "moonshotai/Kimi-K2.7-Code",
    "nousresearch/hermes-4-405b" => "NousResearch/Hermes-4-405B",
    "nvidia/nemotron-3-nano-30b-a3b" => "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B",
    "openai/gpt-oss-120b" => "openai/gpt-oss-120b",
    "qwen/qwen3-235b-a22b-2507" => "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "qwen/qwen3-30b-a3b-instruct-2507" => "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "reflection/beam-1.0-501b-a23b" => "reflection/beam",
    "z-ai/glm-5.1" => "zai-org/GLM-5.1",
    "z-ai/glm-5.2" => "zai-org/GLM-5.2",
    "z-ai/glm-5.3" => "zai-org/GLM-5.3",
)

nebius_model_transform(model_id::AbstractString)::AbstractString =
    get(NEBIUS_MODEL_MAP, lowercase(model_id), model_id)

"""
    entrim_model_transform(model_id::String)::String

Map OpenRouter model IDs to Entrim's native (case-sensitive) IDs.
"""
const ENTRIM_MODEL_MAP = Dict{String,String}(
    "deepseek/deepseek-v4.1-flash" => "deepseek-ai/DeepSeek-V4.1-Flash",
    "z-ai/glm-5.3" => "zai-org/GLM-5.3",
    "z-ai/glm-5.3-flash" => "zai-org/GLM-5.3-Flash",
    "qwen/qwen3.8-27b" => "Qwen/Qwen3.8-27B",
)

entrim_model_transform(model_id::AbstractString)::AbstractString =
    get(ENTRIM_MODEL_MAP, lowercase(model_id), model_id)

"""
    subq_model_transform(model_id::AbstractString)::AbstractString

Strip the `subq/` author prefix for the direct SubQ API (`subq/subq-savant-1.4` → `subq-savant-1.4`).
"""
subq_model_transform(model_id::AbstractString)::AbstractString =
    strip_provider_prefix(model_id, "subq")

"""
    silkcompute_model_transform(model_id::AbstractString)::AbstractString

Strip the `silkcompute/` author prefix for the direct Silk Compute API (`silkcompute/ergo-1.0-cyber` → `ergo-1.0-cyber`).
"""
silkcompute_model_transform(model_id::AbstractString)::AbstractString =
    strip_provider_prefix(model_id, "silkcompute")

"""
    lyber_model_transform(model_id::AbstractString)::AbstractString

Strip the `lyber/` author prefix for the direct Lyber API (`lyber/ergo-abliterated` → `ergo-abliterated`).
"""
lyber_model_transform(model_id::AbstractString)::AbstractString =
    strip_provider_prefix(model_id, "lyber")

"""
    straitly_model_transform(model_id::AbstractString)::AbstractString

Strip the `straitly/` author prefix for the direct Straitly API (`straitly/jev-router` → `jev-router`).
"""
straitly_model_transform(model_id::AbstractString)::AbstractString =
    strip_provider_prefix(model_id, "straitly")

"""
    cloudflare_model_transform(model_id::String)::String

Transform OpenRouter model IDs to Cloudflare Workers AI format.
Prepends `@cf/` to the model ID (e.g. `moonshotai/kimi-k2.6` → `@cf/moonshotai/kimi-k2.6`).
"""
function cloudflare_model_transform(model_id::AbstractString)::AbstractString
    startswith(model_id, "@cf/") && return model_id
    return "@cf/" * model_id
end

"""
    strip_provider_prefix(model_id::AbstractString, provider::AbstractString)::AbstractString

Remove provider prefix from model ID if present.
Helper function for model transformations.

# Examples
```julia
strip_provider_prefix("openai/gpt-4", "openai")     # => "gpt-4"
strip_provider_prefix("gpt-4", "openai")            # => "gpt-4"
strip_provider_prefix("google/gemini-pro", "google") # => "gemini-pro"
```
"""
function strip_provider_prefix(model_id::AbstractString, provider::AbstractString)::AbstractString
    provider_prefix = lowercase(provider) * "/"
    return startswith(model_id, provider_prefix) ? model_id[(length(provider_prefix) + 1):end] : model_id
end
