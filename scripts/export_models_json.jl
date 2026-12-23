#!/usr/bin/env julia

# New-model checklist (CLIProxyAPI UA bump, packages aliases, deploy): docs/new_model_checklist.md

using OpenRouter
using JSON3
using Dates

# ---------- API keys ----------
# Provider keys live in the agent's env file (same source smoke_test_models.jl
# uses). Without them the native-catalog fetches fail and whole tiers silently
# vanish from the export, so load them here rather than relying on the shell.
const ENV_FILE = get(ENV, "EXPORT_ENV_FILE",
    joinpath(homedir(), "repo/todoforai/agent/.env.production"))

function load_env!(path)
    isfile(path) || (@warn "env file missing" path; return)
    for line in eachline(path)
        s = strip(line)
        (isempty(s) || startswith(s, "#") || !occursin("=", s)) && continue
        k, v = split(s, "=", limit=2)
        k = strip(k); v = strip(v)
        (startswith(v, "\"") && endswith(v, "\"")) && (v = v[2:end-1])
        haskey(ENV, k) || (ENV[k] = v)   # shell env wins
    end
end
load_env!(ENV_FILE)
isfile(ENV_FILE * ".local") && load_env!(ENV_FILE * ".local")  # gitignored secrets (e.g. STRAITLY_API_KEY)

# ---------- Configuration ----------

const EXCLUDED_PROVIDERS = Set([
    "amazon-bedrock",
    "azure",
    "claude-platform-on-aws",
    "cloudflare",
    "coreweave",   # no API key, not in PROVIDER_INFO — can't natively route
    "friendli",
    "google",
    "io-net",
    # bulk dropped: providers not in PROVIDER_INFO (no native routing)
    "ai21",
    "aionlabs",
    "akashml",
    "alibaba",
    "ambient",
    "arcee-ai",
    "baidu",
    "baseten",
    "darkbloom",
    "decart",
    "dekallm",
    "digitalocean",
    "gmicloud",
    "inception",
    "inceptron",
    "infermatic",
    "inflection",
    "ionstream",
    "liquid",
    "mancer-2",
    "mara",
    "modelrun",
    "morph",
    "nex-agi",
    "nextbit",
    "openinference",
    "parasail",
    "perceptron",
    "phala",
    "reka",
    "relace",
    "seed",
    "stepfun",
    "streamlake",
    "switchpoint",
    "tencent",
    "upstage",
    "venice",
    "wafer",
    "wandb",
])

# Per-provider model drop list: models OpenRouter advertises on a provider but
# that its native API doesn't actually serve (404 / "model does not exist" /
# id mismatch, verified via scripts/smoke_test_models.jl).
# Provider keys are matched normalized (lowercase, spaces->hyphens); model ids
# lowercased. This only drops the endpoint on THAT provider — the model still
# ships if another host serves it. To drop a whole provider use EXCLUDED_PROVIDERS.
const EXCLUDED_PROVIDER_MODELS = Dict{String,Set{String}}(
    "cerebras"    => Set(["qwen/qwen3-32b", "google/gemma-4-31b-it"]),
    "together"    => Set(["meta-llama/llama-4-scout"]),
    "sambanova"   => Set(["google/gemma-4-31b-it", "minimax/minimax-m2.7"]),
    "chutes"      => Set(["moonshotai/kimi-k3"]),
    "groq"        => Set(["minimax/minimax-m2.7"]),
    "siliconflow" => Set(["deepseek/deepseek-v4-flash-0731"]),
    "featherless" => Set(["amazon/ergo-1.0"]),

    # Phantom Anthropic variant: no "-fast" model on the native API (404). Only
    # host is Anthropic, so dropping it here removes the model entirely.
    "anthropic"   => Set(["anthropic/claude-opus-5-fast"]),
)

# Model *owners* (the slug before "/" in the model id) to drop entirely, on ANY
# host. Excluding a provider only drops it as an endpoint host, but these models
# are still served by third parties (Novita, SiliconFlow, …). We don't want to
# ship them at all.
const EXCLUDED_MODEL_OWNERS = Set([
    "baidu",
    "tencent",
    # Cloaked prereleases a lab runs anonymously for evaluation: free, short-lived, and
    # frequently listed before they dispatch — stealth/space-bunny-alpha was in
    # /v1/models while every request answered "is not a valid model ID". They also
    # vanish without notice, which strands anyone who had one selected. When such a
    # model ships for real it reappears under its vendor's own owner and is picked up
    # then.
    "stealth",
])

"True if the model id's owner (prefix before '/') is in EXCLUDED_MODEL_OWNERS."
function is_excluded_owner(model_id::AbstractString)
    owner = lowercase(first(split(model_id, "/"; limit=2)))
    return owner in EXCLUDED_MODEL_OWNERS
end

# ---------- Freshness filtering ----------
#
# Ship a lean, current catalog: keep only models released on/after FRESH_CUTOFF
# (every serious lab has a 2026 model), plus a short allow-list of still-good
# older models that the frontend references. On top of the date cut, drop
# specific 2026 models that a newer sibling has already superseded (version
# thresholds: glm 5.3, kimi k3, grok 4.5, minimax m2.7, qwen 3.6, stepfun 3.7).
const FRESH_CUTOFF = DateTime(2026, 1, 1)

"True for endpoint variants we never ship: async `…:batch`, `…:free`, and Chutes' `…:tee` (TEE-hosted twin of a model we already list)."
is_variant_model(model_id::AbstractString) =
    endswith(model_id, ":batch") || endswith(model_id, ":free") || endswith(model_id, ":tee")

# Pre-cutoff models we keep anyway (still good AND referenced by the frontend).
const KEEP_OLD_MODELS = Set([
    "anthropic/claude-haiku-4.5",
])

# Post-cutoff models to drop because a newer sibling supersedes them, or because
# they aren't worth shipping (weak family, non-chat, off-catalog junk).
const SUPERSEDED_MODELS = Set([
    "anthropic/claude-sonnet-4.6",
    # not worth shipping: KT-hosted Korean models, Upstage Solar, Unbiased Pareto preview
    "kt/midm-k-3.0-pro", "motif-technologies/motif-3", "upstage/solar-pro4",
    "unbiased/pareto-26.10-preview",
    # not worth shipping (2026-12-08 review): niche/single-host or image-only
    "elorian/glimpse", "fireworks/ember-1", "google/gemini-nano-banana-3", "inclusionai/ling-3.2-flash",
    "reflection/beam-1.0-501b-a23b", "thinkingmachines/inkling",
    "mistralai/mistral-medium-3-5", "mistralai/mistral-small-2603", "qwen/qwen3.8-2.4t-a95b",
    # TEMPORARY: Google's fetchAvailableModels returns gemini-4-carbon-disabled for our
    # antigravity accounts, so the proxy can't route it. Remove once it lists -high.
    "google/gemini-4-carbon",
    # qwen: keep 3.6+ only
    "qwen/qwen3.5-122b-a10b", "qwen/qwen3.5-27b", "qwen/qwen3.5-35b-a3b",
    "qwen/qwen3.5-397b-a17b", "qwen/qwen3.5-9b", "qwen/qwen3-coder-next",
    # glm: keep 5.3+ (and 5.3-flash)
    "z-ai/glm-4.7-flash", "z-ai/glm-5", "z-ai/glm-5-turbo", "z-ai/glm-5v-turbo", "z-ai/glm-5.1",
    "z-ai/glm-5.2",
    # kimi: keep k3 only
    "moonshotai/kimi-k2.5", "moonshotai/kimi-k2.6", "moonshotai/kimi-k2.7-code",
    # grok: keep 4.5+
    "x-ai/grok-4.20", "x-ai/grok-4.20-multi-agent", "x-ai/grok-4.3", "x-ai/grok-build-0.1",
    # minimax: keep m2.7+
    "minimax/minimax-m2-her", "minimax/minimax-m2.5",
    # stepfun: keep 3.7+
    "stepfun/step-3.5-flash",
    # deepseek: drop frozen dated snapshots, and v4-flash itself — since
    # 2026-09-10 `deepseek-v4-flash` is just a legacy alias that the native API
    # routes to V4.1-Flash (and bills at V4.1 prices), so shipping both is two
    # rows for one model with the wrong price on one of them. Same for
    # -vision-exp: another legacy alias routed to V4.1-Flash, whose native
    # multimodal support makes the separate vision row redundant.
    "deepseek/deepseek-v4-flash-0731", "deepseek/deepseek-v4-pro-0813",
    "deepseek/deepseek-v4-flash", "deepseek/deepseek-v4-flash-vision-exp",
    # openai: keep gpt-5.5+; drop 5.3/5.4 tier and non-chat audio/latest
    "openai/gpt-5.3-codex", "openai/gpt-5.4", "openai/gpt-5.4-mini", "openai/gpt-5.4-nano",
    "openai/gpt-5.4-pro", "openai/gpt-5.4-image-2",
    "openai/gpt-audio", "openai/gpt-audio-mini", "openai/gpt-chat-latest",
    # gpt-6-sol / gpt-6-luna supersede their 5.6 namesakes
    "openai/gpt-5.6-sol", "openai/gpt-5.6-luna",
    # gpt-6.1-sol supersedes gpt-6-sol; gpt-6.2-astra supersedes gpt-6-astra. gpt-6.1-sol
    # stays next to 6.2-sol: it has an EU ZDR endpoint (eu_zdr_models.json), 6.2-sol not yet.
    "openai/gpt-6-sol", "openai/gpt-6-astra",
    # Phantom OpenAI variants: the native API lists gpt-5.6-luna/sol/terra and
    # gpt-6-astra but no "-pro" sibling (only 5.5 has a -pro), and each 404s with
    # "does not exist" while the real ids merely report no credits. OpenAI is the
    # only host. NB: OpenRouter's own error is an unrelated pre-flight credit
    # check, so the native API is the only reliable discriminator.
    "openai/gpt-5.6-luna-pro", "openai/gpt-5.6-sol-pro", "openai/gpt-5.6-terra-pro",
    "openai/gpt-6-astra-pro", "openai/gpt-6-sol-pro", "openai/gpt-6-luna-pro",
    "openai/gpt-6.1-sol-pro", "openai/gpt-6.1-terra-pro",
    "openai/gpt-6.2-sol-pro", "openai/gpt-6.2-astra-pro",
    # gemini: keep only text-chat flagships — 4-argon + 3.7/3.8-flash.
    # Drop 2.5-pro / 3.1-pro-preview (superseded by 4-argon) and all
    # image/lite/customtools/older flash/pro variants.
    "google/gemini-2.5-pro", "google/gemini-3.1-pro-preview",
    "google/gemini-3.1-pro-preview-customtools",
    "google/gemini-3.1-flash-image", "google/gemini-3.1-flash-image-preview",
    "google/gemini-3.1-flash-lite", "google/gemini-3.1-flash-lite-preview",
    "google/gemini-3.1-flash-lite-image", "google/gemini-3-pro-image",
    "google/gemini-3.5-flash", "google/gemini-3.5-flash-lite", "google/gemini-3.6-flash",
    "google/gemini-nano-banana-2.1",  # image-gen
    "google/gemini-omni-1.1-flash", "google/gemini-omni-1.2-flash",  # text+video gen, not chat
    # anthropic: all opus "-fast" are phantom (404 on the native API — "fast" is
    # an OpenRouter routing tier, not a real model id). Anthropic is the only
    # host, so listing them here drops them entirely.
    "anthropic/claude-opus-4.7-fast", "anthropic/claude-opus-4.8-fast", "anthropic/claude-opus-5-fast",
    # muse: keep spark 1.3+ (native Meta Model API); glimmer is a local model.
    # `-contributor` twins are shipped too (~15x cheaper, Meta trains on data;
    # the frontend badges them as "trains").
    "inclusionai/ling-3.0-flash",  # superseded by ling-3.1-flash
    "inclusionai/ling-3.0-tiny",  # not worth shipping
    "meta/muse-spark-1.1", "meta/muse-spark-1.2", "meta/muse-spark-1.2-contributor",
    "meta/muse-glimmer-30b",
    # dropped: weak/off-catalog
    "ibm-granite/granite-4.1-8b", "ibm-granite/granite-4.2-8b",   # weak 8b
    "nvidia/nemotron-3.5-content-safety",  # moderation classifier, not chat
    "google/lyria-3-clip-preview", "google/lyria-3-pro-preview",  # music-gen, not chat
    "ricursiveai/ripple-65b-preview", "particle-ai/particle-1",  # unneeded
])

# Niche models we still ship but hide from the main list: the frontend renders
# them behind an "exotic models" disclosure. These are single-host, from labs
# most users won't recognise — but several benchmark near-frontier (KAT-Coder-Pro
# V2 ~79.6% SWE-bench Verified, LongCat-2.0 59.5 SWE-bench Pro, Fugu Ultra leads
# 10/11 vendor-reported benchmarks, Laguna S 2.1 78.5 SWE-Multilingual), so
# dropping them outright would lose real capability. Marked `"exotic": true`.
const EXOTIC_MODELS = Set([
    "kwaipilot/kat-coder-pro-v2",
    "meituan/longcat-2.0",
    "sakana/fugu-ultra", "sakana/sakana-namazu",
    "poolside/laguna-s-2.1", "poolside/laguna-xs-2.1",
    "meta/muse-spark-1.3", "meta/muse-spark-1.3-contributor",
    "inclusionai/ling-2.6-1t", "inclusionai/ling-2.6-flash",
    "inclusionai/ling-3.1-flash", "inclusionai/ring-2.6-1t",
    # Unbiased Pareto: unknown lab's "composite" (ensemble) model, single host.
    "unbiased/pareto", "unbiased/pareto-26.10-preview",
    "nex-agi/nex-n2-pro",
    "nvidia/nemotron-3-super-120b-a12b", "nvidia/nemotron-3-ultra-550b-a55b",
    "nvidia/nemotron-3.5-lightning",
    "thinkingmachines/inkling", "thinkingmachines/inkling-small",
])

"""
True if a model should be dropped for freshness: it's a `:batch`/`:free`
variant, it's superseded by a newer sibling, or it predates FRESH_CUTOFF and
isn't in the keep-old allow-list. `created` is a unix timestamp (s) or `nothing`.
"""
function is_stale_model(model_id::AbstractString, created)
    is_variant_model(model_id) && return true
    model_id in SUPERSEDED_MODELS && return true
    model_id in KEEP_OLD_MODELS && return false
    created === nothing && return false
    return unix2datetime(created) < FRESH_CUTOFF
end

# ---------- Helpers ----------

"Convert an OpenRouter Pricing struct into a Dict with numeric fields."
function pricing_to_numeric_dict(p::Pricing)
    # OpenRouter exposes prices mostly as strings (e.g. "0.000005").
    # Frontend expects numbers in USD / token.
    parse_or_nothing(x) = x === nothing ? nothing : parse(Float64, String(x))

    raw = Dict(
        "prompt" => parse_or_nothing(p.prompt),
        "completion" => parse_or_nothing(p.completion),
        "request" => parse_or_nothing(p.request),
        "image" => parse_or_nothing(p.image),
        "web_search" => parse_or_nothing(p.web_search),
        "internal_reasoning" => parse_or_nothing(p.internal_reasoning),
        "image_output" => parse_or_nothing(p.image_output),
        "audio" => parse_or_nothing(p.audio),
        "input_audio_cache" => parse_or_nothing(p.input_audio_cache),
        "input_cache_read" => parse_or_nothing(p.input_cache_read),
        "input_cache_write" => parse_or_nothing(p.input_cache_write),
    )

    # Drop keys where value is `nothing`, sort keys for consistent ordering
    pricing = Dict{String,Any}()
    for k in sort(collect(keys(raw)))
        v = raw[k]
        v === nothing && continue
        pricing[k] = v
    end
    return pricing
end

"""
Build a simplified per-endpoint description suitable for frontend consumption.
"""
function endpoint_to_frontend_dict(ep::ProviderEndpoint)
    return Dict(
        "provider_name" => replace(ep.provider_name, " " => "-"),
        "endpoint_name" => ep.name,
        "context_length" => ep.context_length,
        "max_completion_tokens" => ep.max_completion_tokens,
        "pricing" => pricing_to_numeric_dict(ep.pricing),
        "tag" => ep.tag,
    )
end

"""
From a list of endpoints, derive a single 'primary' prompt / completion price
to fill legacy fields cost_of_token_prompt / cost_of_token_generation.

Strategy:
- Prefer endpoints with non-nothing prompt and completion pricing.
- Among them, pick the one with the lowest prompt price.
"""
function pick_primary_prices(endpoints::Vector{ProviderEndpoint})
    best_prompt = nothing
    best_completion = nothing

    for ep in endpoints
        p = ep.pricing
        p_prompt = p.prompt === nothing ? nothing : parse(Float64, String(p.prompt))
        p_comp = p.completion === nothing ? nothing : parse(Float64, String(p.completion))

        if p_prompt === nothing || p_comp === nothing
            continue
        end

        if best_prompt === nothing || p_prompt < best_prompt
            best_prompt = p_prompt
            best_completion = p_comp
        end
    end

    return best_prompt, best_completion
end

"""
The agent can dispatch `provider:` only when OpenRouter.jl knows the provider and its
key is deployed (ENV_FILE mirrors the prod agent env). Otherwise the picker would store
e.g. `inferencenet:moonshotai/kimi-k3` and every run dies with "Unknown provider".
"""
function routable(provider::AbstractString)
    info = OpenRouter.get_provider_info(provider)
    info === nothing && return false
    key = info.api_key_env_var
    key === nothing || isempty(key) || !isempty(get(ENV, key, ""))
end

"""
Check if an endpoint should be excluded: the provider is fully dropped
(EXCLUDED_PROVIDERS), or this specific model is dropped on this provider
(EXCLUDED_PROVIDER_MODELS).
"""
function should_exclude_endpoint(ep::ProviderEndpoint, model_id::AbstractString)
    provider_normalized = lowercase(replace(ep.provider_name, " " => "-"))
    provider_normalized in EXCLUDED_PROVIDERS && return true
    startswith(provider_normalized, "echo_") && return true
    dropped = get(EXCLUDED_PROVIDER_MODELS, provider_normalized, nothing)
    return dropped !== nothing && lowercase(model_id) in dropped
end

"""
Process a single model and return its spec dict and excluded count.
"""
function process_model(m::OpenRouterModel, i::Int, total::Int)
    println("[$i/$total] Processing model $(m.id)")

    ep_dicts = Any[]
    endpoints = ProviderEndpoint[]
    excluded_count = 0

    try
        eps = list_endpoints(m.id)
        all_endpoints = eps.endpoints

        # Filter excluded providers, then dedupe by provider_name (keep first)
        filtered_endpoints = unique(ep -> replace(ep.provider_name, " " => "-"),
                                    filter(ep -> !should_exclude_endpoint(ep, m.id), all_endpoints))
        excluded_count = length(all_endpoints) - length(filtered_endpoints)

        if excluded_count > 0
            println("  Filtered out $excluded_count endpoint(s) (excluded providers or duplicates)")
        end

        endpoints = filtered_endpoints
        # Sort endpoints by tag for consistent ordering
        sorted_endpoints = sort(filtered_endpoints, by=ep -> ep.tag)
        ep_dicts = [endpoint_to_frontend_dict(ep) for ep in sorted_endpoints]
    catch err
        @warn "Failed to fetch endpoints for model" id=m.id exception=(err, catch_backtrace())
    end

    primary_prompt, primary_completion = pick_primary_prices(endpoints)

    spec = Dict(
        "id" => m.id,
        "name" => m.name,
        # "description" => m.description === nothing ? "" : m.description,
        # "context_length" => m.context_length,
        "created" => m.created,
        "endpoints" => ep_dicts
    )
    m.id in EXOTIC_MODELS && (spec["exotic"] = true)

    return spec, excluded_count
end

# ---------- Ollama catalog price matching ----------
#
# Ollama Cloud publishes NO per-token pricing (it's a flat-rate subscription /
# GPU-time model). But its models are the same open weights that OpenRouter
# lists with real per-token prices. So we fuzzy-match each Ollama model to its
# OpenRouter catalog twin and inherit that twin's pricing + context length.
# Models with no catalog twin are DROPPED (we'd otherwise ship a $0/free model).

_norm(s) = lowercase(replace(String(s), r"[^a-z0-9]"i => ""))
function _param_size(s)
    m = match(r"(\d+)b", lowercase(String(s)))
    m === nothing ? nothing : parse(Int, m.captures[1])
end
# Leading alphabetic run of a normalized id, e.g. "ministral3" -> "ministral",
# "gptoss20b" -> "gptoss". Groups variants that differ only by version/size.
function _alpha_family(s)
    m = match(r"^[a-z]+", _norm(s))
    m === nothing ? "" : m.match
end

"""
Find the best OpenRouter catalog id for a bare Ollama model id, or `nothing`.

E.g. "gpt-oss:20b" -> "openai/gpt-oss-120b" family, picking the variant that
best matches the version/size. `:free` catalog variants are skipped (they're
\$0 and would defeat the purpose). Scoring prefers an exact normalized match,
then same parameter size, then the tightest family name.

A candidate is considered if either (a) one normalized id is a prefix/substring
of the other, or (b) it shares the alphabetic family AND the exact parameter
size. Path (b) is essential for ids like "ministral-3:14b", where Ollama's "3"
is a generation tag and "14b" the size, so the catalog twin
"mistralai/ministral-14b-2512" shares no substring with base "ministral3".
"""
function find_catalog_match(ollama_id::AbstractString, catalog_ids)
    o_after = lowercase(ollama_id)
    o_norm  = _norm(o_after)
    o_base  = _norm(replace(o_after, r":.*" => ""))   # drop ":size" tag
    o_size  = _param_size(o_after)
    o_fam   = _alpha_family(o_base)
    isempty(o_base) && return nothing

    best, best_score = nothing, -Inf
    for cid in catalog_ids
        after = lowercase(last(split(cid, "/")))
        endswith(after, ":free") && continue
        c_norm = _norm(after)
        c_size = _param_size(after)

        name_match = startswith(c_norm, o_base) || startswith(o_base, c_norm) || occursin(o_base, c_norm)
        size_match = o_size !== nothing && c_size !== nothing && o_size == c_size &&
                     !isempty(o_fam) && _alpha_family(after) == o_fam
        (name_match || size_match) || continue

        score = 0.0
        o_norm == c_norm && (score += 100)
        name_match       && (score += 10)
        if o_size !== nothing && c_size !== nothing
            score += (o_size == c_size ? 50 : -abs(o_size - c_size) / 100)
        end
        score += 1.0 / length(c_norm)

        if score > best_score
            best, best_score = cid, score
        end
    end
    return best
end

"""
Build model specs for the `ollama_cloud` provider from its native `/api/tags`
listing, inheriting pricing + context length from the matching OpenRouter
catalog model (`catalog_specs`). Unmatched models are dropped and reported.
Returns `[]` if the provider is unreachable (missing OLLAMA_API_KEY).
"""
function build_ollama_specs(provider_slug::AbstractString, catalog_specs::Vector)
    local raw
    try
        raw = list_native_models(provider_slug)
    catch err
        @warn "Skipping Ollama models; provider unreachable" provider=provider_slug exception=err
        return Any[]
    end
    println("Fetched $(length(raw)) model(s) from $provider_slug")

    catalog_by_id = Dict(d["id"] => d for d in catalog_specs)
    catalog_ids = collect(keys(catalog_by_id))

    specs = Any[]
    dropped = String[]
    for m in raw
        model_id = get(m, "model", get(m, "name", nothing))
        model_id === nothing && continue

        match_id = find_catalog_match(model_id, catalog_ids)
        if match_id === nothing
            push!(dropped, model_id)   # no catalog twin -> no pricing -> drop
            continue
        end
        twin_ep = catalog_by_id[match_id]["endpoints"][1]

        # Convert ISO `modified_at` (e.g. "2025-12-02T00:00:00Z") to a unix
        # timestamp for the `created` field; take the leading "yyyy-mm-ddTHH:MM:SS".
        created = nothing
        ts = get(m, "modified_at", nothing)
        if ts !== nothing && length(ts) >= 19
            try
                created = round(Int, datetime2unix(DateTime(ts[1:19], dateformat"yyyy-mm-ddTHH:MM:SS")))
            catch
            end
        end

        endpoint = Dict(
            "provider_name" => provider_slug,
            "endpoint_name" => model_id,
            "context_length" => twin_ep["context_length"],
            "max_completion_tokens" => twin_ep["max_completion_tokens"],
            "pricing" => twin_ep["pricing"],          # inherited per-token pricing
            "tag" => "$provider_slug/$model_id",
        )
        catalog_id = "$provider_slug/$model_id"
        push!(specs, Dict(
            "id" => catalog_id,
            "name" => catalog_id,
            "created" => created,
            "endpoints" => Any[endpoint],
        ))
    end

    if !isempty(dropped)
        println("\n⚠️  Dropping $(length(dropped)) $provider_slug model(s) with no catalog price match:")
        foreach(d -> println("  - $d"), dropped)
    end
    println("Kept $(length(specs)) $provider_slug model(s) with inherited pricing")
    return specs
end

"""Merge native-provider specs by model id, combining endpoints on collisions."""
function merge_model_specs!(specs::Vector, incoming::Vector)
    by_id = Dict(String(spec["id"]) => spec for spec in specs)
    for spec in incoming
        existing = get(by_id, String(spec["id"]), nothing)
        if existing === nothing
            push!(specs, spec)
            by_id[String(spec["id"])] = spec
        else
            append!(existing["endpoints"], spec["endpoints"])
        end
    end
    return specs
end

# ---------- OpenCode Go subscription catalog ----------

# Models our own subscriptions serve (Codex, Claude, Grok via CLIProxyAPI; Argon via
# Antigravity) never get an OpenCode Go endpoint: Go is expensive, the subscriptions are
# already paid. Prefix rules so a new release (gpt-7-luna, grok-5) is excluded without an edit.
const OPENCODE_GO_EXCLUDED_PREFIXES = ("gpt-", "claude-", "grok-", "gemini-")
const OPENCODE_GO_EXCLUDED_MODELS = Set(["gpt-5.6-luna", "grok-4.5", "grok-4.6", "claude-haiku-5-5", "gemini-4-argon-contributor"])
opencode_go_excluded(id::AbstractString) = id in OPENCODE_GO_EXCLUDED_MODELS || any(p -> startswith(id, p), OPENCODE_GO_EXCLUDED_PREFIXES)

"""
Build namespaced model specs for OpenCode Go. Pricing and context are inherited
from matching OpenRouter catalog models, like Ollama Cloud. Unmatched models are
dropped rather than incorrectly advertised as free.
"""
function build_opencode_go_specs(provider_slug::AbstractString, catalog_specs::Vector)
    local raw
    try
        raw = list_native_models(provider_slug)
    catch err
        # Silently returning [] here shipped a catalog with ZERO opencode_go
        # endpoints for months (the key simply wasn't in the env). The whole
        # subscription tier vanishing is not a warning-level event — fail, unless
        # the caller explicitly opts out.
        if get(ENV, "ALLOW_MISSING_OPENCODE", "") != ""
            @warn "Skipping OpenCode Go models (ALLOW_MISSING_OPENCODE)" provider=provider_slug exception=err
            return Any[]
        end
        error("OpenCode Go catalog unavailable ($provider_slug): $err\n" *
              "Set OPENCODE_API_KEY, or ALLOW_MISSING_OPENCODE=1 to export without the subscription tier.")
    end

    # Only match against catalog models that actually have a routable endpoint;
    # endpoint-less rows are dropped later and carry no pricing to inherit.
    catalog_by_id = Dict(d["id"] => d for d in catalog_specs if !isempty(d["endpoints"]))
    catalog_ids = collect(keys(catalog_by_id))
    specs = Any[]
    dropped = String[]
    for m in raw
        model_id = String(get(m, "id", ""))
        isempty(model_id) && continue
        opencode_go_excluded(model_id) && continue

        match_id = find_catalog_match(model_id, catalog_ids)
        if match_id === nothing
            push!(dropped, model_id)
            continue
        end
        twin_ep = catalog_by_id[match_id]["endpoints"][1]
        endpoint = Dict(
            "provider_name" => provider_slug,
            "endpoint_name" => model_id,
            "context_length" => twin_ep["context_length"],
            "max_completion_tokens" => twin_ep["max_completion_tokens"],
            "pricing" => twin_ep["pricing"],
            "tag" => "$provider_slug/$model_id",
        )
        # Go's `-contributor` variants are cheaper because the lab trains on the
        # traffic. The row is keyed by the canonical id (no `-contributor`), so flag
        # the endpoint itself for the frontend's data-policy badge.
        endswith(model_id, "-contributor") && (endpoint["trains_on_data"] = true)
        # Use the matched canonical OpenRouter id so this provider is merged into
        # the existing model row instead of creating a duplicate model.
        push!(specs, Dict(
            "id" => match_id,
            "name" => catalog_by_id[match_id]["name"],
            "created" => get(m, "created", nothing),
            "endpoints" => Any[endpoint],
        ))
    end

    if !isempty(dropped)
        println("\n⚠️  Dropping $(length(dropped)) $provider_slug model(s) with no catalog price match:")
        foreach(d -> println("  - $d"), dropped)
    end
    println("Kept $(length(specs)) $provider_slug model(s) with inherited pricing; excluded $(length(OPENCODE_GO_EXCLUDED_MODELS))")
    return specs
end

# ---------- Native-priced providers (not on OpenRouter) ----------

"""
Endpoints for providers in NATIVE_PRICING, merged onto the canonical catalog row.
Context limits are inherited from the catalog twin; models without one are dropped.
"""
function build_native_priced_specs(catalog_specs::Vector)
    catalog_by_id = Dict(d["id"] => d for d in catalog_specs if !isempty(d["endpoints"]))
    extra_ids = Set(d["id"] for d in EXTRA_MODELS)
    specs = Any[]
    for (provider_slug, table) in OpenRouter.NATIVE_PRICING, (model_id, pricing) in table
        twin = get(catalog_by_id, model_id, nothing)
        if twin === nothing
            # Standalone native models (e.g. SubQ) ship via EXTRA_MODELS.
            model_id in extra_ids || @warn "No catalog row for native-priced model" provider_slug model_id
            continue
        end
        twin_ep = twin["endpoints"][1]
        push!(specs, Dict(
            "id" => model_id,
            "name" => twin["name"],
            "created" => get(twin, "created", nothing),
            "endpoints" => Any[Dict(
                "provider_name" => provider_slug,
                "endpoint_name" => "$provider_slug/$model_id",
                "context_length" => twin_ep["context_length"],
                "max_completion_tokens" => twin_ep["max_completion_tokens"],
                "pricing" => pricing_to_numeric_dict(pricing),
                "tag" => provider_slug,
            )],
        ))
    end
    println("Added $(length(specs)) native-priced endpoint(s)")
    return specs
end

# ---------- Extra proxy-only models ----------
#
# Models NOT in the OpenRouter catalog (proxy OAuth models or direct-only providers
# like SubQ), so the export would otherwise omit them. Self-retiring: once OpenRouter
# lists the id, the catalog row wins.
# z-ai/glm-5.4: GLM Coding Plan via the proxy's `zai` provider (dispatched as `z.ai:`,
# which setup_cli_proxy!(mutate=true) points at the proxy). Priced as GLM-5.3 until Z.ai
# publishes API pricing. Self-retiring: once OpenRouter lists the id, the catalog row wins.
const EXTRA_MODELS = Any[
    Dict(
        "id" => "z-ai/glm-5.4",
        "name" => "Z.ai: GLM 5.4",
        "created" => 1795392000, # 2026-11-23 release
        "endpoints" => Any[Dict(
            "provider_name" => "Z.AI",
            "endpoint_name" => "Z.AI | z-ai/glm-5.4",
            "context_length" => 1048576,
            "max_completion_tokens" => 131072,
            "pricing" => Dict("prompt" => 1.4e-6, "completion" => 4.4e-6, "input_cache_read" => 2.6e-7),
            "tag" => "z-ai",
        )],
    ),
    # SubQ Savant 1.4: direct OpenAI-compatible API (api.subq.ai/v1), 4M context, not on OpenRouter.
    Dict(
        "id" => "subq/subq-savant-1.4",
        "name" => "SubQ: Savant 1.4",
        "created" => 1796169600, # 2026-12-02 public release
        "endpoints" => Any[Dict(
            "provider_name" => "SubQ",
            "endpoint_name" => "SubQ | subq-savant-1.4",
            "context_length" => 4000000,
            "pricing" => pricing_to_numeric_dict(OpenRouter.NATIVE_PRICING["subq"]["subq/subq-savant-1.4"]),
            "tag" => "subq",
        )],
    ),
    # SubQ Savant 1.5: direct OpenAI-compatible API (api.subq.ai/v1), 4M context, not on OpenRouter.
    Dict(
        "id" => "subq/subq-savant-1.5",
        "name" => "SubQ: Savant 1.5",
        "created" => 1797811200, # 2026-12-21 early access
        "endpoints" => Any[Dict(
            "provider_name" => "SubQ",
            "endpoint_name" => "SubQ | subq-savant-1.5",
            "context_length" => 4000000,
            "pricing" => pricing_to_numeric_dict(OpenRouter.NATIVE_PRICING["subq"]["subq/subq-savant-1.5"]),
            "tag" => "subq",
        )],
    ),
    # Silk Compute Ergo 1.0 Cyber: uncensored security build of Amazon Ergo 1.0 (api.silkcompute.com/v1), not on OpenRouter.
    Dict(
        "id" => "silkcompute/ergo-1.0-cyber",
        "name" => "Silk Compute: Ergo 1.0 Cyber",
        "created" => 1796169600, # 2026-12-02 public release
        "endpoints" => Any[Dict(
            "provider_name" => "SilkCompute",
            "endpoint_name" => "SilkCompute | ergo-1.0-cyber",
            "context_length" => 1048576,
            "max_completion_tokens" => 131072,
            "pricing" => pricing_to_numeric_dict(OpenRouter.NATIVE_PRICING["silkcompute"]["silkcompute/ergo-1.0-cyber"]),
            "tag" => "silkcompute",
        )],
    ),
    # Meta Muse Ember 1.1: native Meta Model API (muse-ember-1.1); OpenRouter lists only the :free variant yet.
    Dict(
        "id" => "meta/muse-ember-1.1",
        "name" => "Meta: Muse Ember 1.1",
        "created" => 1796741635, # 2026-12-08, OpenRouter's :free row
        "endpoints" => Any[Dict(
            "provider_name" => "Meta",
            "endpoint_name" => "Meta | muse-ember-1.1",
            "context_length" => 1048576,
            "pricing" => pricing_to_numeric_dict(OpenRouter.CATALOG_GAP_PRICING["meta"]["meta/muse-ember-1.1"]),
            "tag" => "meta",
        )],
    ),
    # Lyber Ergo Abliterated: abliterated Amazon Ergo 1.0 (api.lyber.ai/v1, lyber-ai/Ergo-UNCENSORED-MXFP4), not on OpenRouter.
    Dict(
        "id" => "lyber/ergo-abliterated",
        "name" => "Lyber: Ergo Liberated",
        "created" => 1796254071, # 2026-12-02 launch timestamp
        "endpoints" => Any[Dict(
            "provider_name" => "Lyber",
            "endpoint_name" => "Lyber | ergo-abliterated",
            "context_length" => 1048576,
            "max_completion_tokens" => 131072,
            "pricing" => pricing_to_numeric_dict(OpenRouter.NATIVE_PRICING["lyber"]["lyber/ergo-abliterated"]),
            "tag" => "lyber",
        )],
    ),
    # Lyber DeepSeek V4.1 Flash Liberated: abliterated DeepSeek V4.1 Flash 1214 (api.lyber.ai/v1), image input, ZDR.
    Dict(
        "id" => "lyber/deepseek-v4.1-flash-1214-abliterated",
        "name" => "Lyber: DeepSeek V4.1 Flash Liberated",
        "created" => 1796684400, # 2026-12-08 added (Lyber /v1/models returns created=0)
        "endpoints" => Any[Dict(
            "provider_name" => "Lyber",
            "endpoint_name" => "Lyber | deepseek-v4.1-flash-1214-abliterated",
            "context_length" => 1048576,
            "max_completion_tokens" => 262144,
            "pricing" => pricing_to_numeric_dict(OpenRouter.NATIVE_PRICING["lyber"]["lyber/deepseek-v4.1-flash-1214-abliterated"]),
            "tag" => "lyber",
        )],
    ),
    Dict(
        "id" => "lyber/deepseek-v4.1-flash-1214-fast-abliterated",
        "name" => "Lyber: DeepSeek V4.1 Flash Liberated Fast",
        "created" => 1797980400, # 2026-12-23 added (Lyber /v1/models returns created=0)
        "endpoints" => Any[Dict(
            "provider_name" => "Lyber",
            "endpoint_name" => "Lyber | deepseek-v4.1-flash-1214-fast-abliterated",
            "context_length" => 1040000,
            "max_completion_tokens" => 262144,
            "pricing" => pricing_to_numeric_dict(OpenRouter.NATIVE_PRICING["lyber"]["lyber/deepseek-v4.1-flash-1214-fast-abliterated"]),
            "tag" => "lyber",
        )],
    ),
    # Straitly JevRouter: smart router (api.straitly.ai/v1), picks Opus 5.5 for hard work and cheaper models for simple turns.
    Dict(
        "id" => "straitly/jev-router",
        "name" => "Straitly: JevRouter",
        "created" => 1796342400, # 2026-12-04 added (Straitly /v1/models returns created=0)
        "endpoints" => Any[Dict(
            "provider_name" => "Straitly",
            "endpoint_name" => "Straitly | jev-router",
            "context_length" => 1050000,
            "max_completion_tokens" => 128000,
            "pricing" => pricing_to_numeric_dict(OpenRouter.NATIVE_PRICING["straitly"]["straitly/jev-router"]),
            "tag" => "straitly",
        )],
    ),
    # Straitly EU host (eu.api.straitly.ai): EU-inference models, billed from usage.cost.
    [Dict(
        "id" => id,
        "name" => "Straitly: $name EU",
        "created" => 1796601600, # 2026-12-07 added (Straitly /v1/models returns created=0)
        "endpoints" => Any[Dict(
            "provider_name" => "Straitly-EU",
            "endpoint_name" => "Straitly-EU | $(last(split(id, '/')))",
            "context_length" => ctx,
            "max_completion_tokens" => max_out,
            "pricing" => pricing_to_numeric_dict(OpenRouter.NATIVE_PRICING["straitly-eu"][id]),
            "tag" => "straitly-eu",
        )],
    ) for (id, name, ctx, max_out) in [
        ("straitly/claude-opus-5-5", "Claude Opus 5.5", 1000000, 32768),
        ("straitly/claude-sonnet-5-5", "Claude Sonnet 5.5", 1000000, 32768),
        ("straitly/claude-haiku-5-5", "Claude Haiku 5.5", 1000000, 16384),
        ("straitly/gpt-6.2-astra", "GPT-6.2 Astra", 1050000, 128000),
        ("straitly/gpt-6.2-sol", "GPT-6.2 Sol", 1050000, 128000),
        ("straitly/gpt-6.1-terra", "GPT-6.1 Terra", 1050000, 128000),
        # 2026-12-10 additions. Not exported until Straitly clarifies: anthropic/claude-opus-4.8 and
        # openai/gpt-5.6-*-pro (alias/duplicate names), plus gpt-oss-120b/20b, gpt-4.1-nano,
        # mistral-small-2603, mistral-large-2512, gemini-4-carbon (no max_completion_tokens).
        ("straitly/claude-fable-5", "Claude Fable 5", 1000000, 16384),
        ("straitly/claude-haiku-4.5", "Claude Haiku 4.5", 200000, 64000),
        ("straitly/claude-opus-4.5", "Claude Opus 4.5", 200000, 64000),
        ("straitly/claude-opus-4.6", "Claude Opus 4.6", 1000000, 128000),
        ("straitly/claude-opus-4.7", "Claude Opus 4.7", 1000000, 128000),
        ("straitly/claude-opus-5", "Claude Opus 5", 1000000, 32768),
        ("straitly/claude-sonnet-4.5", "Claude Sonnet 4.5", 200000, 64000),
        ("straitly/claude-sonnet-4.6", "Claude Sonnet 4.6", 1000000, 128000),
        ("straitly/claude-sonnet-5", "Claude Sonnet 5", 1000000, 16384),
        ("straitly/deepseek/deepseek-v4-1-flash-1017", "DeepSeek V4.1 Flash 1017", 1048576, 1048576),
        ("straitly/deepseek/deepseek-v4-flash-0731", "DeepSeek V4 Flash 0731", 1048576, 393216),
        ("straitly/gemini-4-hydrogen", "Gemini 4 Hydrogen", 1048576, 65536),
        ("straitly/gemini-4-neon", "Gemini 4 Neon", 1048576, 65536),
        ("straitly/google/gemini-3.1-flash-lite", "Gemini 3.1 Flash Lite Preview", 1048576, 65536),
        ("straitly/google/gemini-3.5-flash-lite", "Gemini 3.5 Flash Lite", 1048576, 65536),
        ("straitly/gpt-5.4", "GPT 5.4", 272000, 32000),
        ("straitly/gpt-5.5", "GPT 5.5", 272000, 32000),
        ("straitly/gpt-5.6-luna", "GPT 5.6 Luna", 1050000, 32000),
        ("straitly/gpt-5.6-sol", "GPT 5.6 Sol", 1050000, 32000),
        ("straitly/gpt-5.6-terra", "GPT 5.6 Terra", 1050000, 32000),
        ("straitly/gpt-6-luna", "GPT-6 Luna", 1050000, 128000),
        ("straitly/gpt-6-sol", "GPT-6 Sol", 1050000, 128000),
        ("straitly/gpt-6.1-sol", "GPT-6.1 Sol", 1050000, 128000),
        ("straitly/moonshotai/kimi-k2.6", "Kimi K2.6", 262144, 65536),
        ("straitly/moonshotai/kimi-k2.7-code", "Kimi K2.7 Code", 262144, 65536),
        ("straitly/openai/gpt-4o-mini", "GPT 4o Mini", 128000, 16384),
        ("straitly/openai/gpt-5-mini", "GPT 5 Mini", 400000, 128000),
        ("straitly/openai/gpt-5-nano", "GPT 5 Nano", 400000, 128000),
        ("straitly/z-ai/glm-5.3", "GLM-5.3", 1048576, 262144),
        ("straitly/z-ai/glm-5.3-flash", "GLM-5.3-Flash", 1048576, 262144),
    ]]...,
]

# Catalog models whose direct upstream providers are unkeyed/excluded, so we route them
# explicitly via the OpenRouter gateway (`openrouter:<id>`) when OPENROUTER_API_KEY is set.
const OPENROUTER_GATEWAY_MODELS = Set([
    "mistralai/mistral-5-flash", "mistralai/mistral-5-nano",  # ZDR endpoint only (GATEWAY_ZDR_MODELS)
    "amazon/ergo-1.0",
])

"""
Export all models + endpoints from OpenRouter into a JSON structure
compatible with the frontend's ModelsData type (plus extra endpoint details).
"""
function build_models_data()
    println("Fetching models from OpenRouter...")
    models = list_models()
    println("Fetched $(length(models)) models")

    # Process models in parallel with 8 concurrent tasks
    total = length(models)
    results = asyncmap(enumerate(models); ntasks=8) do (i, m)
        process_model(m, i, total)
    end

    specs = [r[1] for r in results]
    excluded_endpoints_count = sum(r[2] for r in results)

    # Merge subscription/native provider catalogs BEFORE the freshness/owner
    # filters, so all drop rules apply once over the complete set. Merging first
    # also means a native id (e.g. opencode's "glm-5") lands on its canonical row
    # instead of fuzzy-matching onto a newer sibling ("glm-5.2").
    # Ollama Cloud subscription cancelled — OpenCode Go covers these models.
    # merge_model_specs!(specs, build_ollama_specs("ollama_cloud", specs))
    merge_model_specs!(specs, build_opencode_go_specs("opencode_go", specs))
    merge_model_specs!(specs, build_native_priced_specs(specs))
    # Only after the merges: Go/native rows inherit prices from the full catalog.
    for d in specs
        filter!(e -> routable(lowercase(replace(e["provider_name"], " " => "-"))), d["endpoints"])
    end

    # OpenRouter-gateway fallback for allow-listed catalog models with no directly keyed host.
    if routable("openrouter")
        models_by_id = Dict(m.id => m for m in models)
        for d in specs
            d["id"] in OPENROUTER_GATEWAY_MODELS || continue
            isempty(d["endpoints"]) || continue
            m = get(models_by_id, d["id"], nothing)
            (m === nothing || m.pricing === nothing) && continue
            ep = Dict{String,Any}(
                "provider_name" => "OpenRouter",
                "endpoint_name" => "OpenRouter | $(m.id)",
                "context_length" => m.context_length,
                "pricing" => pricing_to_numeric_dict(OpenRouter.gateway_pricing("openrouter", m.id, list_endpoints)),  # what we bill
                "tag" => "openrouter",
            )
            max_out = try
                outs = [e.max_completion_tokens for e in list_endpoints(m.id).endpoints if e.max_completion_tokens !== nothing]
                isempty(outs) ? nothing : maximum(outs)
            catch
                nothing
            end
            max_out !== nothing && (ep["max_completion_tokens"] = max_out)
            push!(d["endpoints"], ep)
        end
    end

    # Append proxy-only models (cliproxyapi OAuth) missing from the catalog.
    existing_ids = Set(d["id"] for d in specs)
    append!(specs, filter(d -> !(d["id"] in existing_ids), EXTRA_MODELS))

    # Drop models whose owner is excluded (e.g. baidu, tencent) on any host.
    owner_dropped = filter(d -> is_excluded_owner(d["id"]), specs)
    if !isempty(owner_dropped)
        println("\nDropping $(length(owner_dropped)) model(s) with excluded owner:")
        foreach(d -> println("  - $(d["id"])"), owner_dropped)
    end
    filter!(d -> !is_excluded_owner(d["id"]), specs)

    # Drop stale models (:batch/:free variants, pre-2026, or superseded).
    stale_dropped = filter(d -> is_stale_model(d["id"], get(d, "created", nothing)), specs)
    if !isempty(stale_dropped)
        println("\nDropping $(length(stale_dropped)) stale model(s) (variant / pre-$(year(FRESH_CUTOFF)) / superseded):")
        foreach(d -> println("  - $(d["id"])"), stale_dropped)
    end
    filter!(d -> !is_stale_model(d["id"], get(d, "created", nothing)), specs)

    # Drop models with no reachable endpoints (e.g. ~latest aliases, fully
    # excluded-provider models) — they can't be routed, so don't ship them.
    dropped = filter(d -> isempty(d["endpoints"]), specs)
    if !isempty(dropped)
        println("\nDropping $(length(dropped)) model(s) with no endpoints:")
        foreach(d -> println("  - $(d["id"])"), dropped)
    end
    filter!(d -> !isempty(d["endpoints"]), specs)

    println("\nTotal excluded endpoints: $excluded_endpoints_count")

    exotic = filter(d -> get(d, "exotic", false) === true, specs)
    println("Flagged $(length(exotic)) exotic model(s) (hidden behind the frontend's disclosure):")
    foreach(d -> println("  ~ $(d["id"])"), exotic)

    # Sort models alphabetically by id for consistent ordering
    sort!(specs, by=d -> d["id"])

    aliases = Dict{String,String}()

    # Providers list sorted alphabetically for consistent ordering
    providers = sort(list_providers())

    return Dict(
        "models" => specs,
        "aliases" => aliases,
        "total_models" => length(specs),
        "total_aliases" => length(aliases),
        "providers" => providers,
        "excluded_providers" => sort(collect(EXCLUDED_PROVIDERS))
    )
end

# ---------- EU ZDR list ----------

# Models a ZDR account can run (every call goes to eu.openrouter.ai): the model picker and the
# backend dispatch gate read this list (@shared/fbe providerPolicy hasEuZdrEndpoint).
const EU_ZDR_OUT = get(ENV, "EU_ZDR_MODELS_OUTPUT",
    joinpath(homedir(), "repo/todoforai/packages/shared-fbe/src/eu_zdr_models.json"))

function export_eu_zdr_models(out_file=EU_ZDR_OUT)
    url = OpenRouter.OPENROUTER_EU_GATEWAY_URL * "/endpoints/zdr"
    data = JSON3.read(OpenRouter.HTTP.get(url).body).data
    models = sort(unique(String[e.model_id for e in data]))
    isempty(models) && error("empty EU ZDR list from $url, keeping $out_file")
    open(out_file * ".tmp", "w") do io
        JSON3.pretty(io, Dict("source" => url, "models" => models))
    end
    mv(out_file * ".tmp", out_file; force=true)
    println("✅ Exported $(length(models)) EU ZDR models to $out_file")
end

# ---------- Main ----------

function main()
    # Priority: CLI arg > env var > default
    out_file = if length(ARGS) >= 1
        ARGS[1]
    elseif haskey(ENV, "OPENROUTER_MODELS_OUTPUT")
        ENV["OPENROUTER_MODELS_OUTPUT"]
    else
        "models_data_openrouter.json"
    end

    data = build_models_data()
    data["total_models"] == 0 && error("Export produced 0 models; not overwriting $out_file")

    # Write atomically: a temp file in the same dir + rename, so file watchers
    # (e.g. Turbopack) never observe a half-written/empty file mid-export.
    tmp_file = out_file * ".tmp"
    open(tmp_file, "w") do io
        JSON3.pretty(io, data)
    end
    mv(tmp_file, out_file; force=true)
    export_eu_zdr_models()

    total_models = data["total_models"]
    println("✅ Exported $total_models models to $out_file")
end

# Run only when executed as a script (tests `include` this file for the matcher).
if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end