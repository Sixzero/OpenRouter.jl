using HTTP
using JSON3

# Persistent used to bypass CLIProxyAPI; it now goes through it like every
# other OpenAI request. Kept as a no-op so agents that still call it load.
retain_native_persistent!() = nothing

"""
    aigen_raw(prompt, provider_model::String; 
              schema::Union{AbstractRequestSchema, Nothing} = nothing,
              api_key::Union{String, Nothing} = nothing,
              sys_msg = nothing,
              streamcallback::Union{Nothing, AbstractLLMStream} = nothing,
              kwargs...)

Generate text using a specific provider and model, returning raw API response and parsing components.

This function is useful for:
- Testing equivalence between streaming and non-streaming responses
- Debugging API response formats
- Custom response processing

# Returns
- `NamedTuple`: Contains `(result, schema, provider_info, model_id, provider_endpoint, elapsed)`

# Example
```julia
# Compare streaming vs non-streaming raw responses
raw_stream = aigen_raw("Hello", "anthropic:claude-3-sonnet"; streamcallback=HttpStreamCallback())
raw_normal = aigen_raw("Hello", "anthropic:claude-3-sonnet")
```
"""
function aigen_raw(prompt, provider_model::String; 
                   schema::Union{AbstractRequestSchema, Nothing} = nothing,
                   api_key::Union{String, Nothing} = nothing,
                   sys_msg = nothing,
                   streamcallback::Union{Nothing, AbstractLLMStream} = nothing,
                   kwargs...)
    
    # Resolve alias to full provider:model format
    resolved_model = resolve_model_alias(provider_model)
    zdr_model = zdr_route(resolved_model)
    if zdr_model != resolved_model  # key/schema belonged to the old provider
        @info "ZDR reroute" from=resolved_model to=zdr_model maxlog=1000
        resolved_model = zdr_model; api_key = nothing; schema = nothing
    end

    provider_info, model_id, provider_endpoint = parse_provider_model(resolved_model)
    fast = replace(resolved_model, r"\([^)]+\)$" => "") == "openai:$ASTRA_FAST_ID"
    streamcallback isa HttpStreamHooks && (streamcallback.astra_fast = fast)
    if fast
        something(schema, provider_info.schema) isa ResponseSchema || throw(ArgumentError("Astra Fast requires Responses"))
        kwargs = pairs((; kwargs..., service_tier="priority"))
    end
    if endswith(resolved_model, "(persistent)")
        something(schema, provider_info.schema) isa ResponseSchema ||
            throw(ArgumentError("Persistent needs the OpenAI Responses API"))
        model_id = PERSISTENT_ASTRA
    end
    
    # Record start time for elapsed calculation
    start_time = time()
    
    result = _aigen_core(prompt, provider_info, model_id, provider_endpoint; schema, api_key, sys_msg, streamcallback, kwargs...)
    
    if fast
        provider_endpoint = astra_served_endpoint(provider_endpoint, result)
    end
    elapsed = time() - start_time
    
    # Get schema for extraction if not provided
    if schema === nothing
        schema = get_provider_schema(provider_info, model_id)
    end
    
    return (
        result = result,
        schema = schema,
        provider_info = provider_info,
        model_id = model_id,
        provider_endpoint = provider_endpoint,
        elapsed = elapsed
    )
end

"""
    aigen(prompt, provider_model::String; ...)
    aigen(prompt, config::ModelConfig; ...)

Generate text using a specific provider and model, or a ModelConfig.

# Arguments
- `prompt`: The input prompt (String or Vector of message dicts)
- `provider_model::String`: Format "Provider:model/slug" (e.g., "Together:moonshotai/kimi-k2-thinking")
- `config::ModelConfig`: Model configuration with slug and parameters

# Keyword Arguments
- `schema::Union{AbstractRequestSchema, Nothing}`: Request schema to use (auto-detected if not provided)
- `api_key::Union{String, Nothing}`: Provider-specific API key (auto-detected from env if not provided)
- `sys_msg`: System message/instruction
- `streamcallback::Union{Nothing, AbstractLLMStream}`: Stream callback for real-time processing
- `kwargs...`: Additional API parameters

# Returns
- `AIMessage`: Generated response with metadata (cost, tokens, etc.)

# Example
```julia
# Using string slug
response = aigen("Write a haiku about Julia programming", "Together:moonshotai/kimi-k2-thinking")

# Using ModelConfig
config = ModelConfig("openai:openai/gpt-5.1"; temperature=0.7, max_tokens=1000)
response = aigen("Hello", config)

# Using system message
response = aigen("Hello", "Anthropic:claude-3-sonnet"; sys_msg="You are a helpful assistant")

# Using streaming
using OpenRouter
callback = HttpStreamCallback(; out=stdout)
response = aigen("Count to 10", "anthropic:anthropic/claude-haiku-4.5"; streamcallback=callback)
```
"""
function aigen(prompt, provider_model::String;
               schema::Union{AbstractRequestSchema, Nothing} = nothing,
               api_key::Union{String, Nothing} = nothing,
               sys_msg = nothing,
               streamcallback::Union{Nothing, AbstractLLMStream} = nothing,
               verbose=nothing,
               kwargs...)

    # Get raw response and all components
    raw = aigen_raw(prompt, provider_model; schema, api_key, sys_msg, streamcallback, verbose, kwargs...)
    
    return AIMessage(raw.schema, raw.result; endpoint=raw.provider_endpoint, elapsed=raw.elapsed, model_id=raw.model_id)
end

# ModelConfig overload
function aigen(prompt, config::ModelConfig;
               api_key::Union{String, Nothing} = nothing,
               sys_msg = nothing,
               streamcallback::Union{Nothing, AbstractLLMStream} = nothing,
               verbose=nothing,
               kwargs...)
    
    # Extract config and merge kwargs
    slug, schema, merged_kwargs = extract_config(config, kwargs)
    
    # Use schema from config if not overridden
    schema = coalesce(get(kwargs, :schema, nothing), schema)
    
    return aigen(prompt, slug;
                 schema=schema,
                 api_key=api_key,
                 sys_msg=sys_msg,
                 streamcallback=streamcallback,
                 verbose=verbose,
                 merged_kwargs...)
end

"""
    aigen(; prompt, model, kwargs...)
Kwarg-only version of aigen.
```
"""
function aigen(; prompt, model, kwargs...)
    aigen(prompt, model; kwargs...)
end

"""
Default `max_tokens` cap for Anthropic, matching Claude Code (64000, measured on the
wire 2026-11-04). With adaptive thinking this budget covers thinking + answer.
"""
const ANTHROPIC_DEFAULT_MAX_TOKENS = 64000

"""
Anthropic requires `max_tokens`; when the caller didn't set one, default to the
model's catalog max output capped at `ANTHROPIC_DEFAULT_MAX_TOKENS` instead of the
conservative schema fallback (4096). Other schemas are left untouched.
"""
function with_default_max_tokens(schema::AbstractRequestSchema, endpoint::ProviderEndpoint, kwargs)
    if schema isa AnthropicSchema && !haskey(kwargs, :max_tokens) &&
       endpoint.max_completion_tokens !== nothing
        return pairs((; kwargs..., max_tokens = min(endpoint.max_completion_tokens, ANTHROPIC_DEFAULT_MAX_TOKENS)))
    end
    return kwargs
end

const THINKING_LEVEL_SUFFIX = r"^(.*?)\((none|minimal|low|medium|high|xhigh|max)\)$"

"""
Providers with `thinking_suffix == :reasoning_effort` get `model(level)` split into a bare
model id plus `reasoning_effort = level` (explicit kwarg wins). Everything else keeps the
suffix on the id. Numeric budgets like `(16384)` are always passed through.
"""
function with_thinking_suffix(provider_info::ProviderInfo, model_id::AbstractString, kwargs)
    provider_info.thinking_suffix == :reasoning_effort || return model_id, kwargs
    m = match(THINKING_LEVEL_SUFFIX, model_id)
    m === nothing && return model_id, kwargs
    haskey(kwargs, :reasoning_effort) && return m[1], kwargs
    return m[1], pairs((; kwargs..., reasoning_effort = m[2]))
end

"""
Preferred upstreams per model on the OpenRouter gateway, tried in order before OpenRouter's
own price-weighted routing (`allow_fallbacks` stays on: a down upstream never fails the call).
For models where the cheapest hosts are the flakiest; tags are OpenRouter provider slugs.
"""
const GATEWAY_PROVIDER_ORDER = Dict{String,Vector{String}}(
    # Opencode Go's quota fallback lands here; Together has the best TTFT (benchmarks/ttft).
    "deepseek/deepseek-v4.1-flash" => ["together"],
)

"""
OpenRouter gateway extras: no training on inputs (+ ZDR on the EU host), and for Claude
OpenRouter's automatic prompt caching (top-level `cache_control`, moving breakpoint; works on
Anthropic, Bedrock and Vertex) since chat-completions messages carry no cache markers.
"""
function gateway_payload!(payload::AbstractDict, provider_info::ProviderInfo, model_id::AbstractString, cache)
    deny_data_collection!(payload; zdr = provider_info.base_url == OPENROUTER_EU_GATEWAY_URL)
    order = get(GATEWAY_PROVIDER_ORDER, model_id, nothing)
    order !== nothing && provider_info.base_url == OPENROUTER_GATEWAY_URL && (payload["provider"]["order"] = order)
    cache !== nothing && startswith(model_id, "anthropic/") && (payload["cache_control"] = Dict("type" => "ephemeral"))
    payload
end

# HTTP statuses where trying a different API key (`<ENV_VAR>_2`, `<ENV_VAR>_FALLBACK`, ...)
# before any stream chunks have been emitted can recover the request (bad/revoked key,
# exhausted credit, account restriction, or per-key rate limit).
const KEY_FALLBACK_STATUSES = (401, 402, 403, 429)

function _http_error_status(e)::Union{Int, Nothing}
    e isa HTTP.StatusError && return Int(e.status)
    if e isa HTTP.RequestError
        e.request isa HTTP.Response && return Int(e.request.status)
        if e.request isa HTTP.Request && e.request.response isa HTTP.Response
            return Int(e.request.response.status)
        end
    end
    return nothing
end

function _is_key_fallback_error(e)::Bool
    status = _http_error_status(e)
    return status !== nothing && status in KEY_FALLBACK_STATUSES
end

function _resolve_api_keys(provider_info::ProviderInfo, api_key::Union{AbstractString, Nothing})::Vector{String}
    env_var = provider_info.api_key_env_var
    pool = env_var === nothing ? String[] : env_key_pool(env_var)
    fallbacks = env_var === nothing ? String[] : env_key_pool("$(env_var)_FALLBACK")
    all_env = unique(vcat(pool, fallbacks))

    if api_key !== nothing
        k = String(api_key)
        # If the caller (e.g. an external key manager/load balancer) picked a key from our env
        # pool, keep it first and fall back to the remaining pool + `_FALLBACK` keys on failure.
        # A foreign/BYOK key stays isolated and never falls back to server env keys.
        return k in all_env ? [k; filter(!=(k), all_env)] : [k]
    end
    env_var === nothing && return [""]  # providers like Ollama that don't require auth
    isempty(all_env) && throw(ArgumentError("API key not found in environment variable $env_var"))
    return all_env
end

"""
Core function that handles both streaming and non-streaming API calls.
"""
function _aigen_core(prompt, provider_info::ProviderInfo, model_id::AbstractString, provider_endpoint::ProviderEndpoint; 
                     schema::Union{AbstractRequestSchema, Nothing} = nothing,
                     api_key::Union{AbstractString, Nothing} = nothing,
                     sys_msg = nothing,
                     streamcallback::Union{Nothing, AbstractLLMStream} = nothing,
                     verbose = nothing,
                     kwargs...)
    
    # Get schema (prefer explicit, otherwise provider default with model awareness)
    protocolSchema = schema === nothing ? get_provider_schema(provider_info, model_id) : schema
    
    # Get API key(s) (prefer explicit, otherwise env var pool: VAR, VAR_2, VAR_3, ...)
    api_keys = _resolve_api_keys(provider_info, api_key)
    
    # Build request payload using schema (pass stream as positional argument)
    stream_flag = streamcallback !== nothing
    kwargs = with_default_max_tokens(protocolSchema, provider_endpoint, kwargs)
    model_id, kwargs = with_thinking_suffix(provider_info, model_id, kwargs)
    payload = build_payload(protocolSchema, prompt, model_id, sys_msg, stream_flag; kwargs...)
    is_openrouter_gateway(provider_info) && gateway_payload!(payload, provider_info, model_id, get(kwargs, :cache, nothing))
    !isnothing(verbose) && !!verbose && @show payload
    
    # Build URL using schema (resolve env-var placeholders like <account_id>)
    base_url = resolve_base_url(provider_info.base_url)
    url = build_url(protocolSchema, base_url, model_id, stream_flag)
    body = JSON3.write(payload)

    if streamcallback !== nothing
        # Configure stream callback with schema and provider info
        configure_stream_callback!(streamcallback, protocolSchema, provider_info, provider_endpoint)
        @debug "LLM request (stream)" model=model_id size=request_size_report(body)
    else
        @debug "LLM request" model=model_id size=request_size_report(body)
    end

    for (idx, key) in enumerate(api_keys)
        headers = build_headers(provider_info, key)
        response = try
            if streamcallback === nothing
                try
                    HTTP.post(url, headers, body)
                catch e
                    if e isa HTTP.StatusError && e.status == 400
                        refusal = refusal_from_http_error(e.status, String(copy(e.response.body)), body)
                        refusal === nothing || throw(refusal)
                    end
                    rethrow()
                end
            else
                streamed_request!(streamcallback, url, headers, body)
            end
        catch e
            if idx < length(api_keys) && _is_key_fallback_error(e)
                @warn "Provider API key failed, falling back to next key" env_var=provider_info.api_key_env_var key_index=idx next_index=idx+1 status=_http_error_status(e) model=model_id
                continue
            end
            rethrow()
        end

        if response.status != 200
            log_request_failure(response.status, body)
            error("API request failed with status $(response.status): $(String(response.body))")
        end

        return JSON3.read(response.body, Dict)
    end
    error("Unreachable: _resolve_api_keys returned empty key list")
end

# Match endpoint by slug. Needed because provider_name can have spaces ("Moonshot AI"),
# hyphens ("Moonshot-AI"), and tags can be suffixed ("moonshotai/int4"), so plain
# equality fails. We normalize by stripping spaces and hyphens.
_norm_slug(s::AbstractString) = replace(replace(lowercase(s), " " => ""), "-" => "")
function endpoint_matches_provider(endpoint, provider_lower::AbstractString)::Bool
    pnorm = _norm_slug(provider_lower)
    _norm_slug(endpoint.provider_name) == pnorm && return true
    tag = endpoint.tag
    tag === nothing && return false
    tag == provider_lower && return true
    tag_slug = _norm_slug(split(tag, "/")[1])
    return tag_slug == pnorm
end

function find_provider_endpoint(cached_model::CachedModel, provider::AbstractString)
    cached_model.endpoints === nothing && return nothing
    for endpoint in cached_model.endpoints.endpoints
        endpoint_matches_provider(endpoint, provider) && return endpoint
    end
    return nothing
end

"""EU in-region price over the author's list price. Providers charge ~+10% in-region (OpenRouter EU,
Bedrock/Vertex EU); +10% passes that cost through at list price × 1.1. Shown in the picker as shared-fer EU_PRICE_FACTOR."""
const EU_PRICE_FACTOR = 1.1

"""
Billing price for an OpenRouter gateway: the model author's own catalog endpoint (anthropic, openai, …;
else any listed), its priciest variant (`openai` over `openai/flex`), else the model-level catalog price;
× `factor` — `EU_PRICE_FACTOR` for `openrouter_eu` (same EU uplift as `PRICED_AS`), 1 for `openrouter`.
Unpriced would bill \$0, so a model without a catalog price is rejected.
"""
function gateway_pricing(provider::AbstractString, model_id::AbstractString, endpoint_fetcher; factor::Float64=1.0)
    cached = get_model(model_id; fetch_endpoints=true, endpoint_fetcher)
    price(p, f) = p === nothing ? nothing : tryparse(Float64, something(getfield(p, f), ""))
    priced(p) = all(f -> (v = price(p, f); v !== nothing && v >= 0), (:prompt, :completion))  # -1 = variable (router) price
    eps = cached === nothing || cached.endpoints === nothing ? [] : filter(e -> priced(e.pricing), cached.endpoints.endpoints)
    author = filter(e -> endpoint_matches_provider(e, first(split(model_id, "/"))), eps)
    pricing = !isempty(eps) ? argmax(e -> price(e.pricing, :prompt) + price(e.pricing, :completion), isempty(author) ? eps : author).pricing :
              cached !== nothing && priced(cached.model.pricing) ? cached.model.pricing :
              throw(ArgumentError("No catalog price for $provider:$model_id"))
    return factor == 1 ? pricing : scale_pricing(pricing, factor)
end

# Parse "Provider:author/model_id" into (ProviderInfo, "transformed_model_id", ProviderEndpoint)
function parse_provider_model(provider_model::AbstractString; endpoint_fetcher=list_endpoints)
    parts = split(provider_model, ":", limit=2)
    length(parts) == 2 || throw(ArgumentError("Modelname must be in format \"provider:author/model_id\", got \"$provider_model\""))
    
    provider_name = parts[1]
    model_id = parts[2]

    # Strip thinking/budget suffix `(...)` for lookup; re-append to transformed id.
    # E.g. "anthropic/claude-opus-4.7(high)" -> lookup "anthropic/claude-opus-4.7", suffix "(high)".
    suffix_m = match(r"^(.*?)(\([^()]*\))$", model_id)
    lookup_model_id = suffix_m === nothing ? model_id : suffix_m.captures[1]
    model_suffix    = suffix_m === nothing ? "" : suffix_m.captures[2]

    if lookup_model_id == ASTRA_FAST_ID
        provider_name == "openai" && (isempty(model_suffix) || occursin(r"^\((low|medium|high|xhigh|max)\)$", model_suffix)) ||
            throw(ArgumentError("Astra Fast requires native OpenAI and an ordinary effort"))
        lookup_model_id = ASTRA_BASE_ID
    elseif astra_base_id(lookup_model_id) != lookup_model_id
        # Old Ultra aliases retain neither their forced effort nor an extra charge.
        lowercase(provider_name) == "openai" || throw(ArgumentError("Retired Astra alias requires native OpenAI"))
        lookup_model_id = astra_base_id(lookup_model_id)
        model_suffix = ""
    end

    if model_suffix == "(persistent)" && (lowercase(provider_name) != "openai" || lookup_model_id != "openai/gpt-6.3-astra")
        throw(ArgumentError("Persistent is available only for openai:openai/gpt-6.3-astra"))
    end
    # Get provider info
    provider_info = get_provider_info(lowercase(provider_name))
    provider_info === nothing && throw(ArgumentError("Unknown provider: $provider_name. Available: $(join(sort(list_known_providers()), ", "))"))

    lc_name = lowercase(provider_name)
    # Bedrock/Vertex reject `(…)` in model ids; no thinking-suffix conversion for them yet, so drop it.
    lc_name in ("anthropic_eu", "vertex_eu") && (model_suffix = "")

    # Early return for echo providers - skip model lookup entirely (avoids network during precompile)
    if startswith(lc_name, "echo")
        transformed_model_id = transform_model_name(provider_info, lookup_model_id) * model_suffix
        return provider_info, transformed_model_id, create_stub_endpoint(provider_name, lookup_model_id)
    end

    # OpenRouter gateway providers (openrouter, crucible, ...): pass the full model id
    # through (incl. `:free`/variant suffixes) and skip endpoint metadata matching -
    # OpenRouter handles upstream provider routing itself.
    if is_openrouter_gateway(provider_info)
        transformed_model_id = transform_model_name(provider_info, lookup_model_id) * model_suffix
        pricing = gateway_pricing(lc_name, lookup_model_id, endpoint_fetcher; factor=lc_name == "openrouter_eu" ? EU_PRICE_FACTOR : 1.0)
        return provider_info, transformed_model_id, create_stub_endpoint(provider_name, lookup_model_id; pricing)
    end

    # Ollama has no directly addressable OpenRouter metadata; its export performs
    # fuzzy catalog matching separately.
    if provider_info.schema isa OllamaSchema
        transformed_model_id = transform_model_name(provider_info, lookup_model_id) * model_suffix
        return provider_info, transformed_model_id, create_stub_endpoint_zero_pricing(provider_name, lookup_model_id)
    end

    # Providers OpenRouter doesn't list: our own price table (NATIVE_PRICING).
    # Checked before get_model so models absent from OpenRouter's catalog (e.g. SubQ) resolve.
    native = get(NATIVE_PRICING, lc_name, nothing)
    if native !== nothing
        pricing = get(native, lookup_model_id, nothing)
        pricing === nothing && throw(ArgumentError("Provider $provider_name does not host model $lookup_model_id. Available: $(join(sort(collect(keys(native))), ", "))"))
        transformed_model_id = transform_model_name(provider_info, lookup_model_id) * model_suffix
        return provider_info, transformed_model_id, create_stub_endpoint(provider_name, lookup_model_id; pricing)
    end

    gap = get(get(CATALOG_GAP_PRICING, lc_name, Dict{String,Pricing}()), lookup_model_id, nothing)

    # Get the cached model with endpoints
    cached_model = get_model(lookup_model_id; fetch_endpoints=true, endpoint_fetcher=endpoint_fetcher)
    # OpenCode Go lists models OpenRouter never will (stealth/free ids like `hungerg-free`):
    # pass them through and let Go answer. Zero-priced (flat subscription); an id Go
    # doesn't serve fails there with its own error.
    if cached_model === nothing && lc_name == "opencode_go"
        @warn "opencode_go: $lookup_model_id not in the catalog, passing through unpriced"
        transformed_model_id = transform_model_name(provider_info, lookup_model_id) * model_suffix
        return provider_info, transformed_model_id, create_stub_endpoint_zero_pricing(provider_name, lookup_model_id)
    end
    if cached_model === nothing
        if gap !== nothing
            transformed_model_id = transform_model_name(provider_info, lookup_model_id) * model_suffix
            return provider_info, transformed_model_id, create_stub_endpoint(provider_name, lookup_model_id; pricing=gap)
        end
    end
    if cached_model === nothing
        # For other providers, this is an error - show helpful message
        available_models = list_models(lowercase(provider_name))
        model_ids = [m.id for m in available_models]
        hint = "\nHint: Available models for $provider_name: $(join(model_ids, ", "))"
        throw(ArgumentError("Model not found: $lookup_model_id. Use update_db() to refresh the model database.$hint"))
    end
    
    # OpenCode Go shares canonical OpenRouter model rows but is not itself an
    # OpenRouter endpoint. Reuse the canonical model's primary pricing for billing.
    if lc_name == "opencode_go"
        isempty(cached_model.endpoints.endpoints) && throw(ArgumentError("No priced catalog endpoint found for $lookup_model_id"))
        twin = cached_model.endpoints.endpoints[1]
        transformed_model_id = transform_model_name(provider_info, lookup_model_id) * model_suffix
        return provider_info, transformed_model_id,
               create_stub_endpoint(provider_name, lookup_model_id; pricing=twin.pricing)
    end

    # Alias slugs have no catalog endpoint of their own: bill with the twin's pricing.
    twin_slug, price_mult = get(PRICED_AS, lc_name, (lc_name, 1.0))
    provider_lower = twin_slug
    provider_endpoint = find_provider_endpoint(cached_model, provider_lower)
    if provider_endpoint === nothing && gap === nothing
        # A cached provider list can predate a new hosting endpoint. Refresh once
        # before rejecting the route, without refetching the entire catalog.
        # A known gap price skips this request: repeated refreshes could never
        # succeed, and an OpenRouter outage must not break the native route.
        cached_model = get_model(lookup_model_id; refresh_endpoints=true, endpoint_fetcher=endpoint_fetcher)
        provider_endpoint = find_provider_endpoint(cached_model, provider_lower)
    end
    if provider_endpoint === nothing && gap !== nothing
        provider_endpoint = create_stub_endpoint(provider_name, lookup_model_id; pricing=gap)
    end
    if provider_endpoint === nothing
        available = join([ep.provider_name for ep in cached_model.endpoints.endpoints], ", ")
        throw(ArgumentError("Provider $provider_name does not host model $lookup_model_id. Available providers: $available"))
    end

    # Handle endpoint override (tag contains ">original>override_provider")
    # (Not for priced-up aliases like openai_eu: the twin only lends pricing, never routing.)
    if price_mult == 1.0 && provider_endpoint.tag !== nothing && contains(provider_endpoint.tag, ">")
        override_provider = split(provider_endpoint.tag, ">")[end]
        provider_info = get_provider_info(override_provider)
    end

    # Transform model name according to provider rules; re-append thinking suffix for the proxy.
    transformed_model_id = transform_model_name(provider_info, lookup_model_id) * model_suffix

    if price_mult != 1.0
        # Copy: the cached catalog endpoint is shared with the twin provider.
        provider_endpoint = deepcopy(provider_endpoint)
        provider_endpoint.provider_name = lc_name
        provider_endpoint.pricing = scale_pricing(provider_endpoint.pricing, price_mult)
    end
    return provider_info, transformed_model_id, provider_endpoint
end

"""
Alias slug => (catalog provider it is billed as, price multiplier).
- `vertex`: same Gemini API as `google-ai-studio` (no catalog endpoint of its own).
- `openai_eu`, `azure`, `anthropic_eu` (Bedrock EU), `vertex_eu`: EU in-region, `EU_PRICE_FACTOR`.
"""
const PRICED_AS = Dict{String,Tuple{String,Float64}}(
    "vertex"    => ("google-ai-studio", 1.0),
    "openai_eu" => ("openai", EU_PRICE_FACTOR),
    "azure"     => ("openai", EU_PRICE_FACTOR),
    "anthropic_eu" => ("anthropic", EU_PRICE_FACTOR),
    "vertex_eu" => ("anthropic", EU_PRICE_FACTOR),
)

# A request is not proof of service. A missing tier or a downgrade always costs
# the ordinary Astra rate; keep the cached endpoint (including its promo key) intact.
function astra_served_endpoint(ep::ProviderEndpoint, response)
    response isa AbstractDict && get(response, "service_tier", nothing) == "priority" || return ep
    priced = deepcopy(ep)
    priced.pricing = scale_pricing(ep.pricing, 2.0; tokens_only=true)
    return priced
end

scale_pricing(::Nothing, ::Float64; tokens_only=false) = nothing
function scale_pricing(p::Pricing, k::Float64; tokens_only=false)
    sc(x) = (v = x === nothing ? nothing : tryparse(Float64, x); v === nothing || v < 0 ? x : string(v * k))  # keep -1 sentinels
    Pricing(; prompt=sc(p.prompt), completion=sc(p.completion), request=tokens_only ? p.request : sc(p.request),
        image=sc(p.image), web_search=tokens_only ? p.web_search : sc(p.web_search), internal_reasoning=sc(p.internal_reasoning),
        image_output=sc(p.image_output), audio=sc(p.audio), input_audio_cache=sc(p.input_audio_cache),
        input_cache_read=sc(p.input_cache_read), input_cache_write=sc(p.input_cache_write),
        discount=p.discount)
end

"""
The model declined to answer (safety policy), so the response has no content at
all. Without its own type this surfaced as `extract_content`'s "Unexpected
response format: <raw dict>", which reads like our bug; and callers must not
retry it — the same prompt refuses again, deterministically.
"""
struct ModelRefusalError <: Exception
    model::String
    category::Union{Nothing,String}   # e.g. "bio" (Anthropic stop_details)
    detail::Union{Nothing,String}     # raw provider finish_reason / code / message
end
ModelRefusalError(model, category) = ModelRefusalError(model, category, nothing)

function Base.showerror(io::IO, e::ModelRefusalError)
    parts = String[]
    e.category === nothing || push!(parts, "flagged as: $(e.category)")
    if e.detail !== nothing
        d = rstrip(e.detail, '.')
        if !isempty(d) && lowercase(d) != "refusal"
            push!(parts, "provider: $d")
        end
    end
    reason = isempty(parts) ? "" : " ($(join(parts, "; ")))"
    print(io,
        "`$(e.model)` refused to answer this request$reason. ",
        "Provider safety filters sometimes block normal requests by mistake; rephrase or switch models.")
end

const REFUSAL_CODES = Dict(
    "content_filter" => nothing, "content_policy_violation" => nothing,
    "image_content_policy_violation" => nothing, "cyber_policy" => "cyber",
    "cyber_policy_violation" => "cyber", "bio_policy" => "bio",
    "misalignment_policy_violation" => "misalignment",
)

# Match provider error fields, not arbitrary text echoed elsewhere in the body.
function refusal_from_error_text(text::AbstractString, request::AbstractString)
    raw = strip(text)
    envelope = if startswith(raw, "{")
        try
            JSON3.read(raw, Dict{String,Any})
        catch e
            e isa ArgumentError || rethrow()
            return nothing
        end
    else
        raw
    end
    err = envelope
    if envelope isa AbstractDict
        response = get(envelope, "response", nothing)
        nested = response isa AbstractDict ? get(response, "error", envelope) : envelope
        err = get(envelope, "error", nested)
    end
    code = err isa AbstractDict ? get(err, "code", nothing) : nothing
    raw_msg = err isa AbstractDict ? get(err, "message", "") : err
    raw_msg = raw_msg isa AbstractString ? replace(strip(raw_msg), r"\s+" => " ") : ""
    message = lowercase(raw_msg)
    category = if haskey(REFUSAL_CODES, code)
        REFUSAL_CODES[code]
    elseif (m = match(r"^claude refusal(?: \(([\w-]+)\))?(?::|$)", message)) !== nothing
        m[1]
    elseif startswith(message, "this content was flagged for possible biological risk")
        "bio"
    elseif startswith(message, "this content was flagged for possible cybersecurity risk") ||
           startswith(message, "this request has been flagged for possible cybersecurity risk") ||
           (occursin("triggered restrictions on violative cyber content", message) && occursin("anthropic's usage policy", message))
        "cyber"
    elseif startswith(message, "this request was blocked due to a misalignment policy violation")
        "misalignment"
    elseif startswith(message, "invalid prompt: we've limited access to this content for safety reasons") ||
           (startswith(message, "this request was blocked by gemini's filters.") && occursin("https://policies.google.com/terms/generative-ai/use-policy", message))
        nothing
    else
        return nothing
    end
    model = match(r"\"model\"\s*:\s*\"([^\"]+)\"", request)
    detail_raw = !isempty(raw_msg) ? raw_msg : (code isa AbstractString && !isempty(code) ? String(code) : nothing)
    detail = detail_raw === nothing ? nothing : first(detail_raw, 200)
    ModelRefusalError(model === nothing ? "the model" : model[1], category, detail)
end

refusal_from_http_error(status::Integer, body::AbstractString, request::AbstractString) =
    status == 400 ? refusal_from_error_text(body, request) : nothing

# Anthropic `refusal`, OpenAI `content_filter`, Gemini `SAFETY`/`PROHIBITED_CONTENT`.
const REFUSAL_FINISH_REASONS = Set(["refusal", "content_filter", "safety", "prohibited_content"])

"""
    AIMessage(schema::AbstractRequestSchema, result::Dict; endpoint=nothing, elapsed=-1.0, model_id=nothing)

Construct an AIMessage by extracting all fields from raw API result.
If `endpoint` is provided, cost is calculated from token usage. `model_id` (the wire id)
binds the replayable reasoning items to the model that produced them.
Throws [`ModelRefusalError`](@ref) when the model declined and returned no content.
"""
function AIMessage(schema::AbstractRequestSchema, result::Dict;
                   endpoint::Union{Nothing,ProviderEndpoint}=nothing, elapsed::Float64=-1.0,
                   model_id::Union{Nothing,AbstractString}=nothing)
    finish_reason = extract_finish_reason(schema, result)
    # Check refusal BEFORE extract_content: on a refusal there is no content block
    # and some schemas throw on that shape.
    if finish_reason !== nothing && lowercase(String(finish_reason)) in REFUSAL_FINISH_REASONS
        throw(ModelRefusalError(string(get(result, "model", "the model")),
                                get(get(result, "stop_details", Dict()), "category", nothing),
                                string(finish_reason)))
    end
    content = something(extract_content(schema, result), "")
    tokens = extract_tokens(schema, result)
    reported_cost = extract_reported_cost(schema, result)
    cost = endpoint === nothing ? nothing : resolve_cost(endpoint, tokens, reported_cost)
    tool_calls = extract_tool_calls(schema, result)
    image_data = extract_images(schema, result)
    # Text-less, tool-less, image-less HTTP 200: extract_content threw the raw body away, so nobody
    # can tell afterwards whether the model sent an empty text block, thinking only, or nothing.
    if isempty(strip(content)) && (tool_calls === nothing || isempty(tool_calls)) && image_data === nothing
        @warn "Model response has no text and no tool calls" model=get(result, "model", nothing) finish_reason raw=first(JSON3.write(result), 1000)
    end
    return AIMessage(
        content = content,
        finish_reason = finish_reason,
        tokens = tokens,
        elapsed = elapsed,
        cost = cost,
        reasoning = extract_reasoning(schema, result),
        tool_calls = tool_calls,
        image_data = image_data,
        reasoning_items = (items = schema isa ResponseSchema && model_id == PERSISTENT_ASTRA ?
            collect(Any, get(result, "output", Any[])) : extract_reasoning_items(schema, result)),
        reasoning_model = items === nothing || model_id === nothing ? nothing : String(model_id),
    )
end