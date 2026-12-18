"""
    RunInfo(; creation_time=time(), inference_start=nothing, last_message_time=nothing, stop_sequence=nothing, ttft_ms=nothing)

Tracks run statistics and metadata during the streaming process.

# Fields
- `creation_time`: When the callback was created
- `inference_start`: When the model started processing
- `last_message_time`: Timestamp of the last received message
- `stop_sequence`: The sequence that caused the generation to stop (if any). For OpenAI this can be:
  - A specific stop sequence provided in the chunk's delta.stop_sequence
  - "stop" if finish_reason is "stop"
  For Anthropic this is the stop_sequence provided in the chunk.
- `ttft_ms`: Time to first token in milliseconds (from provider's sla_metrics if available)

# Timing Methods
- `get_total_elapsed(info)`: Get total elapsed time since callback creation
- `get_inference_elapsed(info)`: Get elapsed time for inference phase only
"""
@kwdef mutable struct RunInfo
    creation_time::Float64 = time()
    inference_start::Union{Float64,Nothing} = nothing
    last_message_time::Union{Float64,Nothing} = nothing
    stop_sequence::Union{String,Nothing} = nothing
    ttft_ms::Union{Int,Nothing} = nothing
end

@kwdef mutable struct RunInfoMeta
    tokens::TokenCounts = TokenCounts()
    cost::Float64 = 0.0
    elapsed::Float64 = 0.0
    model_info::Union{String,Nothing} = nothing
end

# Add utility functions for RunInfo
"""
    get_total_elapsed(info::RunInfo)

Get total elapsed time since callback creation.
Returns time in seconds or nothing if no messages received.
"""
get_total_elapsed(info::RunInfo) = !isnothing(info.last_message_time) ? info.last_message_time - info.creation_time : nothing

"""
    get_inference_elapsed(info::RunInfo)

Get elapsed time for inference (time between first inference and last message).
Returns time in seconds or nothing if inference hasn't started.
"""
get_inference_elapsed(info::RunInfo) = !isnothing(info.inference_start) && !isnothing(info.last_message_time) ?
    info.last_message_time - info.inference_start : nothing

"""
    needs_tool_execution(info::RunInfo)

Check if the run was terminated because the model is requested tool execution (with stop_sequence).
"""
function needs_tool_execution(info::RunInfo)
    return !isnothing(info.stop_sequence)
end

# Color constants
const REASONING_COLOR = "\e[94m"  # Light blue ANSI escape code
const RESET_COLOR = "\e[0m"      # Reset ANSI escape code

"""
    HttpStreamHooks

A stream callback that combines token counting with customizable hooks for various events.
"""
@kwdef mutable struct HttpStreamHooks <: AbstractLLMStream
    out::IO = stdout
    schema::Union{AbstractRequestSchema, Nothing} = nothing
    chunks::Vector{<:StreamChunk} = StreamChunk[]
    verbose::Bool = false
    kwargs::NamedTuple = NamedTuple()
    run_info::RunInfo = RunInfo()
    model::Union{String,Nothing} = nothing
    acc_tokens::TokenCounts = TokenCounts()  # Accumulated token counts (schema‑specific)
    reported_cost::Union{Nothing,Float64} = nothing  # Provider-reported USD cost (usage.cost)

    # Internal state
    in_reasoning_mode::Bool = false
    usr_meta_triggered::Bool = false
    ai_meta_triggered::Bool = false
    is_done_flag::Bool = false

    # Provider endpoint for cost calculation
    provider_endpoint::Union{ProviderEndpoint, Nothing} = nothing
    astra_fast::Bool = false

    # Audit trail of who served the call: host, provider request ids, response id,
    # upstream provider (OpenRouter `provider`). Filled before `on_meta_ai` fires.
    provenance::Dict{String,Any} = Dict{String,Any}()

    # Hooks with default implementations
    content_formatter::Function = identity
    reasoning_formatter::Function = text -> "$(REASONING_COLOR)$text$(RESET_COLOR)"
    on_meta_usr::Function = (tokens, cost=0.0, elapsed=nothing) -> format_user_meta(tokens, cost, elapsed)
    on_meta_ai::Function = (tokens, cost=0.0, elapsed=nothing) -> format_ai_meta(tokens, cost, elapsed)
    on_done::Function = () -> nothing
    on_start::Function = () -> nothing
    on_stop_sequence::Function = identity
    # Live tool-call arguments: (index, id, name, args_delta). id/name are set on the
    # first event of a call and `nothing` afterwards; `index` ties deltas together.
    on_tool_delta::Function = (index, id, name, args) -> nothing
end

# Default formatters
function format_user_meta(tokens::TokenCounts, cost::Float64, elapsed::Union{Float64, Nothing})
    return "User tokens: $(tokens.prompt_tokens), Cost: \$$(round(cost, digits=6))"
end

function format_ai_meta(tokens::TokenCounts, cost::Float64, elapsed::Union{Float64, Nothing})
    elapsed_str = elapsed !== nothing ? ", Time: $(round(elapsed, digits=2))s" : ""
    return "AI tokens: $(tokens.completion_tokens), Cost: \$$(round(cost, digits=6))$elapsed_str"
end

function configure_stream_callback!(cb::HttpStreamHooks, schema::AbstractRequestSchema, provider_info::ProviderInfo, provider_endpoint::ProviderEndpoint)
    cb.schema = schema
    cb.provider_endpoint = provider_endpoint
    return cb
end

# Response headers that identify a request on the provider side (support tickets, provider logs).
const PROVENANCE_HEADERS = ("x-request-id", "request-id", "x-amzn-requestid", "apim-request-id",
                            "x-generation-id", "x-ms-region", "x-ms-served-model")

function record_response_provenance!(cb::HttpStreamHooks, url, response)
    empty!(cb.provenance)  # a retried request reuses the hooks: keep only the call that answered
    cb.reported_cost = nothing
    cb.provenance["host"] = HTTP.URI(url).host
    for (k, v) in response.headers
        lk = lowercase(k)
        lk in PROVENANCE_HEADERS && (cb.provenance[lk] = v)
    end
    return nothing
end

# First value seen wins, per field: response id (OpenAI-compat `id`, Anthropic `message.id`,
# Responses API `response.id`, Gemini `responseId`), served model, OpenRouter's upstream `provider`.
function record_chunk_provenance!(p::Dict{String,Any}, chunk::StreamChunk)
    j = chunk.json
    j isa JSON3.Object || return nothing
    first!(k, v) = v isa AbstractString && !isempty(v) && !haskey(p, k) && (p[k] = String(v))
    for o in (j, get(j, :message, nothing), get(j, :response, nothing))
        o isa JSON3.Object || continue
        first!("responseId", get(o, :id, nothing))
        first!("servedModel", get(o, :model, nothing))
    end
    first!("responseId", get(j, :responseId, nothing))
    first!("servedModel", get(j, :modelVersion, nothing))
    first!("upstream", get(j, :provider, nothing))
    return nothing
end

# Extract model from chunk based on schema
function extract_model_from_chunk(schema::AbstractRequestSchema, chunk::StreamChunk)
    if !isnothing(chunk.json)
        return get(chunk.json, :model, nothing)
    end
    return nothing
end

# Extract reasoning content for thinking models
function extract_reasoning_from_chunk(schema::AnthropicSchema, chunk::StreamChunk)
    isnothing(chunk.json) && return nothing

    chunk_type = get(chunk.json, :type, nothing)

    if chunk_type == "content_block_start" || chunk_type == "content_block_stop"
        content_block = get(chunk.json, :content_block, Dict())
        block_type = get(content_block, :type, nothing)

        if block_type == "thinking"
            return get(content_block, :thinking, nothing)
        end
    elseif chunk_type == "content_block_delta"
        delta = get(chunk.json, :delta, Dict())
        delta_type = get(delta, :type, nothing)

        if delta_type == "thinking_delta"
            return get(delta, :thinking, nothing)
        end
    end

    return nothing
end

# Default: no reasoning extraction for other schemas
extract_reasoning_from_chunk(schema::AbstractRequestSchema, chunk::AbstractStreamChunk) = nothing
# Default: no ttft_ms extraction
extract_ttft_ms(schema::AbstractRequestSchema, chunk::AbstractStreamChunk) = nothing

# Streamed tool-call argument deltas: Vector of (; index, id, name, args).
# Gemini/Ollama deliver whole calls, so they have none.
const NO_TOOL_DELTAS = NamedTuple{(:index, :id, :name, :args), Tuple{Int, Any, Any, String}}[]
extract_tool_deltas(::AbstractRequestSchema, chunk::AbstractStreamChunk) = NO_TOOL_DELTAS

# Some OpenAI-compatible hosts (OpenCode Go hungerg-free) repeat `"id":"","name":""` on every
# continuation chunk; empty means "not sent", never "rename to empty".
_set_field(x) = x isa AbstractString && isempty(x) ? nothing : x
_tool_delta(index, id, name, args) = (; index=Int(index), id=_set_field(id), name=_set_field(name), args=string(something(args, "")))

function extract_tool_deltas(::ChatCompletionSchema, chunk::AbstractStreamChunk)
    isnothing(chunk.json) && return NO_TOOL_DELTAS
    choices = get(chunk.json, :choices, [])
    isempty(choices) && return NO_TOOL_DELTAS
    tcs = get(get(choices[1], :delta, Dict()), :tool_calls, nothing)
    tcs isa AbstractVector || return NO_TOOL_DELTAS
    map(tcs) do tc
        fn = something(get(tc, :function, nothing), Dict())
        _tool_delta(get(tc, :index, 0), get(tc, :id, nothing), get(fn, :name, nothing), get(fn, :arguments, nothing))
    end
end

function extract_tool_deltas(::AnthropicSchema, chunk::AbstractStreamChunk)
    isnothing(chunk.json) && return NO_TOOL_DELTAS
    t = get(chunk.json, :type, nothing)
    idx = get(chunk.json, :index, 0)
    if t == "content_block_start"
        b = get(chunk.json, :content_block, Dict())
        get(b, :type, nothing) == "tool_use" && return [_tool_delta(idx, get(b, :id, nothing), get(b, :name, nothing), "")]
    elseif t == "content_block_delta"
        d = get(chunk.json, :delta, Dict())
        get(d, :type, nothing) == "input_json_delta" && return [_tool_delta(idx, nothing, nothing, get(d, :partial_json, ""))]
    end
    NO_TOOL_DELTAS
end

function extract_tool_deltas(::ResponseSchema, chunk::AbstractStreamChunk)
    isnothing(chunk.json) && return NO_TOOL_DELTAS
    t = get(chunk.json, :type, nothing)
    idx = get(chunk.json, :output_index, 0)
    if t == "response.output_item.added"
        item = get(chunk.json, :item, Dict())
        get(item, :type, nothing) == "function_call" &&
            return [_tool_delta(idx, get(item, :call_id, get(item, :id, nothing)), get(item, :name, nothing), "")]
    elseif t == "response.function_call_arguments.delta"
        return [_tool_delta(idx, nothing, nothing, get(chunk.json, :delta, ""))]
    end
    NO_TOOL_DELTAS
end

# Extract stop sequence - dispatch on schema
extract_stop_sequence_from_chunk(::AbstractRequestSchema, chunk::AbstractStreamChunk) = nothing

function extract_stop_sequence_from_chunk(::ChatCompletionSchema, chunk::AbstractStreamChunk)
    isnothing(chunk.json) && return nothing
    choices = get(chunk.json, :choices, [])
    !isempty(choices) ? get(choices[1], :finish_reason, nothing) : nothing
end

function extract_stop_sequence_from_chunk(::AnthropicSchema, chunk::AbstractStreamChunk)
    isnothing(chunk.json) && return nothing
    get(chunk.json, :stop_reason, nothing)
end

function extract_stop_sequence_from_chunk(::GeminiSchema, chunk::AbstractStreamChunk)
    isnothing(chunk.json) && return nothing
    candidates = get(chunk.json, :candidates, [])
    !isempty(candidates) ? get(candidates[1], :finishReason, nothing) : nothing
end

# Check if this is user metadata (prompt-only, no completion yet)
is_usr_meta(schema::AbstractRequestSchema, tokens::TokenCounts) = 
    tokens.prompt_tokens > 0 && (tokens.completion_tokens == 0 || isnothing(tokens.completion_tokens))

"""
Accumulate tokens according to schema-specific logic.

# Schema-specific behavior
- `AnthropicSchema`: Replaces values (Anthropic sends cumulative counts)
- Other schemas: Adds values (most providers send deltas)
"""
function acc_tokens(schema::AbstractRequestSchema, accumulator::TokenCounts, new_tokens::TokenCounts)
    # Default behavior: add tokens (delta-based counting)
    return accumulator + new_tokens
end

# Main callback implementation - compatible with existing pattern
function callback(cb::HttpStreamHooks, chunk::StreamChunk; kwargs...)
    # Early return if no json
    isnothing(chunk.json) && return nothing

    # Warn if schema is not configured
    if isnothing(cb.schema)
        @warn "HttpStreamHooks callback called without schema configuration" maxlog=1
        return nothing
    end

    # Handle message start via schema-specific is_start
    if isnothing(cb.run_info.inference_start) && is_start(cb.schema, chunk; kwargs...)
        cb.run_info.inference_start = time()
        msg = cb.on_start()
        isa(msg, AbstractString) && println(cb.out, msg)
    end

    # Extract ttft_ms if available
    if isnothing(cb.run_info.ttft_ms)
        cb.run_info.ttft_ms = extract_ttft_ms(cb.schema, chunk)
    end

    # Extract model info if needed
    if isnothing(cb.model)
        cb.model = extract_model_from_chunk(cb.schema, chunk)
    end
    record_chunk_provenance!(cb.provenance, chunk)

    # Handle content. Not elseif: a Mistral block-array delta can carry both.
    # include_thinking=false: reasoning was just routed above; Anthropic's extract_content
    # would otherwise return the same thinking_delta again as text (duplicated in chat).
    if (reasoning = extract_reasoning_from_chunk(cb.schema, chunk)) !== nothing
        formatted = cb.reasoning_formatter(reasoning)
        if !cb.in_reasoning_mode
            isa(formatted, AbstractString) && print(cb.out, "$(REASONING_COLOR)")
            cb.in_reasoning_mode = true
        end
        isa(formatted, AbstractString) && print(cb.out, formatted)
    end
    if (text = extract_content(cb.schema, chunk; kwargs..., include_thinking=false)) !== nothing
        formatted = cb.content_formatter(text)
        if cb.in_reasoning_mode
            isa(formatted, AbstractString) && print(cb.out, "$(RESET_COLOR)\n\n")
            cb.in_reasoning_mode = false
        end
        isa(formatted, AbstractString) && print(cb.out, formatted)
    end

    for d in extract_tool_deltas(cb.schema, chunk)
        cb.on_tool_delta(d.index, d.id, d.name, d.args)
    end

    # Store stop sequence if present
    if (stop_seq = extract_stop_sequence_from_chunk(cb.schema, chunk)) !== nothing
        cb.run_info.stop_sequence = stop_seq
        cb.on_stop_sequence(stop_seq)
    end

    # Capture provider-reported per-request USD cost when present (e.g. Straitly router)
    if (rc = extract_reported_cost(cb.schema, chunk.json)) !== nothing
        cb.reported_cost = rc
    end

    # Match the non-stream bill before either metadata hook. Never infer the
    # served tier from a response.created event or from the request itself.
    if cb.astra_fast && is_done(cb.schema, chunk; kwargs...) && cb.provider_endpoint !== nothing
        cb.provider_endpoint = astra_served_endpoint(cb.provider_endpoint, get(chunk.json, "response", nothing))
        cb.astra_fast = false
    end

    # Accumulate token metadata
    if (tokens = extract_tokens(cb.schema, chunk.json)) !== nothing
        cb.acc_tokens = acc_tokens(cb.schema, cb.acc_tokens, tokens)
        cb.run_info.last_message_time = time()

        # Trigger on_meta_usr once on first user metadata
        if !cb.usr_meta_triggered && is_usr_meta(cb.schema, cb.acc_tokens)
            cb.usr_meta_triggered = true
            cost = !isnothing(cb.provider_endpoint) ? something(resolve_cost(cb.provider_endpoint, cb.acc_tokens, cb.reported_cost), 0.0) : 0.0
            elapsed = get_total_elapsed(cb.run_info)
            msg = cb.on_meta_usr(cb.acc_tokens, cost, elapsed !== nothing ? elapsed : 0.0)
            isa(msg, AbstractString) && println(cb.out, msg)
        end
    end

    # Mark stream as done
    is_done(cb.schema, chunk; kwargs...) && (cb.is_done_flag = true)

    cb.is_done_flag && finalize_stream!(cb)

    return nothing
end

"""
    finalize_stream!(cb::HttpStreamHooks)

Idempotently fire `on_meta_ai` + `on_done` exactly once. Called both from the
per-chunk callback (when a done-marker is seen) and from `streamed_request!`
on EOF (for streams that end without an explicit done-marker).
"""
function finalize_stream!(cb::HttpStreamHooks)
    cb.ai_meta_triggered && return nothing
    cb.ai_meta_triggered = true
    cb.is_done_flag = true

    if cb.in_reasoning_mode
        print(cb.out, "$(RESET_COLOR)")
        cb.in_reasoning_mode = false
    end

    cost = !isnothing(cb.provider_endpoint) ? something(resolve_cost(cb.provider_endpoint, cb.acc_tokens, cb.reported_cost), 0.0) : 0.0
    elapsed = get_total_elapsed(cb.run_info)
    msg = cb.on_meta_ai(cb.acc_tokens, cost, elapsed !== nothing ? elapsed : 0.0)
    isa(msg, AbstractString) && println(cb.out, msg)

    msg = cb.on_done()
    isa(msg, AbstractString) && println(cb.out, msg)
    return nothing
end

# Add the missing streamed_request! method for HttpStreamHooks
function streamed_request!(cb::HttpStreamHooks, url, headers, input::String; kwargs...)
    verbose = get(kwargs, :verbose, false) || cb.verbose
    resp = _open_sse_stream(cb, url, headers, input; verbose, kwargs...)

    # Ensure on_meta_ai fires even if stream ended without a done-marker
    # (provider never sent [DONE] or a trailing usage chunk).
    finalize_stream!(cb)

    # Aesthetic newline for stdout
    cb.out == stdout && (println(); flush(stdout))

    # Build response body
    body = build_response_body(cb.schema, cb; verbose, cb.kwargs...)
    resp.body = JSON3.write(body)

    return resp
end