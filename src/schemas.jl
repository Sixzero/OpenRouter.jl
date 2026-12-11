"""
Abstract base type for all API schemas.
"""
abstract type AbstractSchema end

"""
Abstract base type for request schemas.
"""
abstract type AbstractRequestSchema <: AbstractSchema end

"""
Abstract base type for response schemas.
"""
abstract type AbstractResponseSchema <: AbstractSchema end

"""
Standard OpenAI-compatible chat completion request schema.
This is the default schema used by most providers.
"""
struct ChatCompletionSchema <: AbstractRequestSchema
    endpoint::String

    ChatCompletionSchema() = new("/chat/completions")
end

"""
ChatCompletion schema with Anthropic-style token semantics.
`prompt_tokens` is already non-cached (additive with cache_read).
"""
struct ChatCompletionAnthropicSchema <: AbstractRequestSchema
    inner::ChatCompletionSchema
    ChatCompletionAnthropicSchema() = new(ChatCompletionSchema())
end

# Forward all ChatCompletionSchema methods except extract_tokens
const _ccs = ChatCompletionSchema()
build_messages(::ChatCompletionAnthropicSchema, prompt, sys_msg) = build_messages(_ccs, prompt, sys_msg)
build_payload(::ChatCompletionAnthropicSchema, prompt, model_id::AbstractString, sys_msg, stream::Bool=false; kw...) = build_payload(_ccs, prompt, model_id, sys_msg, stream; kw...)
convert_tool(::ChatCompletionAnthropicSchema, tool::Tool) = convert_tool(_ccs, tool)
build_url(s::ChatCompletionAnthropicSchema, base_url::AbstractString, model_id::AbstractString, stream::Bool=false) = "$(base_url)$(s.inner.endpoint)"
extract_content(::ChatCompletionAnthropicSchema, result::Dict) = extract_content(_ccs, result)
extract_reasoning(::ChatCompletionAnthropicSchema, result::Dict) = extract_reasoning(_ccs, result)
extract_tool_calls(::ChatCompletionAnthropicSchema, result::Dict) = extract_tool_calls(_ccs, result)
extract_finish_reason(::ChatCompletionAnthropicSchema, result::Dict) = extract_finish_reason(_ccs, result)

"""
Build messages array for ChatCompletionSchema.
"""
function build_messages(::ChatCompletionSchema, prompt, sys_msg; model_id=nothing)
    msgs = normalize_messages(prompt, sys_msg; audio_model=model_id)
    return to_openai_messages(msgs)
end

"""
Build the request payload for ChatCompletionSchema.
"""
function build_payload(::ChatCompletionSchema, prompt, model_id::AbstractString, sys_msg, stream::Bool = false; cache=nothing, kwargs...)
    messages = build_messages(ChatCompletionSchema(), prompt, sys_msg; model_id)
    
    payload = Dict{String, Any}(
        "model" => model_id,
        "messages" => messages
    )
    
    # Add stream parameter only if true. Also opt into usage stats — many
    # OpenAI-compatible providers (e.g. Moonshot's kimi-k2.6) omit `usage`
    # in streaming unless `stream_options.include_usage` is explicitly set.
    if stream
        payload["stream"] = true
        payload["stream_options"] = Dict("include_usage" => true)
    end

    # Some Kimi models only accept top_p=0.95. Kimi K2.6 and SubQ Savant reject
    # temperature unless it is the implicit default (1). Case-insensitive and works
    # for both bare and provider-prefixed model IDs.
    model_lower = lowercase(model_id)
    fixed_top_p = occursin("kimi-k2.6", model_lower) || occursin("kimi-k3", model_lower)
    drop_temperature = occursin("kimi-k2.6", model_lower) || occursin("subq-savant", model_lower)

    # Add any additional kwargs (convert tools if present)
    for (k, v) in kwargs
        if k == :tools
            v === nothing && continue
            payload["tools"] = convert_tools(ChatCompletionSchema(), v)
        elseif drop_temperature && k == :temperature
            @warn "Dropping `temperature` for $model_id (provider only allows implicit default)." maxlog=1
            continue
        elseif fixed_top_p && k == :top_p && v != 0.95
            @warn "Clamping `top_p` to 0.95 for $model_id (only fixed value allowed)." maxlog=1
            payload["top_p"] = 0.95
        else
            payload[string(k)] = v
        end
    end
    
    return payload
end

# ============ Tool Conversion ============

"""
    convert_tools(schema, tools)

Convert tools to schema-specific format. Supports:
- `Tool` structs (converted per schema)
- `Vector{Tool}` (each converted)
- `Dict`/`Vector{Dict}` (passed through as-is for backward compat)
"""
convert_tools(::AbstractRequestSchema, tools::Nothing) = nothing
convert_tools(::AbstractRequestSchema, tools::Vector{<:Dict}) = tools  # passthrough
convert_tools(::AbstractRequestSchema, tools::Dict) = Any[tools]       # passthrough (single tool dict)
convert_tool_choice(::AbstractRequestSchema, tool_choice) = tool_choice

function convert_tools(schema::AbstractRequestSchema, tools::Vector{Tool})
    [convert_tool(schema, t) for t in tools]
end

convert_tools(schema::AbstractRequestSchema, tool::Tool) = [convert_tool(schema, tool)]

# OpenAI/ChatCompletion format: { type: "function", function: { name, description, parameters } }
function convert_tool(::ChatCompletionSchema, tool::Tool)
    Dict{String,Any}(
        "type" => "function",
        "function" => Dict{String,Any}(
            "name" => tool.name,
            "description" => tool.description,
            "parameters" => tool.parameters
        )
    )
end


"""
Build the URL for ChatCompletionSchema.
"""
function build_url(schema::ChatCompletionSchema, base_url::AbstractString, model_id::AbstractString, stream::Bool = false)
    return "$(base_url)$(schema.endpoint)"
end

"""
    split_content_blocks(content) -> (text, reasoning)

Normalize a ChatCompletion `content` field. Usually a string, but Mistral reasoning
models (e.g. mistral-large-4) send a block array, in full responses and stream deltas:
`[{type:"thinking", thinking:[{type:"text", text:"…"}]}, {type:"text", text:"…"}]`.
Returns `nothing` for a part that is absent.
"""
function split_content_blocks(content)
    content isa AbstractVector || return (content, nothing)
    text = nothing; reasoning = nothing
    for block in content
        type = get(block, "type", nothing)
        if type == "text"
            text = _concat(text, get(block, "text", ""))
        elseif type == "thinking"
            inner = get(block, "thinking", "")
            if inner isa AbstractString
                reasoning = _concat(reasoning, inner)
            else
                for b in inner; reasoning = _concat(reasoning, get(b, "text", "")); end
            end
        end
    end
    return (text, reasoning)
end
# Stream deltas carry a single block: hand its string through without an IOBuffer.
_concat(acc, s) = acc === nothing ? s : acc * s

"""
Extract response content for ChatCompletionSchema.
"""
function extract_content(::ChatCompletionSchema, result::Dict)
    if haskey(result, "choices") && length(result["choices"]) > 0
        choice = result["choices"][1]
        if haskey(choice, "message") && haskey(choice["message"], "content")
            return first(split_content_blocks(choice["message"]["content"]))
        end
    end
    error("Unexpected response format from API: $result")
end

"""
Standard OpenAI-compatible response schema.
"""
struct ChatCompletionResponseSchema <: AbstractResponseSchema end

"""
Extract full response for ChatCompletionResponseSchema.
"""
function extract_response(::ChatCompletionResponseSchema, result::Dict)
    return result
end

"""
Anthropic Claude-style request schema.
"""
struct AnthropicSchema <: AbstractRequestSchema
    endpoint::String
    # Vertex AI rawPredict: model goes in the URL, `anthropic_version` in the body.
    vertex::Bool

    AnthropicSchema() = new("/v1/messages", false)
    AnthropicSchema(endpoint::AbstractString, vertex::Bool) = new(endpoint, vertex)
end

"Claude on Vertex AI: `<base>/<model>:rawPredict` (`:streamRawPredict` when streaming)."
VertexAnthropicSchema() = AnthropicSchema("/{model}:rawPredict", true)

# OpenAI → Anthropic tool_choice translation
function convert_tool_choice(::AnthropicSchema, tool_choice::AbstractString)
    tool_choice == "required" && return Dict("type" => "any")
    tool_choice == "auto"     && return Dict("type" => "auto")
    tool_choice == "none"     && return Dict("type" => "none")
    return tool_choice
end

function convert_tool_choice(::AnthropicSchema, tool_choice::AbstractDict)
    get(tool_choice, "type", nothing) == "function" || return tool_choice
    name = get(get(tool_choice, "function", Dict()), "name", nothing)
    isnothing(name) && return tool_choice
    return Dict("type" => "tool", "name" => name)
end

# Anthropic format: { name, description, input_schema }
function convert_tool(::AnthropicSchema, tool::Tool)
    Dict{String,Any}(
        "name" => tool.name,
        "description" => tool.description,
        "input_schema" => tool.parameters
    )
end

"""
Build messages array for AnthropicSchema.

Returns a tuple: (messages, system_content)
"""
function build_messages(::AnthropicSchema, prompt, sys_msg; cache::Union{Nothing,Symbol}=nothing, model_id=nothing)
    normalized = normalize_messages(prompt, nothing)
    # Prefer explicit sys_msg kwarg; fall back to first SystemMessage embedded in prompt.
    system_content = sys_msg
    if system_content === nothing
        idx = findfirst(m -> m isa SystemMessage, normalized)
        idx === nothing || (system_content = normalized[idx].content)
    end
    return to_anthropic_messages(normalized; cache, model_id), system_content
end

"""
Build the request payload for AnthropicSchema.
"""
function build_payload(schema::AnthropicSchema, prompt, model_id::AbstractString, sys_msg,
                       stream::Bool = false; max_tokens::Int=4096,
                       cache::Union{Nothing,Symbol}=nothing,
                       kwargs...)
    messages, system_content = build_messages(schema, prompt, sys_msg; cache, model_id)
    
    payload = Dict{String, Any}(
        "model" => model_id,
        "max_tokens" => max_tokens,
        "messages" => messages
    )

    # Add top-level system prompt if present (optionally cached)
    if system_content !== nothing
        if cache !== nothing && (cache == :system || cache == :all || cache == :all_but_last)
            payload["system"] = Any[Dict("type" => "text",
                                         "text" => system_content,
                                         "cache_control" => Dict("type" => "ephemeral"))]
        else
            payload["system"] = system_content
        end
    end
    
    # Add stream parameter only if true
    stream && (payload["stream"] = true)

    # Claude Opus >= 4.7, Sonnet >= 5 and Fable deprecated `temperature` and `top_p` (API returns 400 if sent).
    # Also: when extended thinking is enabled (suffix like `(high)`, `(xhigh)`),
    # Anthropic requires `top_p` >= 0.95 or unset, and `temperature` must be default.
    # We drop them silently-with-warning so existing call sites keep working.
    # (major, minor) version tuples compare lexicographically, so `>= (4, 7)` just works.
    version(fam) = (m = match(Regex("claude-$fam-(\\d+)(?:[-.](\\d+))?", "i"), model_id)) === nothing ? nothing :
                   (parse(Int, m[1]), m[2] === nothing ? 0 : parse(Int, m[2]))
    opus_v, sonnet_v = version("opus"), version("sonnet")
    drop_sampling = (opus_v !== nothing && opus_v >= (4, 7)) ||
                    (sonnet_v !== nothing && sonnet_v >= (5, 0)) ||
                    occursin(r"claude-fable"i, model_id) ||
                    occursin(r"\([^()]+\)$", model_id)

    # Add any additional kwargs (convert tools if present)
    for (k, v) in kwargs
        v === nothing && continue
        if k == :tools
            payload["tools"] = convert_tools(schema, v)
        elseif k == :tool_choice
            payload["tool_choice"] = convert_tool_choice(schema, v)
        elseif (k == :top_p || k == :temperature) && drop_sampling
            @warn "Dropping `$k` for $model_id (deprecated for this model)." maxlog=1
            continue
        elseif k == :api_kwargs
            for (k2, v2) in pairs(v)
                v2 === nothing && continue
                if (k2 == :top_p || k2 == :temperature) && drop_sampling
                    @warn "Dropping `$k2` for $model_id (deprecated for this model)." maxlog=1
                    continue
                end
                payload[string(k2)] = v2
            end
        else
            payload[string(k)] = v
        end
    end
    
    # Vertex: model is in the URL; applied last so api kwargs can't undo it.
    if schema.vertex
        delete!(payload, "model")
        payload["anthropic_version"] = "vertex-2023-10-16"
    end
    return payload
end

"""
Build the URL for AnthropicSchema.
"""
function build_url(schema::AnthropicSchema, base_url::AbstractString, model_id::AbstractString, stream::Bool = false)
    schema.vertex || return "$(base_url)$(schema.endpoint)"
    endpoint = replace(schema.endpoint, "{model}" => model_id)
    stream && (endpoint = replace(endpoint, ":rawPredict" => ":streamRawPredict"))
    return "$(base_url)$(endpoint)"
end

"""
Extract response content for AnthropicSchema.
"""
function extract_content(::AnthropicSchema, result::Dict)
    if haskey(result, "content") && result["content"] isa AbstractVector
        # Find first text block (may be absent in empty or tool-only responses)
        for block in result["content"]
            if get(block, "type", nothing) == "text" && haskey(block, "text")
                return block["text"]
            end
        end
        return ""
    end
    error("Unexpected response format from Anthropic API: $result")
end

"""
Google Gemini-style request schema.
"""
struct GeminiSchema <: AbstractRequestSchema
    endpoint::String
    
    GeminiSchema() = new("/models/{model}:generateContent")
end

# Gemini format: tools = [{ functionDeclarations: [{ name, description, parameters }] }]
function convert_tool(::GeminiSchema, tool::Tool)
    Dict{String,Any}(
        "name" => tool.name,
        "description" => tool.description,
        "parameters" => tool.parameters
    )
end

function convert_tools(schema::GeminiSchema, tools::Vector{Tool})
    [Dict{String,Any}("functionDeclarations" => [convert_tool(schema, t) for t in tools])]
end

function convert_tools(schema::GeminiSchema, tool::Tool)
    [Dict{String,Any}("functionDeclarations" => [convert_tool(schema, tool)])]
end

"""
Build contents array for GeminiSchema.

Returns a tuple: (contents, system_instruction)
"""
function build_messages(::GeminiSchema, prompt, sys_msg; model_id=nothing)
    normalized = normalize_messages(prompt, sys_msg; audio_model=model_id)

    # Extract first SystemMessage content, if any
    system_instruction = nothing
    for m in normalized
        if m isa SystemMessage
            system_instruction = Dict("parts" => Any[Dict("text" => m.content)])
            break
        end
    end

    # Convert all messages; SystemMessages are ignored by to_gemini_contents
    contents = to_gemini_contents(normalized; model_id)
    return contents, system_instruction
end

"""
Build the request payload for GeminiSchema.
"""
function build_payload(::GeminiSchema, prompt, model_id::AbstractString, sys_msg, stream::Bool = false; cache=nothing, kwargs...)
    contents, system_instruction = build_messages(GeminiSchema(), prompt, sys_msg; model_id)
    
    payload = Dict{String, Any}(
        "contents" => contents
    )

    if system_instruction !== nothing
        payload["system_instruction"] = system_instruction
    end
    
    generation_config = Dict{String, Any}()
    user_thinking_config = Dict{String, Any}()

    for (k, v) in kwargs
        v === nothing && continue
        sk = string(k)
        if sk == "temperature"
            generation_config["temperature"] = v
        elseif sk == "top_p" || sk == "topP"
            generation_config["topP"] = v
        elseif sk == "top_k" || sk == "topK"
            generation_config["topK"] = v
        elseif sk in ("max_output_tokens", "maxOutputTokens", "max_tokens", "max_completion_tokens")
            generation_config["maxOutputTokens"] = v
        elseif sk == "presence_penalty" || sk == "presencePenalty"
            generation_config["presencePenalty"] = v
        elseif sk == "frequency_penalty" || sk == "frequencyPenalty"
            generation_config["frequencyPenalty"] = v
        elseif sk == "response_mime_type" || sk == "responseMimeType"
            generation_config["responseMimeType"] = v
        elseif sk == "response_schema" || sk == "responseSchema"
            generation_config["responseSchema"] = v
        elseif sk == "response_json_schema" || sk == "responseJsonSchema"
            generation_config["responseJsonSchema"] = v
        elseif sk == "stop_sequences" || sk == "stopSequences"
            generation_config["stopSequences"] = v
        elseif sk == "reasoning_effort"
            # From a `(level)` suffix (OpenAI-style providers serving Gemini, e.g. OpenCode Go).
            v in ("minimal", "low", "medium", "high", "xhigh") && (user_thinking_config["thinkingLevel"] = v)
        elseif sk == "thinkingConfig"
            if v === false || v === nothing
                user_thinking_config["__disabled__"] = true
            elseif v isa AbstractDict
                empty!(user_thinking_config)
                for (tk, tv) in v
                    user_thinking_config[string(tk)] = tv
                end
            else
                @warn "thinkingConfig must be an AbstractDict or false, got $(typeof(v)). Ignoring."
            end
        elseif sk in ["candidateCount", "seed", "responseLogprobs", "logprobs",
                      "enableEnhancedCivicAnswers", "speechConfig",
                      "imageConfig", "mediaResolution"]
            generation_config[sk] = v
        elseif sk == "tools"
            payload["tools"] = convert_tools(GeminiSchema(), v)
        elseif sk == "tool_choice"
            # Translate OpenAI-style tool_choice to Gemini's toolConfig
            if v == "none"
                payload["toolConfig"] = Dict("functionCallingConfig" => Dict("mode" => "NONE"))
            elseif v == "auto"
                # Gemini default is AUTO — omit
            elseif v == "required" || v == "any"
                payload["toolConfig"] = Dict("functionCallingConfig" => Dict("mode" => "ANY"))
            elseif v isa AbstractDict && haskey(v, "function")   # {"type":"function","function":{"name":…}}
                payload["toolConfig"] = Dict("functionCallingConfig" => Dict("mode" => "ANY", "allowedFunctionNames" => [v["function"]["name"]]))
            else
                throw(ArgumentError("unsupported tool_choice for Gemini: $(repr(v))"))
            end
        elseif sk == "stream"
            # Gemini controls streaming via URL, not payload — skip
        else
            payload[sk] = v
        end
    end
    
    # Include thoughts unless explicitly disabled (thinkingConfig=false or nothing)
    if !get(user_thinking_config, "__disabled__", false)
        thinking_config = Dict{String, Any}("include_thoughts" => true)
        for (k, v) in user_thinking_config
            thinking_config[k] = v
        end
        generation_config["thinkingConfig"] = thinking_config
    end
    
    payload["generationConfig"] = generation_config
    
    return payload
end

"""
Build the URL for GeminiSchema (handles model parameter substitution and streaming).
"""
function build_url(schema::GeminiSchema, base_url::AbstractString, model_id::AbstractString, stream::Bool = false)
    endpoint = replace(schema.endpoint, "{model}" => model_id)
    if stream
        endpoint = replace(endpoint, "generateContent" => "streamGenerateContent") * "?alt=sse"
    end
    return "$(base_url)$(endpoint)"
end

"""
Extract response content for GeminiSchema.
"""
function extract_content(::GeminiSchema, result::Dict)
    if haskey(result, "candidates") && length(result["candidates"]) > 0
        candidate = result["candidates"][1]
        if haskey(candidate, "content") && haskey(candidate["content"], "parts")
            # All non-reasoning text, joined like the streaming path does
            texts = [p["text"] for p in candidate["content"]["parts"] if !get(p, "thought", false) && haskey(p, "text")]
            isempty(texts) || return join(texts)
        end
    end
    return nothing
end

"""
Extract reasoning content from API response based on schema.
Returns nothing if schema doesn't support reasoning or no reasoning found.
"""
function extract_reasoning(::ChatCompletionSchema, result::Dict)
    # DeepSeek uses reasoning_content in OpenAI-compatible format
    if haskey(result, "choices") && length(result["choices"]) > 0
        msg = result["choices"][1]["message"]
        r = get(msg, "reasoning_content", nothing)
        return r !== nothing ? r : last(split_content_blocks(get(msg, "content", nothing)))
    end
    return nothing
end

"""
Extract generated images from a ChatCompletion response (`choices[1].message.images`,
OpenRouter / CLIProxyAPI format: `[{type:"image_url", image_url:{url:"data:..."}}]`).
Returns Vector{String} of data URLs or nothing if no images.
"""
function extract_images(::ChatCompletionSchema, result::Dict)
    choices = get(result, "choices", nothing)
    (choices isa AbstractVector && !isempty(choices)) || return nothing
    msg = get(choices[1], "message", nothing)
    msg isa AbstractDict || return nothing
    images = String[]
    raw = get(msg, "images", nothing)
    raw isa AbstractVector || return nothing
    for img in raw
        img isa AbstractDict || continue
        iu = get(img, "image_url", nothing)
        url = iu isa AbstractDict ? get(iu, "url", nothing) : iu
        # Inline data URLs only: consumers decode them as base64 (remote URLs unsupported).
        url isa AbstractString && startswith(url, "data:") && push!(images, url)
    end
    return isempty(images) ? nothing : images
end
extract_images(::ChatCompletionAnthropicSchema, result::Dict) = extract_images(_ccs, result)

"""
Extract tool calls from API response based on schema.
Returns nothing if no tool calls found.
"""
function extract_tool_calls(::ChatCompletionSchema, result::Dict)
    if haskey(result, "choices") && length(result["choices"]) > 0
        msg = result["choices"][1]["message"]
        tc = get(msg, "tool_calls", nothing)
        return tc === nothing ? nothing : Vector{Dict{String,Any}}(tc)
    end
    return nothing
end

function extract_tool_calls(::AnthropicSchema, result::Dict)
    if haskey(result, "content")
        tool_calls = Dict{String,Any}[]
        for block in result["content"]
            if get(block, "type", nothing) == "tool_use"
                push!(tool_calls, Dict{String,Any}(
                    "id" => block["id"],
                    "type" => "function",
                    "function" => Dict("name" => block["name"], "arguments" => JSON3.write(block["input"]))
                ))
            end
        end
        return isempty(tool_calls) ? nothing : tool_calls
    end
    return nothing
end

function extract_tool_calls(::GeminiSchema, result::Dict)
    if haskey(result, "candidates") && length(result["candidates"]) > 0
        candidate = result["candidates"][1]
        if haskey(candidate, "content") && haskey(candidate["content"], "parts")
            tool_calls = Dict{String,Any}[]
            for part in candidate["content"]["parts"]
                fc = get(part, "functionCall", nothing)
                if !isnothing(fc)
                    tc = Dict{String,Any}(
                        "id" => get(fc, "id", "gemini_$(length(tool_calls))"),
                        "type" => "function",
                        "function" => Dict("name" => fc["name"], "arguments" => JSON3.write(get(fc, "args", Dict())))  # args omitted for zero-arg tools
                    )
                    # Preserve thoughtSignature for Gemini 3.1+ tool roundtrips
                    ts = get(part, "thoughtSignature", nothing)
                    !isnothing(ts) && (tc["thoughtSignature"] = ts)
                    push!(tool_calls, tc)
                end
            end
            return isempty(tool_calls) ? nothing : tool_calls
        end
    end
    return nothing
end

"""
Replayable reasoning state of a response (see `AIMessage.reasoning_items`); `nothing` when
the schema has none or the provider sent no signed/encrypted reasoning.
"""
extract_reasoning_items(::AbstractRequestSchema, result::Dict) = nothing

# Every `thoughtSignature` in the model turn, in part order. The functionCall ones are also on
# the tool_calls (replayed from there); listing them here makes `reasoning_model` bind them.
function extract_reasoning_items(::GeminiSchema, result::Dict)
    cands = get(result, "candidates", nothing)
    (cands isa AbstractVector && !isempty(cands)) || return nothing
    parts = get(get(cands[1], "content", Dict()), "parts", nothing)
    parts isa AbstractVector || return nothing
    items = Any[]
    for p in parts
        sig = get(p, "thoughtSignature", nothing)
        (sig isa AbstractString && !isempty(sig)) || continue
        # Only call/text signatures are replayable; model-generated media isn't sent back.
        (haskey(p, "functionCall") || haskey(p, "text")) || continue
        push!(items, Dict{String,Any}("type" => "thought_signature", "signature" => sig,
                                      "part" => haskey(p, "functionCall") ? "functionCall" : "text"))
    end
    isempty(items) ? nothing : items
end

# Signed `thinking` and `redacted_thinking` blocks, in order. Unsigned thinking can't be replayed.
function extract_reasoning_items(::AnthropicSchema, result::Dict)
    blocks = get(result, "content", nothing)
    blocks isa AbstractVector || return nothing
    items = Any[]
    for b in blocks
        t = get(b, "type", nothing)
        if t == "thinking" && !isempty(something(get(b, "signature", nothing), ""))
            push!(items, Dict{String,Any}("type" => "thinking", "thinking" => something(get(b, "thinking", nothing), ""), "signature" => b["signature"]))
        elseif t == "redacted_thinking" && get(b, "data", nothing) isa AbstractString
            push!(items, Dict{String,Any}("type" => "redacted_thinking", "data" => b["data"]))
        end
    end
    isempty(items) ? nothing : items
end

function extract_reasoning(::AnthropicSchema, result::Dict)
    if haskey(result, "content") && length(result["content"]) > 0
        for content_block in result["content"]
            if get(content_block, "type", nothing) == "thinking"
                return get(content_block, "thinking", nothing)
            end
        end
    end
    return nothing
end

"""
Extract generated images from Gemini API response.
Returns Vector{String} of base64 data URLs or nothing if no images.
"""
function extract_images(::GeminiSchema, result::Dict)
    if haskey(result, "candidates") && length(result["candidates"]) > 0
        candidate = result["candidates"][1]
        if haskey(candidate, "content") && haskey(candidate["content"], "parts")
            images = String[]
            for part in candidate["content"]["parts"]
                if haskey(part, "inlineData") || haskey(part, "inline_data")
                    inline_data = get(part, "inlineData", get(part, "inline_data", nothing))
                    if inline_data !== nothing
                        mime_type = get(inline_data, "mimeType", get(inline_data, "mime_type", "image/png"))
                        data = get(inline_data, "data", "")
                        push!(images, "data:$mime_type;base64,$data")
                    end
                end
            end
            return isempty(images) ? nothing : images
        end
    end
    return nothing
end

function extract_reasoning(::GeminiSchema, result::Dict)
    if haskey(result, "candidates") && length(result["candidates"]) > 0
        candidate = result["candidates"][1]
        if haskey(candidate, "content") && haskey(candidate["content"], "parts")
            parts = candidate["content"]["parts"]
            reasoning_parts = String[]
            for part in parts
                if get(part, "thought", false) && haskey(part, "text")
                    push!(reasoning_parts, part["text"])
                end
            end
            return isempty(reasoning_parts) ? nothing : join(reasoning_parts)
        end
    end
    return nothing
end

"""
Extract finish reason from API response based on schema.
"""
function extract_finish_reason(::ChatCompletionSchema, result::Dict)
    if haskey(result, "choices") && length(result["choices"]) > 0
        choice = result["choices"][1]
        return get(choice, "finish_reason", nothing)
    end
    return nothing
end

function extract_finish_reason(::AnthropicSchema, result::Dict)
    return get(result, "stop_reason", nothing)
end

function extract_finish_reason(::GeminiSchema, result::Dict)
    if haskey(result, "candidates") && length(result["candidates"]) > 0
        candidate = result["candidates"][1]
        return get(candidate, "finishReason", nothing)
    end
    return nothing
end

"""
    extract_reported_cost(schema, result) -> Union{Nothing, Float64}

Extract per-request USD cost reported directly in `usage.cost` (e.g. Straitly router),
or `nothing` when absent, negative, or non-finite.
"""
extract_reported_cost(::AbstractRequestSchema, result) = nothing
function extract_reported_cost(::ChatCompletionSchema, result::Union{Dict, JSON3.Object})
    usage = get(result, "usage", nothing)
    usage === nothing && return nothing
    raw = get(usage, "cost", nothing)
    raw isa Number || return nothing
    c = Float64(raw)
    return isfinite(c) && c >= 0.0 ? c : nothing
end

"""
Extract token usage information from API response based on schema.
Returns TokenCounts struct with standardized field names.
"""
function extract_tokens(::ChatCompletionSchema, result::Union{Dict, JSON3.Object})
    usage = get(result, "usage", nothing)
    usage === nothing && return nothing
    
    completion_tokens = get(usage, "completion_tokens", 0)
    
    # Check for explicit cache fields (DeepSeek style)
    cache_hit = get(usage, "prompt_cache_hit_tokens", nothing)
    cache_miss = get(usage, "prompt_cache_miss_tokens", nothing)
    
    input_cache_write = 0
    if cache_hit !== nothing && cache_miss !== nothing
        # DeepSeek provides explicit breakdown - use directly
        prompt_tokens = cache_miss      # non-cached input (cache misses)
        input_cache_read = cache_hit    # cached input (cache hits)
    else
        # Fallback: OpenAI style - API prompt_tokens is total, subtract cached
        api_prompt_tokens = get(usage, "prompt_tokens", 0)
        input_cache_read = input_cache_write = 0
        prompt_details = get(usage, "prompt_tokens_details", nothing)
        if prompt_details !== nothing
            input_cache_read = something(get(prompt_details, "cached_tokens", 0), 0)
            input_cache_write = something(get(prompt_details, "cache_write_tokens", 0), 0)  # OpenRouter (Claude)
        end
        prompt_tokens = max(api_prompt_tokens - input_cache_read - input_cache_write, 0)  # uncached only
    end
    
    # Extract reasoning tokens from completion_tokens_details (xAI, OpenAI style)
    internal_reasoning = 0
    completion_details = get(usage, "completion_tokens_details", nothing)
    if completion_details !== nothing
        internal_reasoning = get(completion_details, "reasoning_tokens", 0)
    end
    
    # OpenAI: reasoning_tokens ⊂ completion_tokens. xAI chat completions: EXCLUSIVE
    # (completion=1, reasoning=442, total=prompt+1+442; billed as both). Detect via
    # reported total and fold in, so internal_reasoning is a subset everywhere.
    total_input = prompt_tokens + input_cache_read + input_cache_write
    reported_total = get(usage, "total_tokens", nothing)
    if internal_reasoning > 0 && reported_total == total_input + completion_tokens + internal_reasoning
        completion_tokens += internal_reasoning
    end
    calculated_total = total_input + completion_tokens
    
    # Validate against reported total
    if reported_total !== nothing && reported_total != calculated_total
        @warn "Token count mismatch" reported_total calculated_total prompt_tokens input_cache_read completion_tokens internal_reasoning
    end
    
    return TokenCounts(
        prompt_tokens = prompt_tokens,       # cache misses
        completion_tokens = completion_tokens,
        total_tokens = calculated_total,
        input_cache_read = input_cache_read, # cache hits
        input_cache_write = input_cache_write,
        internal_reasoning = internal_reasoning
    )
end

function extract_tokens(::ChatCompletionAnthropicSchema, result::Union{Dict, JSON3.Object})
    usage = get(result, "usage", nothing)
    usage === nothing && return nothing

    # proxy returns OpenAI-style: prompt_tokens = total input (inclusive of cached)
    api_prompt_tokens = get(usage, "prompt_tokens", 0)
    completion_tokens = get(usage, "completion_tokens", 0)

    input_cache_read = 0
    prompt_details = get(usage, "prompt_tokens_details", nothing)
    if prompt_details !== nothing
        input_cache_read = get(prompt_details, "cached_tokens", 0)
    end
    prompt_tokens = api_prompt_tokens - input_cache_read  # cache misses only

    total_tokens = prompt_tokens + input_cache_read + completion_tokens

    return TokenCounts(
        prompt_tokens = prompt_tokens,
        completion_tokens = completion_tokens,
        total_tokens = total_tokens,
        input_cache_read = input_cache_read
    )
end

function extract_tokens(schema::AnthropicSchema, response::Union{Dict, JSON3.Object})
    # Try top-level usage first (message_delta chunks)
    usage = get(response, "usage", nothing)
    
    # If not found, check nested message.usage (message_start chunks)
    if isnothing(usage)
        message = get(response, "message", nothing)
        if !isnothing(message)
            usage = get(message, :"usage", nothing)
        end
    end
    
    isnothing(usage) && return nothing
    
    api_input_tokens = get(usage, "input_tokens", 0)
    output_tokens = get(usage, "output_tokens", 0)
    
    # Extract cache-related tokens
    cache_write_tokens = get(usage, "cache_creation_input_tokens", 0)
    cache_read_tokens = get(usage, "cache_read_input_tokens", 0)

    # Thinking tokens: `output_tokens_details.thinking_tokens`, a subset of output_tokens
    # (already billed inside completion_tokens; informational, like reasoning_tokens on OpenAI).
    output_details = get(usage, "output_tokens_details", nothing)
    thinking_tokens = output_details === nothing ? 0 : get(output_details, "thinking_tokens", 0)
    
    # For Anthropic: input_tokens = tokens AFTER cache breakpoint (already non-cached)
    # Total input = input_tokens + cache_read + cache_write
    total_input = api_input_tokens + cache_read_tokens + cache_write_tokens
    
    return TokenCounts(
        prompt_tokens = api_input_tokens,        # non-cached input (after breakpoint)
        completion_tokens = output_tokens,
        total_tokens = total_input + output_tokens,
        input_cache_write = cache_write_tokens,
        input_cache_read = cache_read_tokens,    # cache hits
        internal_reasoning = thinking_tokens
    )
end

function extract_tokens(::GeminiSchema, result::Union{Dict, JSON3.Object})
    usage = get(result, "usageMetadata", nothing)
    usage === nothing && return nothing
    
    api_prompt_tokens = get(usage, "promptTokenCount", 0)  # total input incl. cached
    input_cache_read = get(usage, "cachedContentTokenCount", 0)
    prompt_tokens = api_prompt_tokens - input_cache_read     # cache misses only
    
    # Gemini reports thoughts separately from candidates (total = prompt + candidates + thoughts).
    # Fold them into completion_tokens so internal_reasoning is a subset everywhere (OpenAI/Anthropic semantics).
    internal_reasoning = get(usage, "thoughtsTokenCount", 0)
    completion_tokens = get(usage, "candidatesTokenCount", 0) + internal_reasoning
    total_tokens = get(usage, "totalTokenCount", api_prompt_tokens + completion_tokens)
    
    return TokenCounts(
        prompt_tokens = prompt_tokens,
        completion_tokens = completion_tokens,
        total_tokens = total_tokens,
        input_cache_read = input_cache_read,
        internal_reasoning = internal_reasoning
    )
end