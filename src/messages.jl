abstract type AbstractMessage end

struct UserMessage <: AbstractMessage
    content::AbstractString
    name::Union{Nothing, String}
    image_data::Union{Nothing, Vector{String}}  # base64 or data URLs
    document_data::Union{Nothing, Vector{String}}  # data URLs: data:application/pdf;base64,...
    extras::Union{Nothing, Dict{Symbol, Any}}
    function UserMessage(; content::AbstractString="", name=nothing, image_data=nothing, document_data=nothing, extras=nothing)
        has_content = !isempty(content)
        has_image = image_data !== nothing && !isempty(image_data)
        has_document = document_data !== nothing && !isempty(document_data)
        @assert has_content || has_image || has_document "UserMessage must have non-empty content, image_data, or document_data"
        new(content, name, image_data, document_data, extras)
    end
end

Base.@kwdef struct AIMessage <: AbstractMessage
    content::AbstractString
    name::Union{Nothing, String} = nothing
    image_data::Union{Nothing, Vector{String}} = nothing
    finish_reason::Union{Nothing, String} = nothing
    tokens::Union{Nothing, TokenCounts} = nothing
    elapsed::Float64 = -1.0
    cost::Union{Nothing, Float64} = nothing
    reasoning::Union{Nothing, String} = nothing  # Store reasoning/thinking content
    tool_calls::Union{Nothing, Vector{Dict{String, Any}}} = nothing  # Store tool calls
    extras::Union{Nothing, Dict{Symbol, Any}} = nothing
    # Opaque provider reasoning state, replayed verbatim so the model keeps its own chain of
    # thought across turns instead of re-deriving it: Anthropic `thinking` (+signature) /
    # `redacted_thinking` blocks, Responses API `reasoning` items (`encrypted_content`).
    # Bound to `reasoning_model` (the wire model id that produced them): other models reject
    # or can't read them, so they only get the readable `reasoning` text, if anything.
    reasoning_items::Union{Nothing, Vector{Any}} = nothing
    reasoning_model::Union{Nothing, String} = nothing
end

"The signature Gemini put on a non-functionCall part (see `extract_reasoning_items(::GeminiSchema, …)`)."
function _gemini_text_signature(items)
    items === nothing && return nothing
    i = findlast(x -> get(x, "type", "") == "thought_signature" && get(x, "part", "") == "text", items)
    i === nothing ? nothing : items[i]["signature"]
end

"Model id without a trailing thinking-level suffix: `claude-opus-4-6(xhigh)` → `claude-opus-4-6`."
reasoning_model_key(id::AbstractString) = replace(String(id), r"\([^()]*\)$" => "")

"`m`'s provider reasoning items if they may be replayed to `model_id` (the model that produced them), else `nothing`."
function replay_reasoning_items(m::AIMessage, model_id)
    items, src = m.reasoning_items, m.reasoning_model
    (items === nothing || isempty(items) || src === nothing || model_id === nothing) && return nothing
    reasoning_model_key(src) == reasoning_model_key(model_id) ? items : nothing
end

Base.@kwdef struct SystemMessage <: AbstractMessage
    content::AbstractString
    name::Union{Nothing, String} = nothing
    extras::Union{Nothing, Dict{Symbol, Any}} = nothing
end

Base.@kwdef struct ToolMessage <: AbstractMessage
    content::AbstractString
    tool_call_id::String
    name::Union{Nothing, String} = nothing
    image_data::Union{Nothing, Vector{String}} = nothing  # base64 or data URLs
    document_data::Union{Nothing, Vector{String}} = nothing  # data URLs: data:application/pdf;base64,...
    audio_data::Union{Nothing, Vector{String}} = nothing  # inline WAV/MP3 data URLs
    extras::Union{Nothing, Dict{Symbol, Any}} = nothing
end

"""Parse the arguments from a tool_call dict, handling both JSON string and already-parsed Dict."""
function get_arguments(tool_call::AbstractDict)::Dict{String,Any}
    raw = tool_call["function"]["arguments"]
    raw isa AbstractString ? JSON3.read(raw, Dict{String,Any}) : Dict{String,Any}(raw)  # the standard is Stinrg... so this is fairly too safe and should be removed later IMO
end

"""Create a ToolMessage from a tool_call dict and string result."""
ToolMessage(tool_call::Dict, content::AbstractString; image_data=nothing, document_data=nothing, audio_data=nothing, extras=nothing) = ToolMessage(
    content = content,
    tool_call_id = tool_call["id"],
    name = get(tool_call["function"], "name", nothing),
    image_data = image_data,
    document_data = document_data,
    audio_data = audio_data,
    extras = extras
)

"""Create a ToolMessage by running `fn(args::Dict{String,Any})` with the tool_call's parsed arguments."""
ToolMessage(tool_call::Dict, fn::Function; image_data=nothing) = ToolMessage(tool_call, string(fn(get_arguments(tool_call))); image_data)

# Verified by a live request on our own route. These win over the catalog, which
# describes OpenRouter's route and can lag: a host's snapshot listed 6.3 without audio.
const AUDIO_INPUT_MODELS = Set(["openai/gpt-6.3-astra"])

# Accept provider slugs and the bare ids used after provider-specific rewriting.
# Consult only the local catalog: constructing prompts must never fetch metadata.
function supports_audio_input(model::AbstractString)
    slug = resolve_model_alias(replace(model, r"\([^()]*\)$" => ""))
    id = replace(slug, r"^[^/:]+:" => "")
    if !occursin('/', id)
        startswith(id, "gemini-") && (id = "google/$id")
        startswith(id, "gpt-") && (id = "openai/$id")
    end
    id = astra_base_id(id)
    id in AUDIO_INPUT_MODELS && return true
    cached = get(get_global_cache().models, id, nothing)
    arch = cached === nothing ? nothing : cached.model.architecture
    arch !== nothing && arch.input_modalities !== nothing && "audio" in arch.input_modalities
end

# Recheck on every request: history can be replayed against a different model.
function filter_tool_audio!(msgs, model)
    for (i, m) in enumerate(msgs)
        m isa ToolMessage && !isempty(something(m.audio_data, ())) || continue
        model !== nothing && supports_audio_input(model) && break
        msgs[i] = ToolMessage(content=string(m.content, "\n[Audio omitted: this model does not support audio input.]"),
            tool_call_id=m.tool_call_id, name=m.name, image_data=m.image_data, document_data=m.document_data, extras=m.extras)
    end
    msgs
end

"""
Normalize `prompt` + `sys_msg` into a flat vector of AbstractMessage.

Accepted `prompt` forms:
- String                => one UserMessage
- AbstractMessage       => wrapped in a vector
- Vector of items       => each element may be
    - AbstractMessage
    - String            => treated as UserMessage
    - anything else     => treated as UserMessage with that content
"""
function normalize_messages(prompt, sys_msg; audio_model=nothing)
    msgs = AbstractMessage[]
    
    if sys_msg !== nothing
        push!(msgs, SystemMessage(content=sys_msg))
    end

    if isa(prompt, AbstractString)
        push!(msgs, UserMessage(content=prompt))
    elseif prompt isa AbstractMessage
        push!(msgs, prompt)
    elseif isa(prompt, AbstractVector)
        for m in prompt
            if m isa AbstractMessage
                push!(msgs, m)
            elseif isa(m, AbstractString)
                push!(msgs, UserMessage(content=m))
            else
                push!(msgs, UserMessage(content=m))
            end
        end
    else
        push!(msgs, UserMessage(content=prompt))
    end

    filter_tool_audio!(msgs, audio_model)

    # Warn on consecutive same-type messages (ToolMessages are expected consecutive for parallel tool calls)
    for i in 2:length(msgs)
        if typeof(msgs[i]) === typeof(msgs[i - 1]) && !(msgs[i] isa ToolMessage)
            @warn "Consecutive messages of the same type detected" index=i type=typeof(msgs[i])
        end
    end

    return msgs
end

# Helper to extract image attributes from data URL
const LLM_SUPPORTED_IMAGE_MIMES = Set(["image/jpeg", "image/png", "image/gif", "image/webp"])
# Cap on base64 string length (~3.75MB decoded); stays safely under Anthropic's 5MB decoded-image limit.
const LLM_MAX_IMAGE_BASE64_BYTES = 5_242_880

"""Extract and validate image from data URL. Returns (media_type, base64_data) or nothing if invalid/unsupported.
Lightweight: only decodes first 12 bytes for magic-byte validation."""
function extract_image_attributes(img::AbstractString)::Union{Tuple{String,String}, Nothing}
    if startswith(img, "data:")
        parts = split(img, ",", limit=2)
        if length(parts) == 2
            media_match = match(r"data:([^;]+)", parts[1])
            media_type = media_match !== nothing ? media_match.captures[1] : "image/jpeg"
            data = parts[2]
        else
            @warn "Invalid image: malformed data URL"
            return nothing
        end
    else
        media_type, data = "image/jpeg", img
    end
    media_type ∉ LLM_SUPPORTED_IMAGE_MIMES && (@warn "Invalid image: unsupported type" media_type; return nothing)
    length(data) < 8 && (@warn "Invalid image: base64 data too short" media_type size=length(data); return nothing)
    length(data) > LLM_MAX_IMAGE_BASE64_BYTES && (@warn "Invalid image: exceeds 5MB base64 limit" media_type size=length(data); return nothing)
    raw = try; base64decode(data[1:min(16, length(data))]) catch; UInt8[] end
    length(raw) >= 3 && raw[1] == 0xFF && raw[2] == 0xD8 && raw[3] == 0xFF && return (media_type, data)  # JPEG
    length(raw) >= 4 && raw[1] == 0x89 && raw[2] == 0x50 && raw[3] == 0x4E && raw[4] == 0x47 && return (media_type, data)  # PNG
    length(raw) >= 3 && raw[1] == 0x47 && raw[2] == 0x49 && raw[3] == 0x46 && return (media_type, data)  # GIF
    length(raw) >= 12 && raw[1] == 0x52 && raw[9] == 0x57 && raw[10] == 0x45 && raw[11] == 0x42 && raw[12] == 0x50 && return (media_type, data)  # WEBP
    @warn "Invalid image: bad magic bytes" media_type size=length(data)
    return nothing
end

const INVALID_IMAGE_NOTICE = "[Invalid image removed: corrupt or unsupported format]"

# Anthropic native PDF documents: 32MB decoded / 100 pages per request.
# Base64 chars for 32MB decoded: 32_000_000 / 3 * 4 ≈ 42.7M.
const LLM_MAX_DOCUMENT_BASE64_CHARS = 42_000_000

"""Extract and validate a PDF from a `data:application/pdf;base64,...` URL.
Returns (media_type, base64_data) or nothing if invalid/unsupported.
Validates base64 alphabet/padding over the whole payload, decodes only the first
bytes for %PDF- magic-byte validation."""
function extract_document_attributes(doc::AbstractString)::Union{Tuple{String,String}, Nothing}
    startswith(doc, "data:") || (@warn "Invalid document: not a data URL"; return nothing)
    parts = split(doc, ",", limit=2)
    length(parts) == 2 || (@warn "Invalid document: malformed data URL"; return nothing)
    meta = parts[1]
    media_match = match(r"data:([^;]+)", meta)
    media_type = media_match !== nothing ? lowercase(media_match.captures[1]) : ""
    data = parts[2]
    media_type != "application/pdf" && (@warn "Invalid document: unsupported type" media_type; return nothing)
    occursin(";base64", meta) || (@warn "Invalid document: not base64-encoded"; return nothing)
    length(data) < 8 && (@warn "Invalid document: base64 data too short" size=length(data); return nothing)
    length(data) > LLM_MAX_DOCUMENT_BASE64_CHARS && (@warn "Invalid document: exceeds 32MB decoded limit" size=length(data); return nothing)
    (length(data) % 4 == 0 && occursin(r"^[A-Za-z0-9+/]+={0,2}$", data)) ||
        (@warn "Invalid document: malformed base64 payload" size=length(data); return nothing)
    raw = try; base64decode(data[1:8]) catch; UInt8[] end
    # %PDF- = 25 50 44 46 2D
    length(raw) >= 5 && raw[1] == 0x25 && raw[2] == 0x50 && raw[3] == 0x44 && raw[4] == 0x46 && raw[5] == 0x2D && return (media_type, data)
    @warn "Invalid document: bad magic bytes (not a PDF)" size=length(data)
    return nothing
end

function audio_parts(url::String)
    parts = split(url, ','; limit=2)
    length(parts) == 2 || throw(ArgumentError("Malformed audio data URL"))
    header, data = parts
    header == "data:audio/wav;base64" && return ("audio/wav", data)
    header == "data:audio/mpeg;base64" && return ("audio/mpeg", data)
    throw(ArgumentError("Expected an inline WAV or MP3 data URL"))
end

const INVALID_DOCUMENT_NOTICE = "[Invalid document removed: corrupt or unsupported format]"

# === Converters for specific providers ===

# OpenAI-style chat: Dict("role"=>"user/assistant/system","content"=>...)
function to_openai_messages(msgs::Vector{AbstractMessage})
    out = Any[]
    pending_images = Any[]  # collect images/documents from consecutive ToolMessages
    for (i, m) in enumerate(msgs)
        # Handle ToolMessage separately (different structure)
        if m isa ToolMessage
            push!(out, Dict("role" => "tool", "tool_call_id" => m.tool_call_id, "content" => m.content))
            # OpenAI doesn't support images/files in tool results; defer to after all consecutive tool messages
            if m.image_data !== nothing && !isempty(m.image_data)
                for img in m.image_data
                    if isnothing(extract_image_attributes(img))
                        push!(pending_images, Dict("type" => "text", "text" => INVALID_IMAGE_NOTICE))
                    else
                        push!(pending_images, Dict("type" => "image_url", "image_url" => Dict("url" => img)))
                    end
                end
            end
            if m.document_data !== nothing && !isempty(m.document_data)
                for doc in m.document_data
                    if isnothing(extract_document_attributes(doc))
                        push!(pending_images, Dict("type" => "text", "text" => INVALID_DOCUMENT_NOTICE))
                    else
                        push!(pending_images, Dict("type" => "file", "file" => Dict("filename" => "document.pdf", "file_data" => doc)))
                    end
                end
            end
            for url in something(m.audio_data, ())
                mime, data = audio_parts(url)
                push!(pending_images, Dict("type" => "input_audio", "input_audio" =>
                    Dict("format" => mime == "audio/wav" ? "wav" : "mp3", "data" => data)))
            end
            # Flush pending images/documents when next message is not a ToolMessage
            next = i < length(msgs) ? msgs[i + 1] : nothing
            if !(next isa ToolMessage) && !isempty(pending_images)
                push!(out, Dict("role" => "user", "content" => pending_images))
                pending_images = Any[]
            end
            continue
        end
        
        role = m isa UserMessage ? "user" :
               m isa AIMessage   ? "assistant" :
               m isa SystemMessage ? "system" :
               error("Unknown message type $(typeof(m)) for OpenAI schema")

        # Initialize message dict
        msg_dict = Dict{String, Any}("role" => role)
        
        # Handle images/documents for UserMessage
        _has_img = m isa UserMessage && m.image_data !== nothing && !isempty(m.image_data)
        _has_doc = m isa UserMessage && m.document_data !== nothing && !isempty(m.document_data)
        if _has_img || _has_doc
            content = Any[]
            !isempty(m.content) && push!(content, Dict("type" => "text", "text" => m.content))
            if _has_img
                for img in m.image_data
                    if isnothing(extract_image_attributes(img))
                        push!(content, Dict("type" => "text", "text" => INVALID_IMAGE_NOTICE))
                    else
                        push!(content, Dict("type" => "image_url", "image_url" => Dict("url" => img)))
                    end
                end
            end
            if _has_doc
                for doc in m.document_data
                    result = extract_document_attributes(doc)
                    if isnothing(result)
                        push!(content, Dict("type" => "text", "text" => INVALID_DOCUMENT_NOTICE))
                    else
                        push!(content, Dict("type" => "file", "file" => Dict("filename" => "document.pdf", "file_data" => doc)))
                    end
                end
            end
            msg_dict["content"] = content
        else
            msg_dict["content"] = m.content
        end

        if m.name !== nothing
            msg_dict["name"] = m.name
        end
        
        # Handle AIMessage extras (tool_calls, reasoning_content)
        if m isa AIMessage
            if m.tool_calls !== nothing
                # Wire fields only: Gemini's per-call `thoughtSignature` must not reach strict
                # OpenAI-compatible servers (unknown keys can 400).
                msg_dict["tool_calls"] = [Dict{String,Any}(k => v for (k, v) in tc if k != "thoughtSignature") for tc in m.tool_calls]
                # Providers expect null content when only tool_calls are present
                isempty(m.content) && (msg_dict["content"] = nothing)
            end
            # Always include reasoning_content on assistant messages: thinking models
            # like kimi-k2.6 require non-empty reasoning_content (especially on tool call msgs).
            msg_dict["reasoning_content"] = m.reasoning !== nothing && !isempty(m.reasoning) ? m.reasoning : "."
        end

        push!(out, msg_dict)
    end
    return out
end

# Anthropic-style: role + content=[{type="text", text=...}, ...]
to_anthropic_content(x) = isa(x, AbstractString) ? Any[Dict{String, Any}("type" => "text", "text" => x)] : x

# Anthropic requires tool IDs to match ^[a-zA-Z0-9_-]+$ — sanitize IDs from other providers
sanitize_anthropic_tool_id(id::AbstractString) = replace(id, r"[^a-zA-Z0-9_-]" => "_")

function to_anthropic_messages(msgs::Vector{AbstractMessage}; cache::Union{Nothing,Symbol}=nothing, model_id=nothing)
    out = Any[]
    for m in msgs
        if m isa SystemMessage
            continue
        end

        # ToolMessage → tool_result block in a user message
        if m isa ToolMessage
            # Anthropic natively supports images and documents in tool_result content arrays
            _tm_has_img = m.image_data !== nothing && !isempty(m.image_data)
            _tm_has_doc = m.document_data !== nothing && !isempty(m.document_data)
            if _tm_has_img || _tm_has_doc
                tr_content = Any[]
                !isempty(m.content) && push!(tr_content, Dict{String,Any}("type" => "text", "text" => m.content))
                if _tm_has_img
                    for img in m.image_data
                        result = extract_image_attributes(img)
                        if isnothing(result)
                            push!(tr_content, Dict{String,Any}("type" => "text", "text" => INVALID_IMAGE_NOTICE))
                        else
                            data_type, data = result
                            push!(tr_content, Dict{String,Any}("type" => "image",
                                "source" => Dict{String,Any}("type" => "base64", "data" => data, "media_type" => data_type)))
                        end
                    end
                end
                if _tm_has_doc
                    for doc in m.document_data
                        result = extract_document_attributes(doc)
                        if isnothing(result)
                            push!(tr_content, Dict{String,Any}("type" => "text", "text" => INVALID_DOCUMENT_NOTICE))
                        else
                            data_type, data = result
                            push!(tr_content, Dict{String,Any}("type" => "document",
                                "source" => Dict{String,Any}("type" => "base64", "data" => data, "media_type" => data_type)))
                        end
                    end
                end
                tool_result_content = tr_content
            else
                tool_result_content = m.content
            end
            tool_result = Dict{String,Any}(
                "type" => "tool_result",
                "tool_use_id" => sanitize_anthropic_tool_id(m.tool_call_id),
                "content" => tool_result_content
            )
            # Group consecutive ToolMessages into one user message (Anthropic requires alternation)
            if !isempty(out) && out[end]["role"] == "user" &&
               !isempty(out[end]["content"]) && out[end]["content"][end] isa Dict &&
               get(out[end]["content"][end], "type", "") == "tool_result"
                push!(out[end]["content"], tool_result)
            else
                push!(out, Dict("role" => "user", "content" => Any[tool_result]))
            end
            continue
        end

        role = m isa UserMessage ? "user" :
               m isa AIMessage ? "assistant" :
               error("Unknown message type $(typeof(m)) for Anthropic schema")

        # Handle images/documents for UserMessage
        _has_img = m isa UserMessage && m.image_data !== nothing && !isempty(m.image_data)
        _has_doc = m isa UserMessage && m.document_data !== nothing && !isempty(m.document_data)
        if _has_img || _has_doc
            content = Any[]
            !isempty(m.content) && push!(content, Dict{String, Any}("type" => "text", "text" => m.content))
            if _has_img
                for img in m.image_data
                    result = extract_image_attributes(img)
                    if isnothing(result)
                        push!(content, Dict{String,Any}("type" => "text", "text" => INVALID_IMAGE_NOTICE))
                    else
                        data_type, data = result
                        push!(content, Dict("type" => "image",
                            "source" => Dict("type" => "base64",
                                "data" => data,
                                "media_type" => data_type)))
                    end
                end
            end
            if _has_doc
                for doc in m.document_data
                    result = extract_document_attributes(doc)
                    if isnothing(result)
                        push!(content, Dict{String,Any}("type" => "text", "text" => INVALID_DOCUMENT_NOTICE))
                    else
                        data_type, data = result
                        push!(content, Dict("type" => "document",
                            "source" => Dict("type" => "base64",
                                "data" => data,
                                "media_type" => data_type)))
                    end
                end
            end
        else
            content = to_anthropic_content(m.content)
        end

        # AIMessage with tool_calls → append tool_use blocks
        if m isa AIMessage && m.tool_calls !== nothing
            # Remove empty text block — Anthropic rejects empty text alongside tool_use
            if !isempty(content) && content[1] isa Dict &&
               get(content[1], "type", "") == "text" && isempty(get(content[1], "text", ""))
                popfirst!(content)
            end
            for tc in m.tool_calls
                fn = tc["function"]
                args = get_arguments(tc)
                push!(content, Dict{String,Any}(
                    "type" => "tool_use",
                    "id" => sanitize_anthropic_tool_id(tc["id"]),
                    "name" => fn["name"],
                    "input" => args
                ))
            end
        end

        # Signed thinking goes back first and verbatim (same model only): the model resumes its
        # reasoning, and a tool-use turn with thinking enabled requires it.
        if m isa AIMessage && (items = replay_reasoning_items(m, model_id)) !== nothing
            anth_items = Any[Dict{String,Any}(String(k) => v for (k, v) in pairs(b)) for b in items
                             if get(b, "type", "") in ("thinking", "redacted_thinking")]
            if !isempty(anth_items)
                filter!(b -> !(b isa Dict && get(b, "type", "") == "text" && isempty(get(b, "text", ""))), content)
                content = vcat(anth_items, content)
                all(b -> get(b, "type", "") in ("thinking", "redacted_thinking"), content) &&
                    push!(content, Dict{String,Any}("type" => "text", "text" => "(empty)"))
            end
        end

        # Anthropic rejects empty text blocks ("messages: text content blocks must be non-empty").
        # Replace any empty text with a placeholder so role alternation is preserved.
        for blk in content
            if blk isa Dict && get(blk, "type", "") == "text" && isempty(get(blk, "text", ""))
                @warn "Empty text block in $role message; substituting placeholder (likely truncated/interrupted upstream)"
                blk["text"] = "(empty)"
            end
        end

        # Per-message breakpoint: `extras[:cache] = true` pins a stable prefix (e.g. reference
        # documents at the head of the history) so it stays cached even when the rolling
        # breakpoints below move past the provider's lookback window.
        if cache !== nothing && m isa UserMessage && m.extras !== nothing && get(m.extras, :cache, false) === true &&
           !isempty(content) && content[end] isa Dict
            content[end]["cache_control"] = Dict("type" => "ephemeral")
        end

        push!(out, Dict("role" => role, "content" => content))
    end

    # Apply Anthropic prompt caching markers if requested
    if cache !== nothing
        @assert cache in (:system, :tools, :last, :all, :all_but_last) "Unsupported cache mode: $cache"
        # Only user messages are considered here; system is handled in build_payload
        user_msg_counter = 0
        for i in reverse(eachindex(out))
            out[i]["role"] == "user" || continue
            haskey(out[i], "content") && !isempty(out[i]["content"]) || continue
            last_block = out[i]["content"][end]
            cache === :last && user_msg_counter == 0 &&
                (last_block["cache_control"] = Dict("type" => "ephemeral"))
            cache === :all && user_msg_counter < 2 &&
                (last_block["cache_control"] = Dict("type" => "ephemeral"))
            cache === :all_but_last && user_msg_counter == 1 &&
                (last_block["cache_control"] = Dict("type" => "ephemeral"))
            user_msg_counter += 1
        end
    end

    return out
end

# Gemini: we treat all as "contents" items; system_instruction is separate.
# Google's documented sentinel for a functionCall whose signature we can't replay (another
# model's history, a different Gemini model, pre-signature blobs): Gemini 3+ rejects an
# unsigned functionCall in the current turn, and a foreign signature fails validation.
const GEMINI_SKIP_SIGNATURE = "skip_thought_signature_validator"

"""
    to_gemini_contents(msgs; model_id=nothing)

`model_id` binds `thoughtSignature` replay: a model turn's signatures go back only to the
model that produced them (`AIMessage.reasoning_model`); its functionCalls otherwise carry
[`GEMINI_SKIP_SIGNATURE`](@ref).
"""
function to_gemini_contents(msgs::Vector{AbstractMessage}; model_id=nothing)
    out = Any[]
    # functionResponse.name must equal its functionCall's name; ToolMessages often carry
    # only the call id, so resolve the name from the calls seen so far.
    call_names = Dict{String,String}()
    for (k, m) in enumerate(msgs)
        m isa AIMessage && foreach(tc -> (call_names[string(tc["id"])] = tc["function"]["name"]), something(m.tool_calls, ()))
        if m isa SystemMessage
            continue
        end

        # ToolMessage → functionResponse part in a user message
        if m isa ToolMessage
            part = Dict{String,Any}(
                "functionResponse" => Dict{String,Any}(
                    "id" => m.tool_call_id,   # pairs with functionCall.id (parallel same-name calls)
                    "name" => something(m.name, get(call_names, m.tool_call_id, m.tool_call_id)),
                    "response" => Dict{String,Any}("content" => m.content)
                )
            )
            # Build image/document parts if present
            img_parts = Any[]
            if m.image_data !== nothing && !isempty(m.image_data)
                for img in m.image_data
                    result = extract_image_attributes(img)
                    if isnothing(result)
                        push!(img_parts, Dict{String,Any}("text" => INVALID_IMAGE_NOTICE))
                    else
                        data_type, data = result
                        push!(img_parts, Dict{String,Any}("inline_data" => Dict{String,Any}("mime_type" => data_type, "data" => data)))
                    end
                end
            end
            if m.document_data !== nothing && !isempty(m.document_data)
                for doc in m.document_data
                    result = extract_document_attributes(doc)
                    if isnothing(result)
                        push!(img_parts, Dict{String,Any}("text" => INVALID_DOCUMENT_NOTICE))
                    else
                        data_type, data = result
                        push!(img_parts, Dict{String,Any}("inline_data" => Dict{String,Any}("mime_type" => data_type, "data" => data)))
                    end
                end
            end
            for url in something(m.audio_data, ())
                mime, data = audio_parts(url)
                push!(img_parts, Dict("inline_data" => Dict("mime_type" => mime, "data" => data)))
            end
            # Group consecutive ToolMessages into one user message (attachments may sit between)
            if k > 1 && msgs[k-1] isa ToolMessage && !isempty(out) && out[end]["role"] == "user"
                push!(out[end]["parts"], part)
                append!(out[end]["parts"], img_parts)
            else
                push!(out, Dict("role" => "user", "parts" => Any[part; img_parts...]))
            end
            continue
        end

        role = m isa UserMessage ? "user" :
               m isa AIMessage ? "model" :
               error("Unknown message type $(typeof(m)) for Gemini schema")

        _has_img = m isa UserMessage && m.image_data !== nothing && !isempty(m.image_data)
        _has_doc = m isa UserMessage && m.document_data !== nothing && !isempty(m.document_data)
        if _has_img || _has_doc
            parts = Any[]
            !isempty(m.content) && push!(parts, Dict("text" => m.content))
            if _has_img
                for img in m.image_data
                    result = extract_image_attributes(img)
                    if isnothing(result)
                        push!(parts, Dict("text" => INVALID_IMAGE_NOTICE))
                    else
                        data_type, data = result
                        push!(parts, Dict("inline_data" => Dict("mime_type" => data_type, "data" => data)))
                    end
                end
            end
            if _has_doc
                for doc in m.document_data
                    result = extract_document_attributes(doc)
                    if isnothing(result)
                        push!(parts, Dict("text" => INVALID_DOCUMENT_NOTICE))
                    else
                        data_type, data = result
                        push!(parts, Dict("inline_data" => Dict("mime_type" => data_type, "data" => data)))
                    end
                end
            end
            push!(out, Dict("role" => role, "parts" => parts))
        elseif isa(m.content, AbstractString)
            parts = isempty(m.content) ? Any[] : Any[Dict{String,Any}("text" => m.content)]
            if m isa AIMessage
                own = replay_reasoning_items(m, model_id) !== nothing  # signatures are this model's
                # A text-part signature (turn without a functionCall) rides on the text, if any.
                ts = own ? _gemini_text_signature(m.reasoning_items) : nothing
                ts !== nothing && !isempty(parts) && (parts[end]["thoughtSignature"] = ts)
                # Gemini signs only the first of parallel calls; the sentinel stands in for a
                # missing first signature only (on a sibling the validator rejects it).
                for (i, tc) in enumerate(something(m.tool_calls, ()))
                    fn = tc["function"]
                    fc_part = Dict{String,Any}("functionCall" => Dict{String,Any}("id" => string(tc["id"]), "name" => fn["name"], "args" => get_arguments(tc)))
                    sig = own ? get(tc, "thoughtSignature", nothing) : nothing
                    sig === nothing && i == 1 && (sig = GEMINI_SKIP_SIGNATURE)
                    sig === nothing || (fc_part["thoughtSignature"] = sig)
                    push!(parts, fc_part)
                end
            end
            push!(out, Dict("role" => role, "parts" => parts))
        else
            push!(out, Dict("role" => role, "parts" => m.content))
        end
    end
    return out
end