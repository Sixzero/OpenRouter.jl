using Test
using OpenRouter: AbstractMessage, SystemMessage, UserMessage, AIMessage, ToolMessage, Tool,
    to_openai_messages, to_anthropic_messages, to_gemini_contents
using OpenRouter: AnthropicSchema, ResponseSchema, build_payload, sanitize_anthropic_tool_id

# Shared: user → AI calls 2 tools → tool results → AI responds
function tool_conversation()
    AbstractMessage[
        SystemMessage(content="You are helpful."),
        UserMessage(content="What's the weather in NYC and SF?"),
        AIMessage(content="Let me check both cities.",
            tool_calls=[
                Dict("id" => "call_1", "type" => "function",
                     "function" => Dict("name" => "get_weather", "arguments" => """{"city":"New York"}""")),
                Dict("id" => "call_2", "type" => "function",
                     "function" => Dict("name" => "get_weather", "arguments" => """{"city":"San Francisco"}"""))
            ]),
        ToolMessage(content="72°F, sunny", tool_call_id="call_1", name="get_weather"),
        ToolMessage(content="58°F, foggy", tool_call_id="call_2", name="get_weather"),
        AIMessage(content="NYC is 72°F sunny, SF is 58°F foggy.")
    ]
end

@testset "Tool Messages" begin
    msgs = tool_conversation()

    @testset "OpenAI" begin
        out = to_openai_messages(msgs)
        @test length(out) == 6
        @test out[1]["role"] == "system"
        @test out[2]["role"] == "user"
        # AI with tool_calls
        @test out[3]["role"] == "assistant"
        @test out[3]["content"] == "Let me check both cities."
        @test length(out[3]["tool_calls"]) == 2
        @test out[3]["tool_calls"][1]["id"] == "call_1"
        # Separate tool messages
        @test out[4] == Dict("role" => "tool", "tool_call_id" => "call_1", "content" => "72°F, sunny")
        @test out[5] == Dict("role" => "tool", "tool_call_id" => "call_2", "content" => "58°F, foggy")
        @test out[6]["role"] == "assistant"
    end

    @testset "Anthropic" begin
        out = to_anthropic_messages(msgs)
        # SystemMessage skipped → user, assistant(text+2 tool_use), user(2 tool_result), assistant
        @test length(out) == 4

        @test out[1]["role"] == "user"

        # AI: text + 2 tool_use blocks
        ai = out[2]
        @test ai["role"] == "assistant"
        @test ai["content"][1] == Dict{String,Any}("type" => "text", "text" => "Let me check both cities.")
        @test length(ai["content"]) == 3
        @test ai["content"][2]["type"] == "tool_use"
        @test ai["content"][2]["id"] == "call_1"
        @test ai["content"][2]["name"] == "get_weather"
        @test ai["content"][2]["input"] == Dict{String,Any}("city" => "New York")
        @test ai["content"][3]["id"] == "call_2"
        @test ai["content"][3]["input"] == Dict{String,Any}("city" => "San Francisco")

        # Consecutive ToolMessages grouped into one user message
        tr = out[3]
        @test tr["role"] == "user"
        @test length(tr["content"]) == 2
        @test tr["content"][1]["type"] == "tool_result"
        @test tr["content"][1]["tool_use_id"] == "call_1"
        @test tr["content"][1]["content"] == "72°F, sunny"
        @test tr["content"][2]["tool_use_id"] == "call_2"
        @test tr["content"][2]["content"] == "58°F, foggy"

        @test out[4]["role"] == "assistant"
    end

    @testset "Gemini" begin
        out = to_gemini_contents(msgs)
        # SystemMessage skipped → user, model(text+2 functionCall), user(2 functionResponse), model
        @test length(out) == 4

        @test out[1]["role"] == "user"

        # Model: text + 2 functionCall parts
        model = out[2]
        @test model["role"] == "model"
        @test model["parts"][1] == Dict("text" => "Let me check both cities.")
        @test length(model["parts"]) == 3
        @test model["parts"][2]["functionCall"]["name"] == "get_weather"
        @test model["parts"][2]["functionCall"]["args"] == Dict{String,Any}("city" => "New York")
        @test model["parts"][3]["functionCall"]["args"] == Dict{String,Any}("city" => "San Francisco")

        # Consecutive ToolMessages grouped
        tr = out[3]
        @test tr["role"] == "user"
        @test length(tr["parts"]) == 2
        @test tr["parts"][1]["functionResponse"]["name"] == "get_weather"
        @test tr["parts"][1]["functionResponse"]["response"] == Dict{String,Any}("content" => "72°F, sunny")
        @test tr["parts"][2]["functionResponse"]["response"] == Dict{String,Any}("content" => "58°F, foggy")

        @test out[4]["role"] == "model"
    end

    @testset "Single ToolMessage" begin
        single = AbstractMessage[
            UserMessage(content="Hi"),
            AIMessage(content="Calling.", tool_calls=[
                Dict("id" => "tc_1", "type" => "function",
                     "function" => Dict("name" => "foo", "arguments" => "{}"))]),
            ToolMessage(content="result", tool_call_id="tc_1"),
            AIMessage(content="Done.")
        ]
        anth = to_anthropic_messages(single)
        @test length(anth) == 4
        @test length(anth[3]["content"]) == 1  # single tool_result, not grouped

        gem = to_gemini_contents(single)
        @test length(gem) == 4
        @test length(gem[3]["parts"]) == 1
    end

    @testset "Anthropic tool_choice conversion" begin
        tools = [Tool(name="echo", description="Echo", parameters=Dict("type" => "object", "properties" => Dict()))]
        p(tc) = build_payload(AnthropicSchema(), "hi", "claude", nothing, false; tools, tool_choice=tc)

        @test p("auto")["tool_choice"]     == Dict("type" => "auto")
        @test p("required")["tool_choice"] == Dict("type" => "any")
        # named function → Anthropic tool
        @test p(Dict("type" => "function", "function" => Dict("name" => "echo")))["tool_choice"] == Dict("type" => "tool", "name" => "echo")
        # malformed (no name) → passthrough unchanged
        @test p(Dict("type" => "function", "function" => Dict()))["tool_choice"] == Dict("type" => "function", "function" => Dict())
        # already-native Anthropic dict → passthrough
        @test p(Dict("type" => "any"))["tool_choice"] == Dict("type" => "any")
    end

    @testset "Anthropic cache with tool results" begin
        out = to_anthropic_messages(msgs; cache=:last)
        # Last user message is the tool_results one
        @test out[3]["role"] == "user"
        @test haskey(out[3]["content"][end], "cache_control")
    end

    @testset "Anthropic pinned cache breakpoint (extras[:cache])" begin
        pinned = AbstractMessage[
            UserMessage(content="ref docs", extras=Dict{Symbol,Any}(:cache => true)),
            AIMessage(content="ok"),
            msgs[2:end]...]
        out = to_anthropic_messages(pinned; cache=:all)
        @test haskey(out[1]["content"][end], "cache_control")
        # No cache mode → no markers at all, pinned or not
        @test !haskey(to_anthropic_messages(pinned)[1]["content"][end], "cache_control")
    end

    @testset "ResponseSchema" begin
        payload = build_payload(ResponseSchema(), msgs, "gpt-5", nothing, false)
        input = payload["input"]
        @test payload["instructions"] == "You are helpful."

        # user message
        @test input[1]["type"] == "message"
        @test input[1]["role"] == "user"

        # AI with content + tool_calls → assistant message + 2 function_call items
        @test input[2]["type"] == "message"
        @test input[2]["role"] == "assistant"
        @test input[2]["content"] == "Let me check both cities."
        @test input[3]["type"] == "function_call"
        @test input[3]["call_id"] == "call_1"
        @test input[3]["name"] == "get_weather"
        @test input[4]["type"] == "function_call"
        @test input[4]["call_id"] == "call_2"

        # ToolMessages → function_call_output
        @test input[5]["type"] == "function_call_output"
        @test input[5]["call_id"] == "call_1"
        @test input[5]["output"] == "72°F, sunny"
        @test input[6]["type"] == "function_call_output"
        @test input[6]["call_id"] == "call_2"

        # Final assistant
        @test input[7]["type"] == "message"
        @test input[7]["role"] == "assistant"
    end

    @testset "ToolMessage with image_data" begin
        img = "data:image/png;base64,iVBORw0KGgo="
        img_msgs = AbstractMessage[
            UserMessage(content="Describe this"),
            AIMessage(content="", tool_calls=[
                Dict("id" => "c1", "type" => "function",
                     "function" => Dict("name" => "screenshot", "arguments" => "{}"))]),
            ToolMessage(content="Here's the screenshot", tool_call_id="c1", name="screenshot",
                image_data=[img]),
            AIMessage(content="I see a chart.")
        ]

        @testset "Anthropic" begin
            out = to_anthropic_messages(img_msgs)
            tr = out[3]["content"][1]  # tool_result (out[1]=user, out[2]=assistant, out[3]=user w/ tool_result)
            @test tr["type"] == "tool_result"
            @test tr["content"] isa Vector
            @test tr["content"][1] == Dict{String,Any}("type" => "text", "text" => "Here's the screenshot")
            @test tr["content"][2]["type"] == "image"
            @test tr["content"][2]["source"]["media_type"] == "image/png"
            @test tr["content"][2]["source"]["data"] == "iVBORw0KGgo="
        end

        @testset "OpenAI" begin
            out = to_openai_messages(img_msgs)
            # tool msg + injected user msg with image
            @test out[3]["role"] == "tool"
            @test out[4]["role"] == "user"
            @test out[4]["content"][1]["type"] == "image_url"
            @test out[4]["content"][1]["image_url"]["url"] == img
        end

        @testset "Gemini" begin
            out = to_gemini_contents(img_msgs)
            tr = out[3]  # user message with functionResponse + image (out[1]=user, out[2]=model, out[3]=user)
            @test tr["role"] == "user"
            @test haskey(tr["parts"][1], "functionResponse")
            @test tr["parts"][2]["inline_data"]["mime_type"] == "image/png"
            @test tr["parts"][2]["inline_data"]["data"] == "iVBORw0KGgo="
        end

        @testset "ResponseSchema" begin
            payload = build_payload(ResponseSchema(), img_msgs, "gpt-5", nothing, false)
            input = payload["input"]
            # function_call_output followed by user message with input_image
            fco = findfirst(x -> get(x, "type", "") == "function_call_output", input)
            @test input[fco]["call_id"] == "c1"
            img_msg = input[fco + 1]
            @test img_msg["type"] == "message"
            @test img_msg["role"] == "user"
            @test img_msg["content"][1]["type"] == "input_image"
            @test img_msg["content"][1]["image_url"] == img
        end
    end

    @testset "Consecutive ToolMessages with images (OpenAI)" begin
        # Real 1x1 PNGs — extract_image_attributes validates magic bytes
        img1 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
        img2 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC"
        img_msgs = AbstractMessage[
            UserMessage(content="Read both"),
            AIMessage(content="", tool_calls=[
                Dict("id" => "c1", "type" => "function",
                     "function" => Dict("name" => "read", "arguments" => "{\"path\":\"a.png\"}")),
                Dict("id" => "c2", "type" => "function",
                     "function" => Dict("name" => "read", "arguments" => "{\"path\":\"b.png\"}"))]),
            ToolMessage(content="", tool_call_id="c1", image_data=[img1]),
            ToolMessage(content="", tool_call_id="c2", image_data=[img2]),
            AIMessage(content="Done.")
        ]
        out = to_openai_messages(img_msgs)
        # Images must be grouped AFTER all tool results (not between them)
        # user, assistant, tool(c1), tool(c2), user(2 images), assistant
        @test length(out) == 6
        @test out[3]["role"] == "tool" && out[3]["tool_call_id"] == "c1"
        @test out[4]["role"] == "tool" && out[4]["tool_call_id"] == "c2"
        @test out[5]["role"] == "user"
        @test length(out[5]["content"]) == 2
        @test out[5]["content"][1]["image_url"]["url"] == img1
        @test out[5]["content"][2]["image_url"]["url"] == img2
        @test out[6]["role"] == "assistant"
        # Gemini: both responses (and their images) stay in ONE user turn
        gem = to_gemini_contents(img_msgs)
        @test [c["role"] for c in gem] == ["user", "model", "user", "model"]
        @test count(p -> haskey(p, "functionResponse"), gem[3]["parts"]) == 2
        # ResponseSchema: both function_call_outputs precede the single batched image user message
        rp = build_payload(ResponseSchema(), img_msgs, "gpt-5", nothing, false)["input"]
        @test [x["type"] for x in rp] == ["message", "function_call", "function_call", "function_call_output", "function_call_output", "message", "message"]
        @test length(rp[6]["content"]) == 2 && rp[6]["content"][1]["image_url"] == img1 && rp[6]["content"][2]["image_url"] == img2
    end

    @testset "ToolMessage with document_data (PDF)" begin
        pdf = "data:application/pdf;base64,JVBERi0xLjQgbWluaW1hbA=="
        pdf_msgs = AbstractMessage[
            UserMessage(content="Read this PDF"),
            AIMessage(content="", tool_calls=[
                Dict("id" => "d1", "type" => "function",
                     "function" => Dict("name" => "read", "arguments" => "{\"path\":\"a.pdf\"}"))]),
            ToolMessage(content="", tool_call_id="d1", name="read", document_data=[pdf]),
            AIMessage(content="It's a PDF.")
        ]

        @testset "Anthropic" begin
            out = to_anthropic_messages(pdf_msgs)
            tr = out[3]["content"][1]  # user w/ tool_result
            @test tr["type"] == "tool_result"
            @test tr["content"] isa Vector
            doc = tr["content"][end]
            @test doc["type"] == "document"
            @test doc["source"]["media_type"] == "application/pdf"
            @test doc["source"]["data"] == "JVBERi0xLjQgbWluaW1hbA=="
        end

        @testset "OpenAI" begin
            out = to_openai_messages(pdf_msgs)
            @test out[3]["role"] == "tool"
            @test out[4]["role"] == "user"
            @test out[4]["content"][1]["type"] == "file"
            @test out[4]["content"][1]["file"]["file_data"] == pdf
        end

        @testset "Gemini" begin
            out = to_gemini_contents(pdf_msgs)
            tr = out[3]
            @test tr["role"] == "user"
            @test haskey(tr["parts"][1], "functionResponse")
            @test tr["parts"][2]["inline_data"]["mime_type"] == "application/pdf"
            @test tr["parts"][2]["inline_data"]["data"] == "JVBERi0xLjQgbWluaW1hbA=="
        end
    end

    @testset "AIMessage without tool_calls unchanged" begin
        plain = AbstractMessage[
            UserMessage(content="Hello"),
            AIMessage(content="Hi there!")
        ]
        anth = to_anthropic_messages(plain)
        @test length(anth) == 2
        @test anth[2]["content"] == [Dict{String,Any}("type" => "text", "text" => "Hi there!")]

        gem = to_gemini_contents(plain)
        @test length(gem) == 2
        @test gem[2]["parts"] == Any[Dict("text" => "Hi there!")]
    end

    @testset "Cross-provider tool ID sanitization for Anthropic" begin
        # DeepSeek/OpenAI can produce IDs with dots or other chars invalid for Anthropic
        @test sanitize_anthropic_tool_id("call_abc123") == "call_abc123"
        @test sanitize_anthropic_tool_id("call_0.get_date") == "call_0_get_date"
        @test sanitize_anthropic_tool_id("call:with:colons") == "call_with_colons"

        # Full roundtrip: conversation with dotted IDs serializes cleanly for Anthropic
        dotted_msgs = AbstractMessage[
            UserMessage(content="What's the date?"),
            AIMessage(content="", tool_calls=[
                Dict("id" => "call_0.get_date", "type" => "function",
                     "function" => Dict("name" => "get_date", "arguments" => "{}"))]),
            ToolMessage(content="2025-01-15", tool_call_id="call_0.get_date", name="get_date"),
            AIMessage(content="The date is 2025-01-15.")
        ]
        out = to_anthropic_messages(dotted_msgs)
        # tool_use block ID must be sanitized
        @test out[2]["content"][1]["id"] == "call_0_get_date"
        # tool_result tool_use_id must match
        @test out[3]["content"][1]["tool_use_id"] == "call_0_get_date"
        # Both must match the Anthropic pattern (no chars outside [a-zA-Z0-9_-])
        @test !occursin(r"[^a-zA-Z0-9_-]", out[2]["content"][1]["id"])
        @test !occursin(r"[^a-zA-Z0-9_-]", out[3]["content"][1]["tool_use_id"])
    end
end

@testset "Tool audio follows all parallel outputs and is gated on replay" begin
    url = "data:audio/mpeg;base64,SUQzBAAAAAAA"
    msgs = tool_conversation()[1:5]
    msgs[4] = ToolMessage(content="clip", tool_call_id="call_1", audio_data=[url])
    input = build_payload(ResponseSchema(), msgs, "gpt-6.3-astra", nothing, false)["input"]
    @test input[end-1]["call_id"] == "call_2"
    @test only(input[end]["content"]) == Dict("type"=>"input_audio", "audio_url"=>url)
    other = build_payload(ResponseSchema(), msgs, "gpt-6.2-astra", nothing, false)["input"]
    @test occursin("Audio omitted", other[end-1]["output"])
    @test !occursin(url, string(other))
    @test msgs[4].audio_data == [url]
    @test only(to_openai_messages(msgs)[end]["content"])["input_audio"]["format"] == "mp3"
    @test any(p -> get(p, "inline_data", nothing) == Dict("mime_type"=>"audio/mpeg", "data"=>"SUQzBAAAAAAA"),
              to_gemini_contents(msgs)[end]["parts"])
end

@testset "audio input: verified models win over a stale catalog" begin
    using Dates: now
    models = OpenRouter.get_global_cache().models
    entry(id, mods) = OpenRouter.CachedModel(OpenRouter.OpenRouterModel(id, id, nothing, nothing, nothing,
        OpenRouter.Architecture(nothing, mods, nothing, nothing, nothing), nothing), nothing, now(), false)
    saved = Dict(id => get(models, id, nothing) for id in ("openai/gpt-6.3-astra", "x/audio-test", "x/text-test"))
    try
        # A production snapshot listed 6.3 without audio although our route accepts it.
        models["openai/gpt-6.3-astra"] = entry("openai/gpt-6.3-astra", ["file", "image", "text"])
        models["x/audio-test"] = entry("x/audio-test", ["text", "audio"])
        models["x/text-test"] = entry("x/text-test", ["text"])
        @test all(OpenRouter.supports_audio_input, ("openai:openai/gpt-6.3-astra", "openai/gpt-6.3-astra", "gpt-6.3-astra"))
        @test OpenRouter.supports_audio_input("x/audio-test")
        @test !OpenRouter.supports_audio_input("x/text-test")
        @test !OpenRouter.supports_audio_input("x/not-in-catalog")
    finally
        for (id, m) in saved
            m === nothing ? delete!(models, id) : (models[id] = m)
        end
    end
end

@testset "Astra persistent: native clock, ordered stateless tool replay" begin
    schema = ResponseSchema()
    model = "gpt-6.3-astra(persistent)"
    msgs = AbstractMessage[UserMessage(content="Investigate")]
    tools = [Dict("type" => "function", "name" => "inspect")]
    p = build_payload(schema, msgs, model, nothing, true; tools, reasoning_effort="max", truncation="auto")
    @test p["model"] == "gpt-6.3-astra"
    @test !p["store"] && !haskey(p, "truncation") && !haskey(p["reasoning"], "effort")
    @test p["reasoning"]["experimental"]["persistent"]["deadline"] == "24h"
    @test length(tools) == 1 && last(p["tools"]) == Dict("type" => "clock")
    output = Any[
        Dict("type" => "reasoning_deadline", "deadline" => "2099-01-01T00:00:00Z"),
        Dict("type" => "current_time_reminder"),
        Dict("type" => "reasoning", "encrypted_content" => "opaque"),
        Dict("type" => "clock_call", "call_id" => "clock1"),
        Dict("type" => "clock_call_output", "call_id" => "clock1"),
        Dict("type" => "message", "phase" => "commentary", "content" => [Dict("type" => "output_text", "text" => "Checking")]),
        Dict("type" => "function_call", "name" => "inspect", "arguments" => "{}", "call_id" => "fn1")]
    ai = AIMessage(schema, Dict("output" => output); model_id=model)
    @test only(ai.tool_calls)["id"] == "fn1"
    push!(msgs, ai, ToolMessage(content="OK", tool_call_id="fn1"))
    next = build_payload(schema, msgs, model, nothing, true; tools=Dict[p["tools"]...])
    @test length(next["tools"]) == 2
    @test next["input"][2:end-1] == output
    @test last(next["input"])["call_id"] == "fn1"
    plain = build_payload(schema, msgs, "gpt-6.3-astra", nothing, false; reasoning_effort="max")
    @test plain["reasoning"]["effort"] == "max" && !haskey(plain, "tools")
    @test !any(i -> i["type"] == "reasoning_deadline", plain["input"])
    output[1]["deadline"] = "2000-01-01T00:00:00Z"
    @test_throws "24-hour deadline" build_payload(schema, msgs, model, nothing, false)
    push!(msgs, UserMessage(content="New task"))
    later = build_payload(schema, msgs, model, nothing, false; reasoning_effort="max")
    @test !any(i -> i["type"] == "clock_call", later["input"])
    # Not the first request: ordinary request, the switch item (which adds the clock) before the turn.
    @test later["reasoning"]["effort"] == "max" && !haskey(later["reasoning"], "experimental")
    @test later["input"][end-1]["tools"]["add"][1]["definition"] == Dict("type" => "clock")
    @test later["input"][end-1] == OpenRouter.persistent_update() && later["input"][end]["role"] == "user"
    @test count(i -> get(i, "type", "") == "configuration_update", later["input"]) == 1
    @test !haskey(later, "tools") && !later["store"]
    # Switching mid-conversation: the update keeps its spot through the turn's tool loop.
    turn = AIMessage(schema, Dict("output" => Any[Dict("type" => "function_call", "name" => "inspect", "arguments" => "{}", "call_id" => "fn2")]); model_id=model)
    push!(msgs, turn, ToolMessage(content="OK", tool_call_id="fn2"))
    cont = build_payload(schema, msgs, model, nothing, false)
    upd = findfirst(i -> get(i, "type", "") == "configuration_update", cont["input"])
    @test cont["input"][upd + 1]["role"] == "user" && cont["input"][end]["call_id"] == "fn2"
    @test !haskey(cont["reasoning"], "experimental")
    withtools = build_payload(schema, msgs, model, nothing, false; tools)
    @test !any(t -> get(t, "type", "") == "clock", withtools["tools"])
    @test_throws ArgumentError OpenRouter.parse_provider_model("openrouter:openai/$model")
end
