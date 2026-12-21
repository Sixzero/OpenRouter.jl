using Test, HTTP, JSON3, Sockets
using OpenRouter
using OpenRouter: with_thinking_suffix, get_provider_info, ProviderInfo

@testset "thinking suffix -> reasoning_effort" begin
    deepinfra = get_provider_info("deepinfra")
    glimmer = deepinfra.model_name_transform("meta/muse-glimmer-1.5")
    @test glimmer == "meta-models/Muse-Glimmer-1.5-30B"
    id, kw = with_thinking_suffix(deepinfra, glimmer * "(high)", pairs((;)))
    @test id == glimmer && kw[:reasoning_effort] == "high"
    @test deepinfra.model_name_transform("z-ai/glm-4.6") == "zai-org/GLM-4.6"
    meta = get_provider_info("meta")
    @test meta.thinking_suffix == :reasoning_effort
    id, kw = with_thinking_suffix(meta, "muse-wonder-1.0(high)", pairs((; max_tokens=10)))
    @test id == "muse-wonder-1.0"
    @test kw[:reasoning_effort] == "high" && kw[:max_tokens] == 10
    # explicit kwarg wins, suffix still stripped
    id, kw = with_thinking_suffix(meta, "muse-wonder-1.0(high)", pairs((; reasoning_effort="low")))
    @test id == "muse-wonder-1.0" && kw[:reasoning_effort] == "low"
    # numeric budget / no suffix untouched
    @test with_thinking_suffix(meta, "muse-wonder-1.0(16384)", pairs((;)))[1] == "muse-wonder-1.0(16384)"
    @test with_thinking_suffix(meta, "muse-wonder-1.0", pairs((;)))[1] == "muse-wonder-1.0"
    # proxy providers keep the suffix on the id
    anth = get_provider_info("anthropic")
    @test anth.thinking_suffix == :passthrough
    @test with_thinking_suffix(anth, "claude-opus-4.7(high)", pairs((;)))[1] == "claude-opus-4.7(high)"
end

@testset "Astra variants: ordinary legacy picks and explicit Fast pricing" begin
    id = "openai/gpt-6.3-astra"
    ultra = id * "-ultra"
    @test OpenRouter.supports_audio_input("openai:$ultra(xhigh)")
    @test_throws ArgumentError OpenRouter.parse_provider_model("openrouter:$ultra(xhigh)")
    original = OpenRouter.GLOBAL_CACHE[]
    try
        model = OpenRouter.OpenRouterModel(id, "Astra", "Test", 1050000, nothing, nothing, nothing)
        endpoints = OpenRouter.parse_endpoints("""{"data":{"id":"$id","name":"Astra","endpoints":[
            {"name":"OpenAI","model_name":"$id","provider_name":"OpenAI","tag":"openai",
             "pricing":{"prompt":"0.000008","completion":"0.000040","input_cache_read":"0.0000004","web_search":"0.01"}}]}}""")
        cached = OpenRouter.CachedModel(model, endpoints, OpenRouter.now(), true)
        OpenRouter.GLOBAL_CACHE[] = OpenRouter.ModelCache(Dict(id => cached), OpenRouter.now())
        _, wire, ep = OpenRouter.parse_provider_model("openai:$ultra(xhigh)")
        _, plain, base = OpenRouter.parse_provider_model("openai:$id")
        @test wire == plain == "gpt-6.3-astra"
        @test ep.model_name == base.model_name == id
        @test ep.name == base.name == "OpenAI"
        @test OpenRouter.get_model(ultra) === cached
        fast = "openai:$id-fast"
        @test_throws ArgumentError OpenRouter.parse_provider_model("openrouter:$id-fast")
        @test_throws ArgumentError OpenRouter.parse_provider_model("$fast(persistent)")
        _, fastwire, fast_ep = OpenRouter.parse_provider_model("$fast(high)")
        @test parse(Float64, fast_ep.pricing.prompt) ≈ 16e-6
        @test fastwire == "gpt-6.3-astra(high)"
        @test OpenRouter.supports_audio_input(fast)
        # Exercise the actual wire + both accounting paths without paid requests.
        original_info = get_provider_info("openai")
        port, listener = Sockets.listenany(Sockets.localhost, 0)
        seen = Any[]
        tier = Ref{Union{String,Nothing}}(nothing)
        server = HTTP.serve!(Sockets.localhost, port; server=listener) do req
            body = JSON3.read(req.body)
            push!(seen, body)
            result = Dict{String,Any}("status"=>"completed", "usage"=>Dict("input_tokens"=>1000,"output_tokens"=>50), "output"=>[])
            tier[] === nothing || (result["service_tier"] = tier[])
            if body.stream
                event = JSON3.write(Dict("type"=>"response.completed", "response"=>result))
                return HTTP.Response(200, ["Content-Type"=>"text/event-stream"], "event: response.completed\ndata: $event\n\n")
            end
            HTTP.Response(200, ["Content-Type"=>"application/json"], JSON3.write(result))
        end
        try
            OpenRouter.PROVIDER_INFO["openai"] = deepcopy(original_info)
            OpenRouter.PROVIDER_INFO["openai"].base_url = "http://127.0.0.1:$port/v1"
            for served in ("priority", "default", "auto", nothing), stream in (false, true)
                tier[] = served
                cost = Ref(0.0)
                cb = stream ? OpenRouter.HttpStreamHooks(; out=devnull, on_meta_ai=(_,usd,_) -> (cost[] = usd; nothing)) : nothing
                raw = OpenRouter.aigen_raw("OK", fast; api_key="fixture", streamcallback=cb)
                @test last(seen).model == "gpt-6.3-astra"
                @test last(seen).service_tier == "priority"
                @test OpenRouter.calculate_cost(raw.provider_endpoint, Dict(:prompt_tokens=>1000,:completion_tokens=>50)) ≈ 0.02
                @test OpenRouter.calculate_cost(raw.provider_endpoint, Dict(:input_cache_read=>1000000)) ≈ 0.8
                @test raw.provider_endpoint.pricing.web_search == "0.01"
                stream && @test cost[] ≈ 0.02
                @test base.pricing.prompt == "0.000008"
            end
            tier[] = "priority"
            standard = OpenRouter.aigen_raw("OK", "openai:$id"; api_key="fixture")
            @test standard.provider_endpoint.pricing.prompt == "0.000008"
            @test !haskey(last(seen), :service_tier)
        finally
            OpenRouter.PROVIDER_INFO["openai"] = original_info
            close(server)
        end
    finally
        OpenRouter.GLOBAL_CACHE[] = original
    end
end
