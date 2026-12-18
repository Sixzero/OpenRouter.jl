using Test
using OpenRouter
using OpenRouter: with_thinking_suffix, get_provider_info, ProviderInfo

@testset "thinking suffix -> reasoning_effort" begin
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

@testset "Astra Ultra: native wire, separate billing endpoint" begin
    id = "openai/gpt-6.3-astra"
    ultra = id * "-ultra"
    @test OpenRouter.supports_audio_input("openai:$ultra(xhigh)")
    @test_throws ArgumentError OpenRouter.parse_provider_model("openrouter:$ultra(xhigh)")
    @test_throws ArgumentError OpenRouter.parse_provider_model("openai:$ultra(persistent)")
    original = OpenRouter.GLOBAL_CACHE[]
    try
        model = OpenRouter.OpenRouterModel(id, "Astra", "Test", 1050000, nothing, nothing, nothing)
        endpoints = OpenRouter.parse_endpoints("""{"data":{"id":"$id","name":"Astra","endpoints":[
            {"name":"OpenAI","model_name":"$id","provider_name":"OpenAI","tag":"openai",
             "pricing":{"prompt":"0.000008","completion":"0.000040"}}]}}""")
        cached = OpenRouter.CachedModel(model, endpoints, OpenRouter.now(), true)
        OpenRouter.GLOBAL_CACHE[] = OpenRouter.ModelCache(Dict(id => cached), OpenRouter.now())
        _, wire, ep = OpenRouter.parse_provider_model("openai:$ultra(xhigh)")
        _, plain, base = OpenRouter.parse_provider_model("openai:$id(xhigh)")
        @test wire == plain == "gpt-6.3-astra(xhigh)"
        @test ep.model_name == ultra
        @test ep.name == "OpenAI | $ultra" && ep.provider_name == "OpenAI"
        @test base.model_name == id && base.name == "OpenAI"
        @test ep.pricing.prompt == base.pricing.prompt
        @test OpenRouter.get_model(ultra) === cached
    finally
        OpenRouter.GLOBAL_CACHE[] = original
    end
end
