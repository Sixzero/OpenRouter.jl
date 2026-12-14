using Test, OpenRouter, Dates, JSON3

@testset "Targeted endpoint refresh" begin
    id = "qwen/qwen3.8-27b"
    model = OpenRouter.OpenRouterModel(id, "Qwen 3.8", "Test", 262144, nothing, nothing, nothing)
    endpoints(provider) = OpenRouter.parse_endpoints(JSON3.write(Dict("data" => Dict(
        "id" => id, "name" => "Qwen 3.8", "endpoints" => [Dict(
            "name" => provider, "model_name" => "Qwen 3.8", "provider_name" => provider,
            "tag" => lowercase(provider) * "/bf16", "pricing" => Dict("prompt" => "0.00000015", "completion" => "0.000001875"))]))))
    stale = OpenRouter.CachedModel(model, endpoints("Chutes"), now(), true)
    original = OpenRouter.GLOBAL_CACHE[]
    file = OpenRouter.get_cache_file()
    original_file = isfile(file) ? read(file) : nothing
    calls = Ref(0)
    fetcher = (model_id, key) -> begin
        @test model_id == id
        calls[] += 1
        endpoints("DeepInfra")
    end
    try
        OpenRouter.GLOBAL_CACHE[] = OpenRouter.ModelCache(Dict(id => stale), now())
        info, native, endpoint = OpenRouter.parse_provider_model("deepinfra:" * id; endpoint_fetcher=fetcher)
        @test native == "Qwen/Qwen3.8-27B"
        @test info.base_url == "https://api.deepinfra.com/v1/openai"
        @test endpoint.provider_name == "DeepInfra"
        @test calls[] == 1
        OpenRouter.parse_provider_model("deepinfra:" * id; endpoint_fetcher=fetcher)
        @test calls[] == 1  # Matching routes keep the cached fast path.

        OpenRouter.GLOBAL_CACHE[].models[id] = stale
        @test_throws ArgumentError OpenRouter.parse_provider_model("deepinfra:" * id;
            endpoint_fetcher=(id, key) -> (calls[] += 1; endpoints("Chutes")))
        @test calls[] == 2  # Only one refresh before rejecting a missing provider.

        failed = OpenRouter.CachedModel(model, nothing, now(), true)
        OpenRouter.GLOBAL_CACHE[].models[id] = failed
        @test OpenRouter.get_model(id; fetch_endpoints=true,
            endpoint_fetcher=(id, key) -> error("temporary fetch failure")) === failed
        @test OpenRouter.GLOBAL_CACHE[].models[id] === failed
        retried = OpenRouter.get_model(id; fetch_endpoints=true, endpoint_fetcher=fetcher)
        @test retried.endpoints_fetched
        @test retried.endpoints.endpoints[1].provider_name == "DeepInfra"
        @test calls[] == 3

        OpenRouter.GLOBAL_CACHE[].models[id] = stale
        @test_throws ErrorException OpenRouter.get_model(id; refresh_endpoints=true,
            endpoint_fetcher=(id, key) -> error("temporary fetch failure"))
        @test OpenRouter.GLOBAL_CACHE[].models[id] === stale
    finally
        OpenRouter.GLOBAL_CACHE[] = original
        original_file === nothing ? rm(file; force=true) : write(file, original_file)
    end
end


@testset "DeepSeek 1214 native gap pricing" begin
    id = "deepseek/deepseek-v4.1-flash-1214"
    model = OpenRouter.OpenRouterModel(id, "DeepSeek V4.1 Flash 1214", "Test", 1048576, nothing, nothing, nothing)
    endpoints(provider, prompt) = OpenRouter.parse_endpoints(JSON3.write(Dict("data" => Dict(
        "id" => id, "name" => "DeepSeek V4.1 Flash 1214", "endpoints" => [Dict(
            "name" => provider, "model_name" => "DeepSeek V4.1 Flash 1214", "provider_name" => provider,
            "tag" => lowercase(provider), "pricing" => Dict(
                "prompt" => prompt, "completion" => "0.0000006", "input_cache_read" => "0.000000003"))]))))
    original = OpenRouter.GLOBAL_CACHE[]
    file = OpenRouter.get_cache_file()
    original_file = isfile(file) ? read(file) : nothing
    calls = Ref(0)
    fetcher = (model_id, key) -> (calls[] += 1; error("gap routes must not refresh"))
    try
        # Missing DeepSeek endpoint: use the native gap price without a refresh.
        cached = OpenRouter.CachedModel(model, endpoints("Together", "0.0000002"), now(), true)
        OpenRouter.GLOBAL_CACHE[] = OpenRouter.ModelCache(Dict(id => cached), now())
        info, native, endpoint = OpenRouter.parse_provider_model("deepseek:" * id; endpoint_fetcher=fetcher)
        @test info.base_url == "https://api.deepseek.com/v1"
        @test info.api_key_env_var == "DEEPSEEK_API_KEY"
        @test native == "deepseek-flash"
        @test endpoint.provider_name == "deepseek"
        @test parse(Float64, endpoint.pricing.prompt) ≈ 0.15e-6
        @test parse(Float64, endpoint.pricing.completion) ≈ 0.60e-6
        @test parse(Float64, endpoint.pricing.input_cache_read) ≈ 0.003e-6
        @test calls[] == 0

        # A real DeepSeek endpoint always wins over the fallback price.
        cached = OpenRouter.CachedModel(model, endpoints("DeepSeek", "0.0000002"), now(), true)
        OpenRouter.GLOBAL_CACHE[].models[id] = cached
        _, native, endpoint = OpenRouter.parse_provider_model("deepseek:" * id; endpoint_fetcher=fetcher)
        @test native == "deepseek-flash"
        @test endpoint.provider_name == "DeepSeek"
        @test parse(Float64, endpoint.pricing.prompt) ≈ 0.20e-6
        @test calls[] == 0
    finally
        OpenRouter.GLOBAL_CACHE[] = original
        original_file === nothing ? rm(file; force=true) : write(file, original_file)
    end
end
