using Test
using OpenRouter
using OpenRouter: add_provider, remove_provider, add_model, remove_model, list_providers

@testset "Custom Providers and Models" begin
    
    @testset "Provider Management" begin
        # Get initial provider count
        initial_count = length(list_providers())
        
        # Add a custom provider
        add_provider("test-echo", "http://localhost:8080/v1", "Bearer", "TEST_API_KEY", 
                    Dict{String,String}(), nothing, ChatCompletionSchema(), "Test echo server")
        
        # Check it was added
        @test length(list_providers()) == initial_count + 1
        @test "test-echo" in list_providers()
        
        # Add another provider with different auth
        add_provider("test-custom", "http://localhost:9000/api", "x-api-key", nothing,
                    Dict("Custom-Header" => "test-value"), nothing, ChatCompletionSchema(), "Custom test server")
        
        @test length(list_providers()) == initial_count + 2
        @test "test-custom" in list_providers()
        
        # Remove providers
        remove_provider("test-echo")
        remove_provider("test-custom")
        @test length(list_providers()) == initial_count
        @test "test-echo" ∉ list_providers()
        @test "test-custom" ∉ list_providers()
    end
    
    @testset "Model Management" begin
        # Get initial model count
        initial_models = list_cached_models()
        initial_count = length(initial_models)
        
        # Add custom models
        cached_model1 = add_model("test/model1", "Test Model 1", "First test model", 4096)
        cached_model2 = add_model("test/model2", "Test Model 2", "Second test model", 8192)
        
        @test cached_model1 isa OpenRouter.CachedModel
        @test cached_model1.model.id == "test/model1"
        @test cached_model1.model.name == "Test Model 1"
        @test cached_model1.model.context_length == 4096
        
        # Check models were added to cache
        updated_models = list_cached_models()
        @test length(updated_models) == initial_count + 2
        
        # Test model retrieval
        retrieved = get_model("test/model1")
        @test retrieved !== nothing
        @test retrieved.model.id == "test/model1"
        @test retrieved.model.name == "Test Model 1"
        
        # Test search functionality
        test_models = search_models("test")
        @test length(test_models) >= 2
        test_model_ids = [cached.model.id for cached in test_models]
        @test "test/model1" in test_model_ids
        @test "test/model2" in test_model_ids
        
        # Test case-sensitive search
        test_models_case = search_models("TEST", case_sensitive=true)
        @test length(test_models_case) == 0  # Should find nothing with wrong case
        
        test_models_insensitive = search_models("TEST", case_sensitive=false)
        @test length(test_models_insensitive) >= 2  # Should find our test models
        
        # Remove models
        @test remove_model("test/model1") == true
        @test remove_model("test/model2") == true
        @test remove_model("nonexistent/model") == false
        
        # Check models were removed
        final_models = list_cached_models()
        @test length(final_models) == initial_count
        
        @test get_model("test/model1") === nothing
        @test get_model("test/model2") === nothing
    end
    
    @testset "Model with Custom Pricing and Architecture" begin
        # Create custom pricing
        pricing = OpenRouter.Pricing("0.001", "0.002", "0", "0", "0", "0", 
                                    nothing, nothing, nothing, "0", nothing, nothing)
        
        # Create custom architecture  
        arch = OpenRouter.Architecture("text->text", ["text"], ["text"], "custom-tokenizer", "chat")
        
        # Add model with custom pricing and architecture
        cached_model = add_model("custom/advanced", "Advanced Custom Model", 
                               "Model with custom pricing", 16384, pricing, arch)
        
        @test cached_model.model.pricing.prompt == "0.001"
        @test cached_model.model.pricing.completion == "0.002"
        @test cached_model.model.architecture.tokenizer == "custom-tokenizer"
        @test cached_model.model.architecture.instruct_type == "chat"
        @test cached_model.model.context_length == 16384
        
        # Cleanup
        remove_model("custom/advanced")
    end
    
    @testset "Provider Info Retrieval" begin
        # Add a test provider
        add_provider("test-info", "http://test.local/v1", "Bearer", "TEST_KEY",
                    Dict("X-Custom" => "value"), nothing, ChatCompletionSchema(), "Test provider info")
        
        # Test provider info retrieval
        info = OpenRouter.get_provider_info("test-info")
        @test info !== nothing
        @test info.base_url == "http://test.local/v1"
        @test info.auth_header_format == "Bearer"
        @test info.api_key_env_var == "TEST_KEY"
        @test info.default_headers["X-Custom"] == "value"
        @test info.notes == "Test provider info"
        
        # Test auth header building
        auth_header = OpenRouter.get_provider_auth_header("test-info", "secret123")
        @test auth_header !== nothing
        @test auth_header.first == "Authorization"
        @test auth_header.second == "Bearer secret123"
        
        # Cleanup
        remove_provider("test-info")
    end
    
    @testset "Integration with Existing Functionality" begin
        # Add a custom model
        add_model("integration/test", "Integration Test Model", "For integration testing", 2048)
        
        # Test that it appears in searches
        all_models = list_cached_models()
        integration_models = filter(m -> startswith(m.id, "integration/"), all_models)
        @test length(integration_models) == 1
        @test integration_models[1].id == "integration/test"
        
        # Test search functionality
        found_models = search_models("integration")
        @test length(found_models) >= 1
        @test any(cached -> cached.model.id == "integration/test", found_models)
        
        # Cleanup
        remove_model("integration/test")
    end

    @testset "Nebius model name transform" begin
        using OpenRouter: nebius_model_transform
        @test nebius_model_transform("z-ai/glm-5.1") == "zai-org/GLM-5.1"
        @test nebius_model_transform("qwen/qwen3-235b-a22b-2507") == "Qwen/Qwen3-235B-A22B-Instruct-2507"
        @test nebius_model_transform("unknown/model") == "unknown/model"
        @test OpenRouter.PROVIDER_INFO["nebius"].api_key_env_var == "NEBIUS_API_KEY"
    end

    @testset "Entrim native pricing" begin
        info, native, ep = OpenRouter.parse_provider_model("entrim:deepseek/deepseek-v4.1-flash(high)")
        @test info.base_url == "https://api.entrim.ai/v1"
        @test native == "deepseek-ai/DeepSeek-V4.1-Flash(high)"
        @test parse(Float64, ep.pricing.prompt) ≈ 0.20e-6
        @test parse(Float64, ep.pricing.completion) ≈ 0.60e-6
        @test_throws ArgumentError OpenRouter.parse_provider_model("entrim:anthropic/claude-x")
    end

    @testset "SubQ direct provider" begin
        info, native, ep = OpenRouter.parse_provider_model("subq:subq/subq-savant-1.4(high)")
        @test info.base_url == "https://api.subq.ai/v1"
        @test info.api_key_env_var == "SUBQ_API_KEY"
        @test info.thinking_suffix == :reasoning_effort
        @test native == "subq-savant-1.4(high)"
        @test parse(Float64, ep.pricing.prompt) ≈ 0.10e-6
        @test parse(Float64, ep.pricing.completion) ≈ 0.50e-6
        @test parse(Float64, ep.pricing.input_cache_read) ≈ 0.01e-6
        @test_throws ArgumentError OpenRouter.parse_provider_model("subq:subq/nonexistent")

        # Thinking suffix splits into reasoning_effort
        bare, kw = OpenRouter.with_thinking_suffix(info, native, pairs((;)))
        @test bare == "subq-savant-1.4"
        @test kw[:reasoning_effort] == "high"

        # Temperature is dropped (SubQ rejects temperature != 1 with HTTP 400)
        payload = OpenRouter.build_payload(OpenRouter.ChatCompletionSchema(), "hi", "subq-savant-1.4", nothing, false; temperature=0.3)
        @test !haskey(payload, "temperature")

        # Uncatalogued model lookup does not re-download the catalog on every call
        @test OpenRouter.get_model("subq/subq-savant-1.4") === nothing
        t = @elapsed res = OpenRouter.get_model("subq/subq-savant-1.4")
        @test res === nothing
        @test t < 0.2
    end

    @testset "Silk Compute direct provider" begin
        info, native, ep = OpenRouter.parse_provider_model("silkcompute:silkcompute/ergo-1.0-cyber(high)")
        @test info.base_url == "https://api.silkcompute.com/v1"
        @test info.api_key_env_var == "SILK_API_KEY"
        @test info.thinking_suffix == :reasoning_effort
        @test native == "ergo-1.0-cyber(high)"
        @test parse(Float64, ep.pricing.prompt) ≈ 1.00e-6
        @test parse(Float64, ep.pricing.completion) ≈ 3.00e-6
        @test parse(Float64, ep.pricing.input_cache_read) ≈ 0.03e-6
        @test_throws ArgumentError OpenRouter.parse_provider_model("silkcompute:silkcompute/nonexistent")

        bare, kw = OpenRouter.with_thinking_suffix(info, native, pairs((;)))
        @test bare == "ergo-1.0-cyber"
        @test kw[:reasoning_effort] == "high"
    end

    @testset "Lyber direct provider" begin
        info, native, ep = OpenRouter.parse_provider_model("lyber:lyber/ergo-abliterated(high)")
        @test info.base_url == "https://api.lyber.ai/v1"
        @test info.api_key_env_var == "LYBER_API_KEY"
        @test info.thinking_suffix == :reasoning_effort
        @test native == "ergo-abliterated(high)"
        @test parse(Float64, ep.pricing.prompt) ≈ 1.10e-6
        @test parse(Float64, ep.pricing.completion) ≈ 3.33e-6
        @test parse(Float64, ep.pricing.input_cache_read) ≈ 0.33e-6
        @test_throws ArgumentError OpenRouter.parse_provider_model("lyber:lyber/nonexistent")

        ds, ds_native, ds_ep = OpenRouter.parse_provider_model("lyber:lyber/deepseek-v4.1-flash-1214-abliterated(none)")
        @test ds_native == "deepseek-v4.1-flash-1214-abliterated(none)"
        @test parse(Float64, ds_ep.pricing.prompt) ≈ 0.30e-6
        @test parse(Float64, ds_ep.pricing.completion) ≈ 1.20e-6
        @test parse(Float64, ds_ep.pricing.input_cache_read) ≈ 0.02e-6
        _, _, fast_ep = OpenRouter.parse_provider_model("lyber:lyber/deepseek-v4.1-flash-1214-fast-abliterated")
        @test parse(Float64, fast_ep.pricing.completion) ≈ 2.40e-6
        ds_bare, ds_kw = OpenRouter.with_thinking_suffix(ds, ds_native, pairs((;)))
        @test ds_bare == "deepseek-v4.1-flash-1214-abliterated"
        @test ds_kw[:reasoning_effort] == "none"

        bare, kw = OpenRouter.with_thinking_suffix(info, native, pairs((;)))
        @test bare == "ergo-abliterated"
        @test kw[:reasoning_effort] == "high"
    end

    @testset "Straitly direct provider" begin
        info, native, ep = OpenRouter.parse_provider_model("straitly:straitly/jev-router(high)")
        @test info.base_url == "https://api.straitly.ai/v1"
        @test info.api_key_env_var == "STRAITLY_API_KEY"
        @test info.thinking_suffix == :reasoning_effort
        @test native == "jev-router(high)"
        @test parse(Float64, ep.pricing.prompt) ≈ 6.0e-6
        @test parse(Float64, ep.pricing.completion) ≈ 30.0e-6
        @test parse(Float64, ep.pricing.input_cache_read) ≈ 0.6e-6
        @test parse(Float64, ep.pricing.input_cache_write) ≈ 7.5e-6
        @test_throws ArgumentError OpenRouter.parse_provider_model("straitly:straitly/nonexistent")

        bare, kw = OpenRouter.with_thinking_suffix(info, native, pairs((;)))
        @test bare == "jev-router"
        @test kw[:reasoning_effort] == "high"

        # Reported cost (usage.cost) takes precedence for Straitly, with fallback to table pricing
        schema = OpenRouter.ChatCompletionSchema()
        @test OpenRouter.extract_reported_cost(schema, Dict("usage" => Dict("cost" => 0.000123))) ≈ 0.000123
        @test OpenRouter.extract_reported_cost(schema, Dict("usage" => Dict("cost" => 0))) === 0.0
        @test OpenRouter.extract_reported_cost(schema, Dict("usage" => Dict("cost" => -0.01))) === nothing
        @test OpenRouter.extract_reported_cost(schema, Dict("usage" => Dict("cost" => NaN))) === nothing
        @test OpenRouter.extract_reported_cost(schema, Dict("usage" => Dict("prompt_tokens" => 10))) === nothing

        tokens = OpenRouter.TokenCounts(prompt_tokens=1000, completion_tokens=500)
        @test OpenRouter.resolve_cost(ep, tokens, 0.00042) ≈ 0.00042
        @test OpenRouter.resolve_cost(ep, tokens, 0.0) === 0.0
        @test OpenRouter.resolve_cost(ep, tokens, 0.00042; discount=0.1) ≈ 0.00042 * 0.9
        @test (@test_logs (:warn, r"no usage\.cost") OpenRouter.resolve_cost(ep, tokens, nothing)) ≈ OpenRouter.calculate_cost(ep, tokens)

        # Non-Straitly providers ignore reported_cost and stick to table pricing
        _, _, other_ep = OpenRouter.parse_provider_model("lyber:lyber/ergo-abliterated")
        @test OpenRouter.resolve_cost(other_ep, tokens, 0.999) ≈ OpenRouter.calculate_cost(other_ep, tokens)

        # EU host: own model list, same key, reported cost
        eu, eu_native, eu_ep = OpenRouter.parse_provider_model("straitly-eu:straitly/claude-opus-5-5(max)")
        @test eu.base_url == "https://eu.api.straitly.ai/v1"
        @test eu.api_key_env_var == "STRAITLY_API_KEY"
        @test eu_native == "claude-opus-5-5(max)"
        @test OpenRouter.resolve_cost(eu_ep, tokens, 0.00042) ≈ 0.00042
        @test_throws ArgumentError OpenRouter.parse_provider_model("straitly-eu:straitly/jev-router")
        # Author-prefixed EU ids keep their inner slash after the straitly/ strip
        _, ds_native, _ = OpenRouter.parse_provider_model("straitly-eu:straitly/deepseek/deepseek-v4-flash-0731")
        @test ds_native == "deepseek/deepseek-v4-flash-0731"
        @test haskey(OpenRouter.NATIVE_PRICING["straitly-eu"], "straitly/moonshotai/kimi-k2.6")
    end

    @testset "Novita model name transform" begin
        using OpenRouter: novita_model_transform
        # Novita hosts Z.AI GLM models under `zai-org/`, OpenRouter uses `z-ai/`.
        @test novita_model_transform("z-ai/glm-5.2") == "zai-org/glm-5.2"
        @test novita_model_transform("z-ai/glm-4.6") == "zai-org/glm-4.6"
        # Non-z-ai ids pass through unchanged.
        @test novita_model_transform("deepseek/deepseek-v3.2") == "deepseek/deepseek-v3.2"
        @test novita_model_transform("qwen/qwen3-max") == "qwen/qwen3-max"
    end
end