using Test
using HTTP
using JSON3
using Sockets
using OpenRouter

@testset "API Key Pool Fallback" begin
    @testset "env_key_pool resolution" begin
        prefix = "OPENROUTER_TEST_POOL_KEY"
        withenv(prefix => nothing, "$(prefix)_2" => nothing, "$(prefix)_3" => nothing, "$(prefix)_4" => nothing) do
            @test OpenRouter.env_key_pool(prefix) == String[]
        end
        withenv(prefix => "k1", "$(prefix)_2" => nothing) do
            @test OpenRouter.env_key_pool(prefix) == ["k1"]
        end
        withenv(prefix => " k1 ", "$(prefix)_2" => "k2", "$(prefix)_3" => "k3", "$(prefix)_4" => nothing) do
            @test OpenRouter.env_key_pool(prefix) == ["k1", "k2", "k3"]
        end
        # Blank or unset primary is skipped without renumbering
        withenv(prefix => "", "$(prefix)_2" => "k2", "$(prefix)_3" => nothing) do
            @test OpenRouter.env_key_pool(prefix) == ["k2"]
        end
        withenv(prefix => nothing, "$(prefix)_2" => "k2", "$(prefix)_3" => "k3", "$(prefix)_4" => nothing) do
            @test OpenRouter.env_key_pool(prefix) == ["k2", "k3"]
        end
        # Deduplicates identical keys, stops at first unset numbered var
        withenv(prefix => "k1", "$(prefix)_2" => "k1", "$(prefix)_3" => nothing, "$(prefix)_4" => "k4") do
            @test OpenRouter.env_key_pool(prefix) == ["k1"]
        end
    end

    @testset "HTTP fallback behavior (non-streaming and streaming)" begin
        seen_auth = String[]
        status_by_key = Dict{String, Int}()

        ok_json = JSON3.write(Dict(
            "id" => "chatcmpl-test",
            "object" => "chat.completion",
            "model" => "test-model",
            "choices" => [Dict(
                "index" => 0,
                "message" => Dict("role" => "assistant", "content" => "hello from fallback"),
                "finish_reason" => "stop",
            )],
            "usage" => Dict("prompt_tokens" => 5, "completion_tokens" => 3, "total_tokens" => 8),
        ))

        ok_sse = string(
            "data: ", JSON3.write(Dict(
                "id" => "chatcmpl-stream",
                "object" => "chat.completion.chunk",
                "model" => "test-model",
                "choices" => [Dict("index" => 0, "delta" => Dict("content" => "stream-ok"), "finish_reason" => nothing)],
            )), "\n\n",
            "data: ", JSON3.write(Dict(
                "id" => "chatcmpl-stream",
                "object" => "chat.completion.chunk",
                "model" => "test-model",
                "choices" => [Dict("index" => 0, "delta" => Dict(), "finish_reason" => "stop")],
                "usage" => Dict("prompt_tokens" => 5, "completion_tokens" => 2, "total_tokens" => 7),
            )), "\n\n",
            "data: [DONE]\n\n",
        )

        port, server = Sockets.listenany(Sockets.localhost, 0)
        srv = HTTP.serve!(Sockets.localhost, port; server=server) do req::HTTP.Request
            auth = HTTP.header(req, "Authorization", "")
            push!(seen_auth, auth)
            key = replace(auth, "Bearer " => "")
            st = get(status_by_key, key, 200)
            if st != 200
                return HTTP.Response(st, ["Content-Type" => "application/json"],
                    JSON3.write(Dict("error" => Dict("message" => "failed with $st"))))
            end
            if endswith(req.target, "/models")
                return HTTP.Response(200, ["Content-Type" => "application/json"],
                    JSON3.write(Dict("data" => [Dict("id" => "test-model")])))
            end
            req_body = JSON3.read(String(req.body))
            if get(req_body, :stream, false) === true
                return HTTP.Response(200, ["Content-Type" => "text/event-stream"], ok_sse)
            else
                return HTTP.Response(200, ["Content-Type" => "application/json"], ok_json)
            end
        end

        env_var = "OPENROUTER_TEST_FALLBACK_KEY"
        fb_var = "$(env_var)_FALLBACK"
        prov_slug = "test-key-fallback-prov"
        pinfo = OpenRouter.ProviderInfo(
            "http://127.0.0.1:$port/v1",
            "Bearer",
            env_var,
            Dict{String, String}(),
            identity,
            OpenRouter.ChatCompletionSchema(),
            "test provider",
        )
        ep = OpenRouter.ProviderEndpoint(
            name = "test",
            model_name = "test-model",
            context_length = 8192,
            pricing = OpenRouter.per_million(0.0, 0.0, 0.0),
            provider_name = prov_slug,
            tag = nothing,
            quantization = nothing,
            max_completion_tokens = 1024,
            max_prompt_tokens = nothing,
            supported_parameters = String[],
            uptime_last_30m = nothing,
            supports_implicit_caching = nothing,
            status = 0,
        )
        OpenRouter.PROVIDER_INFO[prov_slug] = pinfo

        try
            # 1. Non-streaming: 402 on primary -> succeeds on _2
            empty!(seen_auth)
            empty!(status_by_key)
            status_by_key["key-dry"] = 402
            status_by_key["key-good"] = 200
            withenv(env_var => "key-dry", "$(env_var)_2" => "key-good", "$(env_var)_3" => nothing, fb_var => nothing) do
                res = OpenRouter._aigen_core("hi", pinfo, "test-model", ep)
                @test res["choices"][1]["message"]["content"] == "hello from fallback"
                @test seen_auth == ["Bearer key-dry", "Bearer key-good"]
            end

            # 2. Streaming (HttpStreamCallback): 402 on primary -> succeeds on _FALLBACK
            empty!(seen_auth)
            out_buf = IOBuffer()
            cb = HttpStreamCallback(; out=out_buf)
            withenv(env_var => "key-dry", "$(env_var)_2" => nothing, fb_var => "key-good", "$(fb_var)_2" => nothing) do
                res = OpenRouter._aigen_core("hi", pinfo, "test-model", ep; streamcallback=cb)
                @test String(take!(out_buf)) == "stream-ok"
                @test res["choices"][1]["message"]["content"] == "stream-ok"
                @test seen_auth == ["Bearer key-dry", "Bearer key-good"]
            end

            # 3. Streaming (HttpStreamHooks) with explicit api_key from env pool (APIKeyManager flow):
            #    402 on explicit pool key -> falls back to _FALLBACK cleanly
            empty!(seen_auth)
            status_by_key["key-dry"] = 402
            collected = String[]
            hooks = HttpStreamHooks(; out=IOBuffer(), content_formatter=(s) -> (push!(collected, s); s))
            withenv(env_var => "key-dry", "$(env_var)_2" => nothing, fb_var => "key-good", "$(fb_var)_2" => nothing) do
                res = OpenRouter._aigen_core("hi", pinfo, "test-model", ep; api_key="key-dry", streamcallback=hooks)
                @test join(collected) == "stream-ok"
                @test res["choices"][1]["message"]["content"] == "stream-ok"
                @test seen_auth == ["Bearer key-dry", "Bearer key-good"]
            end

            # 4. Streaming: 429 on primary -> falls back to _2 -> then _FALLBACK in order
            empty!(seen_auth)
            status_by_key["key-dry"] = 429
            status_by_key["key-dry-2"] = 402
            withenv(env_var => "key-dry", "$(env_var)_2" => "key-dry-2", "$(env_var)_3" => nothing, fb_var => "key-good", "$(fb_var)_2" => nothing) do
                cb429 = HttpStreamCallback(; out=IOBuffer())
                res = OpenRouter._aigen_core("hi", pinfo, "test-model", ep; streamcallback=cb429)
                @test res["choices"][1]["message"]["content"] == "stream-ok"
                @test seen_auth == ["Bearer key-dry", "Bearer key-dry-2", "Bearer key-good"]
            end

            # 5. Non-key error (400): must NOT fall back
            empty!(seen_auth)
            status_by_key["key-dry"] = 400
            withenv(env_var => "key-dry", "$(env_var)_2" => "key-good", fb_var => "key-good") do
                cb400 = HttpStreamCallback(; out=devnull)
                @test_throws HTTP.RequestError OpenRouter._aigen_core("hi", pinfo, "test-model", ep; streamcallback=cb400)
                @test seen_auth == ["Bearer key-dry"]
            end

            # 6. Foreign/BYOK explicit api_key= (not in env) must NOT fall back to server env keys
            empty!(seen_auth)
            status_by_key["byok-dry"] = 402
            withenv(env_var => "key-good", "$(env_var)_2" => nothing, fb_var => "key-good") do
                cb_exp = HttpStreamCallback(; out=devnull)
                @test_throws HTTP.RequestError OpenRouter._aigen_core("hi", pinfo, "test-model", ep; api_key="byok-dry", streamcallback=cb_exp)
                @test seen_auth == ["Bearer byok-dry"]
            end

            # 7. All keys exhausted (both 402) -> rethrows error
            empty!(seen_auth)
            status_by_key["key-dry"] = 402
            status_by_key["key-dry-2"] = 402
            withenv(env_var => "key-dry", "$(env_var)_2" => nothing, fb_var => "key-dry-2", "$(fb_var)_2" => nothing) do
                cb_all = HttpStreamCallback(; out=devnull)
                @test_throws HTTP.RequestError OpenRouter._aigen_core("hi", pinfo, "test-model", ep; streamcallback=cb_all)
                @test seen_auth == ["Bearer key-dry", "Bearer key-dry-2"]
            end

            # 8. Unset primary -> directly uses _FALLBACK (both _aigen_core and list_native_models)
            empty!(seen_auth)
            withenv(env_var => nothing, "$(env_var)_2" => nothing, fb_var => "key-good", "$(fb_var)_2" => nothing) do
                res = OpenRouter._aigen_core("hi", pinfo, "test-model", ep)
                @test res["choices"][1]["message"]["content"] == "hello from fallback"
                models = list_native_models(prov_slug)
                @test length(models) == 1 && models[1]["id"] == "test-model"
                @test seen_auth == ["Bearer key-good", "Bearer key-good"]
            end
        finally
            delete!(OpenRouter.PROVIDER_INFO, prov_slug)
            close(srv)
        end
    end
end
