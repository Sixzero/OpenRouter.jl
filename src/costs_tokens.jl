
# Convert to/from Dict format for backward compatibility
function to_dict(tokens::TokenCounts)
    dict = Dict{Symbol, Int}(
        :prompt_tokens => tokens.prompt_tokens,
        :completion_tokens => tokens.completion_tokens,
        :total_tokens => tokens.total_tokens
    )
    
    tokens.input_cache_read > 0 && (dict[:input_cache_read] = tokens.input_cache_read)
    tokens.input_cache_write > 0 && (dict[:input_cache_write] = tokens.input_cache_write)
    tokens.internal_reasoning > 0 && (dict[:internal_reasoning] = tokens.internal_reasoning)
    tokens.input_audio_cache > 0 && (dict[:input_audio_cache] = tokens.input_audio_cache)
    
    return dict
end

function from_dict(dict::Dict)
    return TokenCounts(
        prompt_tokens = get(dict, :prompt_tokens, 0),
        completion_tokens = get(dict, :completion_tokens, 0),
        total_tokens = get(dict, :total_tokens, 0),
        input_cache_read = get(dict, :input_cache_read, 0),
        input_cache_write = get(dict, :input_cache_write, 0),
        internal_reasoning = get(dict, :internal_reasoning, 0),
        input_audio_cache = get(dict, :input_audio_cache, 0)
    )
end

# Cost discount resolver: takes the ProviderEndpoint → fraction off (0.0–1.0).
# Gets the whole endpoint (not just the name) so apps can match on provider_name /
# model_name, which are more reliable keys than `name` (whose format varies per provider).
# The library ships no promos: apps register their own table, e.g.
#   OpenRouter.COST_DISCOUNT_FN[] = ep -> ...
const COST_DISCOUNT_FN = Ref{Function}(_ -> 0.0)

# Cost calculation using existing Pricing struct and parse_price function
parse_price(x) = x === nothing ? 0.0 :
                 x isa Real ? float(x) :
                 x isa AbstractString ? (tryparse(Float64, x) === nothing ? 0.0 : tryparse(Float64, x)) :
                 0.0

"""
Calculate cost based on pricing and token usage.
"""
function calculate_cost(pricing::Pricing, tokens::Union{Nothing,TokenCounts,Dict})
    tokens === nothing && return nothing
    
    # Convert Dict to TokenCounts if needed (backward compatibility)
    if tokens isa Dict
        tokens = from_dict(tokens)
    end

    total_cost = 0.0

    # Fields are non-overlapping, no subtraction needed
    total_cost += tokens.prompt_tokens * parse_price(pricing.prompt)           # cache misses at full price
    total_cost += tokens.input_cache_read * parse_price(pricing.input_cache_read)  # cache hits at cache price
    total_cost += tokens.input_cache_write * parse_price(pricing.input_cache_write)
    # internal_reasoning is a subset of completion_tokens (every schema normalizes to this),
    # so it is already billed at the completion rate here; it is informational only.
    total_cost += tokens.completion_tokens * parse_price(pricing.completion)
    total_cost += tokens.input_audio_cache * parse_price(pricing.input_audio_cache)

    # `pricing.discount` is informational: OpenRouter's per-token prices are already the
    # discounted (net) rates (e.g. DeepInfra deepseek-v4.1-flash $0.14 = $0.20 × (1−0.3),
    # Mistral Large 4 $0.68 = $1.36 × 0.5), so applying it here would halve real cost.

    return total_cost > 0.0 ? total_cost : nothing
end

"""
Calculate cost for a given endpoint and token usage.
Unwraps `.pricing`. Warns if cost cannot be determined (e.g. missing pricing).
"""
function calculate_cost(endpoint::ProviderEndpoint, tokens::Union{Nothing,TokenCounts,Dict}, verbose::Bool=false;
                        discount::Float64=COST_DISCOUNT_FN[](endpoint))
    if endpoint.pricing === nothing
        verbose && @warn "No pricing available on endpoint; cannot calculate cost." endpoint=endpoint tokens=tokens
        return nothing
    end

    cost = calculate_cost(endpoint.pricing, tokens)
    cost === nothing && (@warn "Pricing present but resulted in zero/undefined cost; check pricing fields and tokens." endpoint=endpoint tokens=tokens; return cost)
    return cost * (1.0 - min(discount, 0.99))
end

"""Providers whose `usage.cost` is the authoritative per-request USD cost (e.g. dynamic routers)."""
const REPORTED_COST_PROVIDERS = Set(["straitly", "straitly-eu"])

"""
Resolve per-request cost: uses provider-reported `usage.cost` for `REPORTED_COST_PROVIDERS`
(applying `COST_DISCOUNT_FN`), otherwise falls back to `calculate_cost(endpoint, tokens)`.
"""
function resolve_cost(endpoint::ProviderEndpoint, tokens::Union{Nothing,TokenCounts,Dict},
                      reported_cost::Union{Nothing,Float64}=nothing, verbose::Bool=false;
                      discount::Float64=COST_DISCOUNT_FN[](endpoint))
    if lowercase(endpoint.provider_name) in REPORTED_COST_PROVIDERS
        if reported_cost !== nothing
            return reported_cost * (1.0 - min(discount, 0.99))
        end
        @warn "Provider reported no usage.cost; falling back to table pricing." provider=endpoint.provider_name endpoint=endpoint.name
    end
    return calculate_cost(endpoint, tokens, verbose; discount)
end
