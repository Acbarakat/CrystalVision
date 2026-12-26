-- Dragon (4-106C): 《雷》, put Dragon into the Break Zone: Choose 1 Monster of
-- cost 4 or less. Break it.
-- 《雷》《1》, put Dragon into the Break Zone: Choose 1 Forward of cost 4 or
-- less. Break it.
local function breaker(cost, spec)
    return {
        cp_cost = cost,
        discard_source = true,
        condition = function(ctx) return ctx:has_target(spec) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(spec)
            if target then target:destroy() end
        end,
    }
end

return {
    activated = breaker({ "Lightning" }, { kind = "Monster", max_cost = 4 }),
    activated2 = breaker({ "Lightning", "any" }, { kind = "Forward", max_cost = 4 }),
}
