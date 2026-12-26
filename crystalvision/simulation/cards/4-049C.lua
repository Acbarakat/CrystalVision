-- Ahriman (4-049C): 《風》, put Ahriman into the Break Zone: Choose 1 Monster
-- of cost 5 or more. Break it.
-- 《風》, put Ahriman into the Break Zone: Choose 1 Forward of cost 5 or more.
-- Break it.
local function breaker(spec)
    return {
        cp_cost = { "Wind" },
        discard_source = true,
        condition = function(ctx) return ctx:has_target(spec) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(spec)
            if target then target:destroy() end
        end,
    }
end

return {
    activated = breaker({ kind = "Monster", min_cost = 5 }),
    activated2 = breaker({ kind = "Forward", min_cost = 5 }),
}
