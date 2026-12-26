-- Geomancer (4-091C): 《土》《1》《ダル》: Choose 1 Forward. It gains Brave until
-- the end of the turn.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        cp_cost = { "Earth", "any" },
        dull_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:grant_keyword("Brave") end
        end,
    },
}
