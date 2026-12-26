-- Monk (4-095C): 《土》《土》《ダル》, put Monk into the Break Zone: Choose 1 dull
-- Forward you control. It cannot be broken this turn.
local DULL = { kind = "Forward", scope = "mine", dull = true }
return {
    activated = {
        cp_cost = { "Earth", "Earth" },
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:has_target(DULL) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(DULL)
            if target then target:prevent_break() end
        end,
    },
}
