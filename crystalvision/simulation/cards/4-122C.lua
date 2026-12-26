-- Mystic (4-122C): 《ダル》, put Mystic into the Break Zone: Choose 1 Forward. It
-- loses 1000 power until the end of the turn.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:gain_power(-1000) end
        end,
    },
}
