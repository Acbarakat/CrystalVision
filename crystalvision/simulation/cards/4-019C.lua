-- Bomb (4-019C): Put Bomb into the Break Zone: Choose 1 Forward. Deal it 5000
-- damage.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:deal_damage(5000) end
        end,
    },
}
