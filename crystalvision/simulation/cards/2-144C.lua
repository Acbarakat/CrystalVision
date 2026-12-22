-- Rosa (Forward): The [Card Name (Cecil)] you control gains +1000 power.
-- 《Dull》: Choose 1 Forward. Reduce the next damage dealt to it this turn by
-- 1000.
local FORWARD = { kind = "Forward" }

return {
    power_grants = { { amount = 1000, card_name = "Cecil" } },
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:reduce_next_damage(1000) end
        end,
    },
}
