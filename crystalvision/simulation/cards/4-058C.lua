-- Cactuar (4-058C): 《ダル》: Choose 1 Forward. Deal it 1000 damage.
-- BLOCKED (not scripted): 《風》《2》《ダル》, put Cactuar into the Break Zone:
-- Choose 1 Forward. Deal it 10000 damage. Cactuar deals you 1 point of damage.
-- EX Bursts of cards put into the Damage Zone due to this ability cannot be
-- used. It needs player damage that suppresses the EX Burst for that one call.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:deal_damage(1000) end
        end,
    },
}
