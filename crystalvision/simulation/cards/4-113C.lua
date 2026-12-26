-- Magus (4-113C): 《ダル》, put Magus into the Break Zone: Choose 1 active
-- Forward. Deal it 4000 damage.
local ACTIVE = { kind = "Forward", dull = false }
return {
    activated = {
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:has_target(ACTIVE) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(ACTIVE)
            if target then target:deal_damage(4000) end
        end,
    },
}
