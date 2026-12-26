-- Black Mage (4-030C): 《ダル》, put Black Mage into the Break Zone: Choose 1
-- dull Forward. Deal it 4000 damage.
local DULL = { kind = "Forward", dull = true }
return {
    activated = {
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:has_target(DULL) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(DULL)
            if target then target:deal_damage(4000) end
        end,
    },
}
