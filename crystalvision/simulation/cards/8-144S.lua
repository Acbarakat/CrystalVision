-- Tifa (8-144S): If you control a [Card Name (Cloud)]Forward, the cost for
-- playing Tifa onto the field is reduced by 2.
-- Brave
-- Final Heaven 《S》《土》《ダル》: Choose 1 dull Forward. Deal it 10000 damage.
local DULL = { kind = "Forward", dull = true }
return {
    keywords = { "Brave" },
    cost_reduction = {
        amount = 2,
        condition = { scope = "mine", kind = "Forward", name = "Cloud", min = 1 },
    },
    activated = {
        cp_cost = { "Earth" },
        dull_source = true,
        special_discard = true,
        condition = function(ctx) return ctx:has_target(DULL) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(DULL)
            if target then target:deal_damage(10000) end
        end,
    },
}
