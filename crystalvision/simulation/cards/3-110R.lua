-- Zangetsu (3-110R): 《1》《ダル》: Choose 1 Forward. Deal it 7000 damage. You
-- can only use this ability if you control [Card Name (Edge)].
-- 《雷》《ダル》: Choose 1 Forward. Deal it 4000 damage.
return {
    activated = {
        cp_cost = { "any" },
        dull_source = true,
        condition = function(ctx) return ctx:controls_card_name("Edge") end,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(7000) end
        end,
    },
    activated2 = {
        cp_cost = { "Lightning" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(4000) end
        end,
    },
}
