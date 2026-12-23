-- Garland (3-004H): During your turn, if Garland receives damage, reduce the
-- damage by 2000 instead.
-- Soul of Chaos 《S》《X》《ダル》: Choose 1 Forward. Deal it 6000 damage and
-- 1000 more damage for each CP paid as X.
return {
    damage_modifiers = { { amount = -2000, turn = "mine" } },
    activated = {
        cp_cost = {},
        x_cost = true,
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(6000 + 1000 * ctx:x_value()) end
        end,
    },
}
