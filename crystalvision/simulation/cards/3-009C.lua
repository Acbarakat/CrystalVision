-- Cater (3-009C): 《風》《ダル》: Choose 1 Forward. Deal it 1000 damage.
-- 《雷》《ダル》: Choose 1 damaged Forward. Deal it 2000 damage.
return {
    activated = {
        cp_cost = { "Wind" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(1000) end
        end,
    },
    activated2 = {
        cp_cost = { "Lightning" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward", damaged = true })
            if target then target:deal_damage(2000) end
        end,
    },
}
