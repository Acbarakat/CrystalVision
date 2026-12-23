-- Simulacrum of a Hero (3-117C): 《1》《ダル》: Choose 1 Forward. Deal it 1000
-- damage.
-- 《2》《ダル》: Choose 1 Forward. Deal it 3000 damage.
return {
    activated = {
        cp_cost = { "any" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(1000) end
        end,
    },
    activated2 = {
        cp_cost = { "any", "any" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(3000) end
        end,
    },
}
