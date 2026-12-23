-- Vivi (3-149S): Put Vivi into the Break Zone: Choose 1 Forward. Deal it
-- 5000 damage.
-- 《火》《火》, put Vivi into the Break Zone: Choose 1 Forward. Deal it 8000
-- damage.
return {
    activated = {
        discard_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(5000) end
        end,
    },
    activated2 = {
        cp_cost = { "Fire", "Fire" },
        discard_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(8000) end
        end,
    },
}
