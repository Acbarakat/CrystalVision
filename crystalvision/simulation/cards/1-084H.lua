-- Y'shtola (DFF XIV): 《Wind》: Choose 1 Forward. Deal it 1000 damage.
-- 《Dull》: Choose 1 Forward. Deal it 2000 damage.
return {
    activated = {
        cp_cost = { "Wind" },
        on_resolve = function(ctx)
            local target = ctx:choose_forward()
            if target then target:deal_damage(1000) end
        end,
    },
    activated2 = {
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_forward()
            if target then target:deal_damage(2000) end
        end,
    },
}
