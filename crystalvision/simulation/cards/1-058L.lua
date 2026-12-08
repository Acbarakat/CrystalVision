-- Laguna (VIII): When Laguna deals damage to your opponent, choose 1 dull
-- Forward. You may deal it 7000 damage. Special Ability Desperado 《S》《Ice》
-- 《Ice》: Choose 1 dull Forward. Deal it 9000 damage.
return {
    on_damage_opponent = function(ctx)
        local target = ctx:choose_forward_filtered("all", nil, "dull")
        if target and ctx:may() then target:deal_damage(7000) end
    end,
    activated = {
        cp_cost = { "Ice", "Ice" },
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_forward_filtered("all", nil, "dull")
            if target then target:deal_damage(9000) end
        end,
    },
}
