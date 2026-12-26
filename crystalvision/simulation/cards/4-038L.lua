-- Celes (4-038L): When Celes enters the field, choose 1 Character. Freeze it.
-- When Celes deals damage to your opponent, choose 1 dull Forward opponent
-- controls. Deal it 4000 damage.
-- Runic 《S》《氷》: Choose 1 Summon. Cancel its effect. Activate Celes.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Character" })
        if target then target:freeze() end
    end,
    on_damage_opponent = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent", dull = true })
        if target then target:deal_damage(4000) end
    end,
    activated = {
        cp_cost = { "Ice" },
        special_discard = true,
        condition = function(ctx) return ctx:summons_on_stack() > 0 end,
        on_resolve = function(ctx)
            if ctx:cancel_summon() then ctx:source():activate() end
        end,
    },
}
