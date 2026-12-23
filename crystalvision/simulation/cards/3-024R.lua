-- Rubicante (3-024R): If you control 4 or more Fire Backups, the cost for
-- playing Rubicante onto the field is reduced by 2.
-- When Rubicante is blocked, choose 1 Forward opponent controls. Deal it 5000
-- damage.
-- Inferno 《S》: Choose 1 Forward. Deal it 4000 damage. Rubicante gains +2000
-- power until the end of the turn.
return {
    cost_reduction = {
        amount = 2,
        condition = { kind = "Backup", scope = "mine", element = "Fire", min = 4 },
    },
    on_blocked = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then target:deal_damage(5000) end
    end,
    activated = {
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(4000) end
            ctx:source():gain_power(2000)
        end,
    },
}
