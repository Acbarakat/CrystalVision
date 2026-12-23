-- Quina (3-133C): For each card in your hand, Quina gains +1000 power.
-- Eat 《S》: Choose 1 Forward opponent controls which has been dealt damage
-- this turn. If that Forward has a special ability or an action ability,
-- break it.
return {
    power_grants = {
        { amount = 1000, scale = "count", count = { zone = "hand", scope = "mine" } },
    },
    activated = {
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward", scope = "opponent", damaged = true })
            if target and target:has_action_ability() then target:destroy() end
        end,
    },
}
