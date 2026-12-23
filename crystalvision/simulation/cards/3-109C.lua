-- Sice (3-109C): When Sice attacks, choose 1 Forward opponent controls.
-- Until the end of the turn, it loses 1000 power for each [Job (Class Zero
-- Cadet)] Character you control.
-- Black Hole 《S》《雷》: Choose 1 Forward. Until the end of the turn, it
-- loses 4000 power.
return {
    on_attack = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        local cadets = ctx:count({ scope = "mine", job = "Class Zero Cadet" })
        if target and cadets > 0 then target:gain_power(-1000 * cadets) end
    end,
    activated = {
        cp_cost = { "Lightning" },
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:gain_power(-4000) end
        end,
    },
}
