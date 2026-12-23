-- Nine (3-113R): When Nine attacks, choose 1 Forward you control. Until the
-- end of the turn, it gains +1000 power for each [Job (Class Zero Cadet)]
-- Forward you control.
-- Primal Roar 《S》《雷》《雷》《雷》《雷》: All Forwards cannot block this turn.
return {
    on_attack = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "mine" })
        local cadets = ctx:count({ kind = "Forward", scope = "mine", job = "Class Zero Cadet" })
        if target and cadets > 0 then target:gain_power(1000 * cadets) end
    end,
    activated = {
        cp_cost = { "Lightning", "Lightning", "Lightning", "Lightning" },
        special_discard = true,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "all" })) do
                forward:grant_keyword("Cannot Block")
            end
        end,
    },
}
