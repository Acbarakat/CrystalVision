-- Mecha Chocobo (4-045H): Mecha Chocobo cannot be chosen by Summons.
-- When Mecha Chocobo attacks, choose 1 dull Forward of cost 4 or less
-- opponent controls. Break it.
-- When Mecha Chocobo is blocked, break Mecha Chocobo.
return {
    unselectable_by = { { kind = "summon" } },
    on_attack = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent", dull = true, max_cost = 4 })
        if target then target:destroy() end
    end,
    on_blocked = function(ctx)
        ctx:source():destroy()
    end,
}
