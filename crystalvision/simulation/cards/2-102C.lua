-- Gurdy (Backup): 《Lightning》《Lightning》《Dull》: Choose 1 active Forward
-- opponent controls. Until the end of the turn, it loses 1000 power for each
-- [Job (Moogle)] you control.
local TARGET = { kind = "Forward", scope = "opponent", dull = false }
return {
    activated = {
        cp_cost = { "Lightning", "Lightning" },
        dull_source = true,
        condition = function(ctx) return ctx:has_target(TARGET) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(TARGET)
            if not target then return end
            local moogles = ctx:all_matching({
                kind = "Character", scope = "mine", job = "Moogle",
            })
            target:gain_power(-1000 * #moogles)
        end,
    },
}
