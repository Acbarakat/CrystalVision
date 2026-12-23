-- Ranger (Backup): 《Dull》, put Ranger into the Break Zone: Choose 1 Backup of
-- cost 1. Break it.
local COST_1_BACKUP = { kind = "Backup", min_cost = 1, max_cost = 1 }
return {
    activated = {
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:has_target(COST_1_BACKUP) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(COST_1_BACKUP)
            if target then target:destroy() end
        end,
    },
}
