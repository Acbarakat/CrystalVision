-- Edea: EX BURST When Edea enters the field, choose 1 Forward opponent
-- controls with a cost inferior or equal to the number of Lightning Backups
-- you control. Break it.
-- Death 《S》《Lightning》《Lightning》《Lightning》《Lightning》: Choose 1
-- Forward. Break it.
local FORWARD = { kind = "Forward" }
local function break_by_backups(ctx)
    local backups = ctx:all_matching({
        kind = "Backup", scope = "mine", element = "Lightning",
    })
    local target = ctx:choose_target({
        kind = "Forward", scope = "opponent", max_cost = #backups,
    })
    if target then target:destroy() end
end
return {
    on_enter = break_by_backups,
    on_ex_burst = break_by_backups,
    activated = {
        cp_cost = { "Lightning", "Lightning", "Lightning", "Lightning" },
        special_discard = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:destroy() end
        end,
    },
}
