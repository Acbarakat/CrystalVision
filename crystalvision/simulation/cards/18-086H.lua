-- Ashe (18-086H): The cost required to cast Ashe is reduced by 1 for each
-- Water Backup you control.
-- EX BURST When Ashe enters the field, choose 1 Forward. Until the end of the
-- turn, it loses 2000 power for each Water Backup you control.
-- BLOCKED (not scripted): "The cost required to play Ashe onto the field is
-- reduced by 1 for each Water Backup you control." (cost_reduction_per_category
-- counts Forwards of a Category only)
local function weaken(ctx)
    local target = ctx:choose_target({ kind = "Forward" })
    if not target then return end
    local backups = ctx:count({ scope = "mine", kind = "Backup", element = "Water" })
    if backups > 0 then target:gain_power(-2000 * backups) end
end
return { on_enter = weaken, on_ex_burst = weaken }
