-- Vaan: When Vaan enters the field or attacks, choose 1 Backup you control.
-- Activate it.
local function activate_backup(ctx)
    local target = ctx:choose_target({ kind = "Backup", scope = "mine" })
    if target then target:activate() end
end
return { on_enter = activate_backup, on_attack = activate_backup }
