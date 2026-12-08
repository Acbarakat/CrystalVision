-- Onion Knight: When Onion Knight enters the field, choose 1 Backup you
-- control. Activate it.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Backup", scope = "mine" })
        if target then target:activate() end
    end,
}
