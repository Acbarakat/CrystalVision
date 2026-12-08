-- Aerith: When Aerith enters the field, choose 1 Backup you control other
-- than Aerith. Activate it.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({
            kind = "Backup", scope = "mine", exclude_self = true,
        })
        if target then target:activate() end
    end,
}
