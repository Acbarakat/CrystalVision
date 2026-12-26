-- Nono (4-066R): When a Forward you control attacks, choose 1 Backup you
-- control. Activate it.
return {
    global_attack = true,
    on_attack = function(ctx)
        local target = ctx:choose_target({ kind = "Backup", scope = "mine" })
        if target then target:activate() end
    end,
}
