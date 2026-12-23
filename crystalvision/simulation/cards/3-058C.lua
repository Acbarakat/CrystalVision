-- Sky Pirate Replica (3-058C): When Sky Pirate Replica attacks, choose 1
-- Backup you control. Activate it.
return {
    on_attack = function(ctx)
        local target = ctx:choose_target({ kind = "Backup", scope = "mine" })
        if target then target:activate() end
    end,
}
