-- Hope (XIII): When Hope enters the field, choose 1 Backup you control.
-- Activate it. If you have cast Card Name Alexander this turn, activate all
-- the Backups you control instead.
return {
    on_enter = function(ctx)
        if ctx:cast_this_turn("Alexander") then
            ctx:activate_backups()
        else
            local target = ctx:choose_backup_filtered("mine")
            if target then target:activate() end
        end
    end,
}
