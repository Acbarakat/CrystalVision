-- Hecatoncheir: break a Backup costing 3 or more.
return { on_play = function(ctx)
    local target = ctx:choose_backup_filtered("all", 3)
    if target then target:destroy() end
end }
