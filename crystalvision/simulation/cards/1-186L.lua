-- Sephiroth: First Strike; when it enters the field, break 1 Backup.
return {
    keywords = { "First Strike" },
    on_enter = function(ctx)
        local target = ctx:choose_backup()
        if target then target:destroy() end
    end,
}
