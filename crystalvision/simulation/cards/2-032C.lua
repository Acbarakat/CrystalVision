-- Bard (Backup): When Bard enters the field, dull all the Backups opponent
-- controls.
return {
    on_enter = function(ctx)
        for _, backup in ipairs(ctx:all_matching({ kind = "Backup", scope = "opponent" })) do
            backup:dull()
        end
    end,
}
