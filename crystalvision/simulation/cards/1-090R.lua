-- Rikku: When Rikku enters the field, choose up to 5 Backups you control.
-- Return them to their owners' hands.
return {
    on_enter = function(ctx)
        local targets = ctx:choose_targets({
            kind = "Backup", scope = "mine", count = 5, up_to = true,
        })
        for _, target in ipairs(targets) do
            target:return_to_hand()
        end
    end,
}
