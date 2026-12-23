-- Diablos (3-061R, Summon): EX BURST Choose 1 Forward. Deal it 1000 damage
-- for each Character you control. If you control a [Job (Class Zero Cadet)]
-- Forward, select up to 3 Backups you control. Activate them.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if target then
            local characters = ctx:count({ scope = "mine" })
            if characters > 0 then target:deal_damage(1000 * characters) end
        end
        if ctx:condition({ kind = "Forward", scope = "mine", job = "Class Zero Cadet", min = 1 }) then
            local backups = ctx:select_targets({ kind = "Backup", scope = "mine", count = 3, up_to = true })
            for _, backup in ipairs(backups) do backup:activate() end
        end
    end,
}
