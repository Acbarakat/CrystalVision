-- Squall: First Strike (printed). For each dull Character opponent controls,
-- Squall gains +1000 power. When Squall attacks, dull all the Backups
-- opponent controls.
return {
    power_grants = {
        {
            amount = 1000,
            scale = "count",
            count = { kind = "Character", scope = "opponent", dull = true },
        },
    },
    on_attack = function(ctx)
        for _, backup in ipairs(ctx:all_matching({ kind = "Backup", scope = "opponent" })) do
            backup:dull()
        end
    end,
}
