-- Leo (6-084L): For each Character other than Leo you control, Leo gains +1000
-- power.
-- Backups you control can produce CP of any Element.
-- BLOCKED (not scripted): "Backups you control can produce CP of any Element."
-- (backup_any_element covers only the card that has it)
return {
    power_grants = {
        {
            amount = 1000, scale = "count",
            count = { kind = "Character", scope = "mine", exclude_self = true },
        },
    },
}
