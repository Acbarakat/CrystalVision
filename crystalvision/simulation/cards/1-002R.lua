-- Auron: The Backups you control cannot be broken by your opponent's
-- Summons or abilities.
return {
    effect_protection = {
        { effect = "break", target_type = "Backup", kind = "any", opponent = true },
    },
}
