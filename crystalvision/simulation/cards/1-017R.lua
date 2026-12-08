-- Dajh: The Card Name Sazh you control cannot be chosen by your opponent's
-- Summons or abilities.
return {
    unselectable_by = {
        { kind = "any", opponent = true, target_name = "Sazh" },
    },
}
