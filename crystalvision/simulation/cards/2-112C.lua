-- Fleeting Flash: Haste (printed). If you control a [Job (Manikin)] other
-- than Fleeting Flash, Fleeting Flash gains +2000 power.
return {
    power_grants = {
        { amount = 2000, scale = "self", require = { kind = "Character", job = "Manikin", exclude_self = true } },
    },
}
