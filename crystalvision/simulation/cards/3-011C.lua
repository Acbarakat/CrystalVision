-- Gladiator (3-011C): For each Backup your opponent controls, Gladiator
-- gains +1000 power.
return {
    power_grants = {
        { amount = 1000, scale = "count", count = { kind = "Backup", scope = "opponent" } },
    },
}
